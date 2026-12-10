"""Offline security and crash-recovery regressions for the downloader."""
import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import test_cli as fixtures
import civitai_download as cli


def fingerprint(url):
    return hashlib.sha256(url.encode('utf-8')).hexdigest()


def nested_token(token, layers):
    value = ''.join('%%%02X' % ord(c) for c in token)
    for _ in range(layers - 1):
        value = value.replace('%', '%25')
    return value


class AdversarialTransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fd = cli.safe_dir(self.tmp.name)

    def tearDown(self):
        os.close(self.fd)
        self.tmp.cleanup()

    def dl(self, client, file=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return cli.download(client, self.fd, 9, file or fixtures.model_file())

    def response(self, response, url):
        response.final_url_sha256 = fingerprint(url)
        return response

    def create_partial(self, file, final='https://storage.example/old?signature=private'):
        response = self.response(fixtures.initial_response(fixtures.BODY[:4], declared=8), final)
        with self.assertRaisesRegex(cli.SafeError, 'shorter'):
            self.dl(fixtures.FakeClient(response), file)

    def resume_response(self, body=fixtures.BODY[4:], url='https://storage.example/new?signature=private'):
        return self.response(fixtures.Response(206, body, {'Content-Length': '4',
            'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'}), url)

    def test_magic_prefix_across_interrupted_reads_is_not_promoted(self):
        body = b'PK\x03\x04fake-archive-content'
        file = fixtures.model_file(body)
        with self.assertRaisesRegex(cli.SafeError, 'shorter'):
            self.dl(fixtures.FakeClient(fixtures.initial_response(body[:2], declared=len(body))), file)
        response = fixtures.Response(206, body[2:], {'Content-Length': str(len(body) - 2),
            'Content-Range': f'bytes 2-{len(body)-1}/{len(body)}', 'ETag': '"v1"'})
        with self.assertRaisesRegex(cli.SafeError, 'Archive'):
            self.dl(fixtures.FakeClient(response), file)
        self.assertEqual((self.root / 'test.safetensors.part').read_bytes(), body)
        self.assertFalse((self.root / 'test.safetensors').exists())
        client = fixtures.FakeClient()
        with self.assertRaisesRegex(cli.SafeError, 'Archive'):
            self.dl(client, file)
        self.assertEqual(client.requests, [])

    def test_tar_magic_split_between_chunks_is_detected(self):
        body = b'x' * 257 + b'ustar' + b'\x00' * 10
        class Split(fixtures.Response):
            def read(self, size=-1):
                return super().read(min(size, 257) if size >= 0 else size)
        with self.assertRaisesRegex(cli.SafeError, 'Archive'):
            self.dl(fixtures.FakeClient(Split(200, body, {'Content-Length': str(len(body))})), fixtures.model_file(body))
        self.assertFalse((self.root / 'test.safetensors').exists())
        self.assertTrue((self.root / 'test.safetensors.part').exists())

    def test_complete_checkpoint_finalizes_offline_only_with_matching_sha(self):
        class InterruptAfterBody(fixtures.Response):
            def read(self, size=-1):
                block = super().read(size)
                if not block:
                    raise KeyboardInterrupt()
                return block
        for scenario in ('good', 'missing', 'wrong'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                fd = cli.safe_dir(tmp)
                file = fixtures.model_file(hashed=scenario != 'missing')
                if scenario == 'wrong':
                    file['hashes']['SHA256'] = '0' * 64
                first = fixtures.FakeClient(InterruptAfterBody(200, fixtures.BODY,
                    {'Content-Length': '8', 'ETag': '"v1"'}))
                try:
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                        cli.download(first, fd, 9, file)
                    second = fixtures.FakeClient()
                    with contextlib.redirect_stdout(io.StringIO()):
                        if scenario == 'good':
                            cli.download(second, fd, 9, file)
                            self.assertEqual((Path(tmp) / 'test.safetensors').read_bytes(), fixtures.BODY)
                        else:
                            with self.assertRaisesRegex(cli.SafeError, 'no published SHA256|SHA256 mismatch'):
                                cli.download(second, fd, 9, file)
                            self.assertFalse((Path(tmp) / 'test.safetensors').exists())
                    self.assertEqual(second.requests, [])
                finally:
                    os.close(fd)

    def test_failed_sidecar_write_preserves_previous_checkpoint_and_refuses_mismatch(self):
        real_write = os.write
        count = 0
        failing_fd = None
        def short_then_error(fd, data):
            nonlocal count, failing_fd
            data = bytes(data)
            if failing_fd == fd:
                raise OSError('simulated crash after short metadata write')
            if data.startswith(b'{"etag":'):
                count += 1
                if count == 3:
                    failing_fd = fd
                    return real_write(fd, data[:12])
            return real_write(fd, data)
        with mock.patch.object(cli.os, 'write', side_effect=short_then_error):
            with self.assertRaises(OSError):
                self.dl(fixtures.FakeClient(fixtures.initial_response()))
        self.assertEqual((self.root / 'test.safetensors.part').read_bytes(), fixtures.BODY)
        state = json.loads((self.root / 'test.safetensors.part.meta').read_text())
        self.assertEqual(state['offset'], 0)
        self.assertEqual(list(self.root.glob('.civitai-meta-*.tmp')), [])
        client = fixtures.FakeClient()
        with self.assertRaisesRegex(cli.SafeError, 'changed'):
            self.dl(client)
        self.assertEqual(client.requests, [])
        self.assertFalse((self.root / 'test.safetensors').exists())

    def test_sidecar_swap_to_symlink_does_not_modify_target(self):
        target = self.root / 'target'
        target.write_bytes(b'untouched')
        meta = self.root / 'test.safetensors.part.meta'
        real_fsync = os.fsync
        swapped = False
        def swap_after_temp_sync(fd):
            nonlocal swapped
            real_fsync(fd)
            try:
                path = os.readlink('/proc/self/fd/%d' % fd)
            except OSError:
                return
            if not swapped and '.civitai-meta-' in path:
                swapped = True
                meta.rename(self.root / 'old-meta')
                meta.symlink_to(target)
        with mock.patch.object(cli.os, 'fsync', side_effect=swap_after_temp_sync):
            with self.assertRaisesRegex(cli.SafeError, 'metadata changed'):
                self.dl(fixtures.FakeClient(fixtures.initial_response()))
        self.assertTrue(meta.is_symlink())
        self.assertEqual(target.read_bytes(), b'untouched')
        self.assertEqual(list(self.root.glob('.civitai-meta-*.tmp')), [])
        self.assertFalse((self.root / 'test.safetensors').exists())

    def test_temporary_path_swap_is_detected_before_any_promotion(self):
        target = self.root / 'target'
        target.write_bytes(b'untouched')
        original_replace = os.replace
        def swap_then_replace(src, dst, **kwargs):
            os.rename(src, 'saved-temp', src_dir_fd=self.fd, dst_dir_fd=self.fd)
            os.symlink(str(target), src, dir_fd=self.fd)
            return original_replace(src, dst, **kwargs)
        with mock.patch.object(cli.os, 'replace', side_effect=swap_then_replace):
            with self.assertRaisesRegex(cli.SafeError, 'metadata changed'):
                self.dl(fixtures.FakeClient(fixtures.initial_response()))
        self.assertEqual(target.read_bytes(), b'untouched')
        self.assertFalse((self.root / 'test.safetensors').exists())

    def test_path_swap_never_links_unverified_object(self):
        original_link = os.link
        replacement = self.root / 'replacement'
        replacement.write_bytes(b'not the verified model')
        part = self.root / 'test.safetensors.part'
        def swap_and_link(src, dst, **kwargs):
            self.assertTrue(src.startswith('/proc/self/fd/'))
            part.rename(self.root / 'original-part')
            part.symlink_to(replacement)
            return original_link(src, dst, **kwargs)
        output = io.StringIO()
        with mock.patch.object(cli.os, 'link', side_effect=swap_and_link), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(cli.SafeError, 'Local state changed'):
                cli.download(fixtures.FakeClient(fixtures.initial_response()), self.fd, 9, fixtures.model_file())
        final = self.root / 'test.safetensors'
        self.assertFalse(final.is_symlink())
        self.assertEqual(final.read_bytes(), fixtures.BODY)
        self.assertEqual(replacement.read_bytes(), b'not the verified model')
        self.assertTrue(part.is_symlink())
        self.assertNotIn('Saved:', output.getvalue())

    def test_descriptor_link_is_real_and_unavailable_link_fails_closed(self):
        self.dl(fixtures.FakeClient(fixtures.initial_response()))
        self.assertEqual((self.root / 'test.safetensors').read_bytes(), fixtures.BODY)
        other = fixtures.model_file(name='other.safetensors')
        with mock.patch.object(cli.os, 'link', side_effect=OSError(errno.EXDEV, 'unsupported')):
            with self.assertRaisesRegex(cli.SafeError, 'descriptor-based promotion is unavailable'):
                self.dl(fixtures.FakeClient(fixtures.initial_response()), other)
        self.assertFalse((self.root / 'other.safetensors').exists())
        self.assertTrue((self.root / 'other.safetensors.part').exists())

    def test_final_inode_mismatch_is_never_reported_as_success(self):
        original = cli.same_inode
        def different_final(fd, dfd, name):
            if name == 'test.safetensors':
                return False
            return original(fd, dfd, name)
        output = io.StringIO()
        with mock.patch.object(cli, 'same_inode', side_effect=different_final), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(cli.SafeError, 'Final file identity'):
                cli.download(fixtures.FakeClient(fixtures.initial_response()), self.fd, 9, fixtures.model_file())
        self.assertNotIn('Saved:', output.getvalue())
        self.assertEqual((self.root / 'test.safetensors').read_bytes(), fixtures.BODY)
        self.assertTrue((self.root / 'test.safetensors.part.meta').exists())

    def test_same_redirect_without_published_hash_can_resume_with_warning(self):
        file = fixtures.model_file(hashed=False)
        target = 'https://storage.example/old?signature=private'
        self.create_partial(file, target)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.download(fixtures.FakeClient(self.resume_response(url=target)), self.fd, 9, file)
        self.assertEqual((self.root / 'test.safetensors').read_bytes(), fixtures.BODY)
        self.assertIn('not hash-verified', output.getvalue())
        self.assertNotIn('signature', output.getvalue())
        self.assertNotIn(target, output.getvalue())

    def test_changed_redirect_without_published_hash_refuses_before_append(self):
        file = fixtures.model_file(hashed=False)
        self.create_partial(file)
        state = (self.root / 'test.safetensors.part.meta').read_text()
        self.assertNotIn('signature', state)
        self.assertNotIn('storage.example', state)
        client = fixtures.FakeClient(self.resume_response())
        with self.assertRaisesRegex(cli.SafeError, 'Final resource changed'):
            self.dl(client, file)
        self.assertEqual((self.root / 'test.safetensors.part').read_bytes(), fixtures.BODY[:4])
        self.assertFalse((self.root / 'test.safetensors').exists())

    def test_secure_client_changed_redirect_without_hash_does_not_splice(self):
        calls = []
        replies = [fixtures.Response(302, headers={'Location': 'https://storage.example/old?signature=one'}),
                   fixtures.initial_response(b'abcd', declared=8),
                   fixtures.Response(302, headers={'Location': 'https://storage.example/new?signature=two'}),
                   fixtures.Response(206, b'EFGH', {'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'})]
        class Connection:
            def __init__(self, host, port, **kwargs): self.host = host
            def request(self, method, path, headers): calls.append((self.host, path, headers))
            def getresponse(self): return replies.pop(0)
            def close(self): pass
        client = cli.SecureClient(fixtures.TOKEN, Connection)
        file = fixtures.model_file(hashed=False)
        with self.assertRaisesRegex(cli.SafeError, 'shorter'):
            self.dl(client, file)
        with self.assertRaisesRegex(cli.SafeError, 'Final resource changed'):
            self.dl(client, file)
        self.assertEqual((self.root / 'test.safetensors.part').read_bytes(), b'abcd')
        self.assertFalse((self.root / 'test.safetensors').exists())
        self.assertNotIn(fixtures.TOKEN, repr(calls[1]))
        self.assertNotIn(fixtures.TOKEN, repr(calls[3]))
        state = (self.root / 'test.safetensors.part.meta').read_text()
        self.assertNotIn('signature', state)
        self.assertNotIn('storage.example', state)

    def test_changed_redirect_with_hash_must_validate_full_digest(self):
        for suffix in (fixtures.BODY[4:], b'EFGH'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                fd = cli.safe_dir(tmp)
                file = fixtures.model_file()
                first = self.response(fixtures.initial_response(fixtures.BODY[:4], declared=8), 'https://storage.example/old')
                try:
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(cli.SafeError, 'shorter'):
                        cli.download(fixtures.FakeClient(first), fd, 9, file)
                    with contextlib.redirect_stdout(io.StringIO()):
                        if suffix == fixtures.BODY[4:]:
                            cli.download(fixtures.FakeClient(self.resume_response(suffix)), fd, 9, file)
                            self.assertEqual((Path(tmp) / 'test.safetensors').read_bytes(), fixtures.BODY)
                        else:
                            with self.assertRaisesRegex(cli.SafeError, 'SHA256 mismatch'):
                                cli.download(fixtures.FakeClient(self.resume_response(suffix)), fd, 9, file)
                            self.assertFalse((Path(tmp) / 'test.safetensors').exists())
                finally:
                    os.close(fd)

    def test_changed_redirect_with_same_hash_still_requires_etag_and_range(self):
        file = fixtures.model_file()
        self.create_partial(file)
        bad = self.response(fixtures.Response(206, b'efgh', {'Content-Length': '4',
            'Content-Range': 'bytes 4-7/8', 'ETag': '"wrong"'}), 'https://storage.example/new')
        with self.assertRaisesRegex(cli.SafeError, 'validator changed'):
            self.dl(fixtures.FakeClient(bad), file)
        self.assertEqual((self.root / 'test.safetensors.part').read_bytes(), fixtures.BODY[:4])

    def test_missing_final_fingerprint_fails_closed(self):
        class NoFingerprintClient:
            token = fixtures.TOKEN
            def open(self, url, headers=None):
                return fixtures.initial_response()
        with self.assertRaisesRegex(cli.SafeError, 'fingerprint is unavailable'):
            self.dl(NoFingerprintClient())
        self.assertFalse((self.root / 'test.safetensors').exists())

    def test_nested_token_in_etag_is_never_checkpointed(self):
        secret = nested_token(fixtures.TOKEN, 3)
        with self.assertRaisesRegex(cli.SafeError, 'shorter'):
            self.dl(fixtures.FakeClient(fixtures.initial_response(fixtures.BODY[:4], declared=8, etag='"' + secret + '"')))
        state = (self.root / 'test.safetensors.part.meta').read_text()
        self.assertNotIn(secret, state)
        self.assertNotIn(fixtures.TOKEN, state)
        self.assertIsNone(json.loads(state)['etag'])
        with self.assertRaisesRegex(cli.SafeError, 'strong ETag'):
            self.dl(fixtures.FakeClient())


class NetworkSecurityTests(unittest.TestCase):
    def test_tls_context_ignores_environment_keylog(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tls-keys.log'
            with mock.patch.dict(os.environ, {'SSLKEYLOGFILE': str(path)}):
                client = cli.SecureClient(fixtures.TOKEN)
            self.assertFalse(path.exists())
            self.assertIsNone(client.context.keylog_filename)
            self.assertEqual(client.context.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(client.context.check_hostname)
            self.assertTrue(client.context.get_ca_certs())

    @unittest.skipUnless(shutil.which('openssl'), 'openssl CLI required to create an ephemeral test certificate')
    def test_tls_handshake_never_creates_environment_keylog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cert, key, keylog = root / 'cert.pem', root / 'key.pem', root / 'tls-keys.log'
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
                            '-keyout', str(key), '-out', str(cert), '-days', '1',
                            '-subj', '/CN=localhost', '-addext', 'subjectAltName=DNS:localhost'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            with mock.patch.dict(os.environ, {'SSLKEYLOGFILE': str(keylog)}):
                client = cli.SecureClient(fixtures.TOKEN)
                client.context.load_verify_locations(cafile=str(cert))
                server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                server.load_cert_chain(str(cert), str(key))
                left, right = socket.socketpair()
                errors = []
                def serve():
                    try:
                        with server.wrap_socket(right, server_side=True) as peer:
                            peer.recv(1)
                            peer.sendall(b'y')
                    except Exception as exc:
                        errors.append(exc)
                thread = threading.Thread(target=serve)
                thread.start()
                try:
                    with client.context.wrap_socket(left, server_hostname='localhost') as peer:
                        peer.sendall(b'x')
                        self.assertEqual(peer.recv(1), b'y')
                finally:
                    thread.join(5)
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                self.assertFalse(keylog.exists())
                self.assertIsNone(client.context.keylog_filename)

    def test_metadata_rejects_external_redirect_without_contact(self):
        calls = []
        class Connection:
            def __init__(self, host, port, **kwargs):
                calls.append(host)
            def request(self, *args, **kwargs): pass
            def getresponse(self):
                return fixtures.Response(302, headers={'Location': 'https://evil.example/metadata'})
            def close(self): pass
        with self.assertRaises(cli.SafeError):
            cli.api_json(cli.SecureClient(fixtures.TOKEN, Connection), 'models/1')
        self.assertEqual(calls, ['civitai.com'])

    def test_metadata_same_origin_redirect_is_allowed(self):
        responses = [fixtures.Response(302, headers={'Location': '/other'}), fixtures.Response(200, b'{}')]
        class Connection:
            def __init__(self, host, port, **kwargs):
                self.host = host
            def request(self, *args, **kwargs): pass
            def getresponse(self): return responses.pop(0)
            def close(self): pass
        self.assertEqual(cli.api_json(cli.SecureClient(fixtures.TOKEN, Connection), 'models/1'), {})

    def test_response_exposes_only_exact_final_url_fingerprint(self):
        target = 'https://storage.example/file?signature=top-secret'
        replies = [fixtures.Response(302, headers={'Location': target}), fixtures.Response(200, b'data')]
        hosts = []
        class Connection:
            def __init__(self, host, port, **kwargs): hosts.append(host)
            def request(self, *args, **kwargs): pass
            def getresponse(self): return replies.pop(0)
            def close(self): pass
        response = cli.SecureClient(fixtures.TOKEN, Connection).open(fixtures.URL)
        try:
            self.assertEqual(response.final_url_sha256, fingerprint(target))
            self.assertNotIn(target, repr(vars(response)))
            self.assertNotIn('signature', repr(vars(response)))
            self.assertEqual(hosts, ['civitai.com', 'storage.example'])
        finally:
            response.close()

    def test_direct_response_fingerprint_is_exact_initial_url(self):
        class Connection:
            def __init__(self, *args, **kwargs): pass
            def request(self, *args, **kwargs): pass
            def getresponse(self): return fixtures.Response(200)
            def close(self): pass
        response = cli.SecureClient(fixtures.TOKEN, Connection).open(fixtures.URL)
        try:
            self.assertEqual(response.final_url_sha256, fingerprint(fixtures.URL))
        finally:
            response.close()

    def test_token_never_forwarded_in_off_origin_headers(self):
        calls = []
        class Connection:
            def __init__(self, host, port, **kwargs): self.host = host
            def request(self, method, path, headers): calls.append((self.host, headers))
            def getresponse(self):
                return fixtures.Response(302, headers={'Location': 'https://storage.example/file'})
            def close(self): pass
        # A token that coincides with an otherwise harmless standard header must
        # not be sent off-origin either.
        with self.assertRaisesRegex(cli.SafeError, 'header appears to contain the token'):
            cli.SecureClient('identity', Connection).open(fixtures.URL)
        self.assertEqual([host for host, _ in calls], ['civitai.com'])

    def test_caller_headers_allowlist_case_and_validation(self):
        sent = []
        class Connection:
            def __init__(self, *args, **kwargs): pass
            def request(self, method, path, headers): sent.append(headers)
            def getresponse(self): return fixtures.Response(200)
            def close(self): pass
        client = cli.SecureClient(fixtures.TOKEN, Connection)
        response = client.open(fixtures.URL, {'rAnGe': 'bytes=4-', 'IF-rAnGe': '"v1"'})
        response.close()
        self.assertEqual(sent[0]['Range'], 'bytes=4-')
        self.assertEqual(sent[0]['If-Range'], '"v1"')
        for headers in ({'authorization': 'Bearer secret'}, {'X-Secret': 'secret'},
                        {'Range': 'bytes=4-', 'range': 'bytes=5-'},
                        {'Range': 'bytes=0-\r\nX-Secret: secret'},
                        {'If-Range': '"' + nested_token(fixtures.TOKEN, 3) + '"'}):
            with self.subTest(headers=headers), self.assertRaises(cli.SafeError):
                client.open(fixtures.URL, headers)
        self.assertEqual(len(sent), 1)

    def test_repeated_percent_decoding_and_bound(self):
        for layers in (1, 2, 3, 4, 16, 20):
            encoded = nested_token(fixtures.TOKEN, layers)
            with self.subTest(layers=layers):
                with self.assertRaises(cli.SafeError):
                    cli.valid_url('https://civitai.com/file?x=' + encoded, initial=True, token=fixtures.TOKEN)
                self.assertFalse(cli.safe_etag('"' + encoded + '"', fixtures.TOKEN))
        deeply_nested_nonsecret = '%25' * 0 + '%252525252525252525252525252525252525252541'
        with self.assertRaises(cli.SafeError):
            cli.valid_url('https://civitai.com/?x=' + deeply_nested_nonsecret, initial=True, token=fixtures.TOKEN)
        self.assertFalse(cli.safe_etag('"' + deeply_nested_nonsecret + '"', fixtures.TOKEN))


if __name__ == '__main__':
    unittest.main()
