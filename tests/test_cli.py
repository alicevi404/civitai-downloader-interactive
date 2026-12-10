import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli

TOKEN = 'private-test-token-2026'
URL = 'https://civitai.com/api/download/models/9?type=Model'
BODY = b'abcdefgh'


class Response:
    def __init__(self, status=200, body=b'', headers=None):
        self.status = status
        self.data = io.BytesIO(body)
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.closed = False
    def getheader(self, name):
        return self.headers.get(name.lower())
    def read(self, size=-1):
        return self.data.read(size)
    def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, *responses):
        self.token = TOKEN
        self.responses = list(responses)
        self.requests = []
    def open(self, url, headers=None):
        self.requests.append((url, headers or {}))
        response = self.responses.pop(0)
        if not hasattr(response, 'final_url_sha256'):
            response.final_url_sha256 = hashlib.sha256(url.encode()).hexdigest()
        return response
    def open_metadata(self, url):
        return self.open(url)


def model_file(body=BODY, hashed=True, name='test.safetensors'):
    return {'id': 15, 'name': name, 'downloadUrl': URL,
            'hashes': {'SHA256': hashlib.sha256(body).hexdigest()} if hashed else {}}


def initial_response(body=BODY, declared=None, etag='"v1"'):
    if declared is None:
        declared = len(body)
    return Response(200, body, {'Content-Length': str(declared), 'ETag': etag})


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dfd = cli.safe_dir(self.tmp.name)
    def tearDown(self):
        os.close(self.dfd)
        self.tmp.cleanup()
    def path(self, name='test.safetensors'):
        return Path(self.tmp.name) / name
    def run_download(self, client, file=None):
        with contextlib.redirect_stdout(io.StringIO()):
            cli.download(client, self.dfd, 9, file or model_file())
    def partial(self, file=None):
        file = file or model_file()
        with self.assertRaises(cli.SafeError):
            self.run_download(FakeClient(initial_response(BODY[:4], declared=8)), file)
        self.assertEqual(self.path().with_name('test.safetensors.part').read_bytes(), BODY[:4])
    def resume(self, response, file=None):
        client = FakeClient(response)
        self.run_download(client, file)
        return client

    def test_good_hash_and_restrictive_state(self):
        self.partial()
        for suffix in ('.part', '.part.meta'):
            p = self.path().with_name('test.safetensors' + suffix)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertFalse(self.path().with_name('test.safetensors.part.lock').exists())
        self.resume(Response(206, BODY[4:], {'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'}))
        self.assertEqual(self.path().read_bytes(), BODY)
        self.assertFalse(self.path().with_name('test.safetensors.part').exists())
        self.assertFalse(self.path().with_name('test.safetensors.part.meta').exists())

    def test_resume_sends_validator_and_range(self):
        self.partial()
        client = self.resume(Response(206, BODY[4:], {'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'}))
        self.assertEqual(client.requests[0][1], {'Range': 'bytes=4-', 'If-Range': '"v1"'})

    def test_bad_resume_responses_refused(self):
        cases = [
            (200, {'Content-Length': '4', 'ETag': '"v1"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 3-7/8', 'ETag': '"v1"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 4-6/8', 'ETag': '"v1"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 4-7/9', 'ETag': '"v1"'}),
            (206, {'Content-Length': '3', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"changed"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': 'W/"v1"'}),
            (206, {'Content-Length': '4', 'Content-Range': 'bytes 4-7/*', 'ETag': '"v1"'}),
        ]
        for status, headers in cases:
            with self.subTest(status=status, headers=headers):
                # Each invalid response leaves the original partial untouched.
                if not self.path().with_name('test.safetensors.part').exists():
                    self.partial()
                with self.assertRaises(cli.SafeError):
                    self.resume(Response(status, BODY[4:], headers))
                self.assertEqual(self.path().with_name('test.safetensors.part').read_bytes(), BODY[:4])
                self.assertFalse(self.path().exists())

    def test_identity_change_refused(self):
        self.partial()
        for changed in ({**model_file(), 'id': 99},
                        {**model_file(), 'downloadUrl': URL + '&new=1'},
                        {**model_file(), 'hashes': {'SHA256': '0' * 64}}):
            with self.subTest(changed=changed):
                client = FakeClient()
                with self.assertRaisesRegex(cli.SafeError, 'identity'):
                    self.run_download(client, changed)
                self.assertEqual(client.requests, [])
        with self.assertRaisesRegex(cli.SafeError, 'identity'):
            cli.download(FakeClient(), self.dfd, 10, model_file())

    def test_modified_partial_refused(self):
        self.partial()
        self.path().with_name('test.safetensors.part').write_bytes(b'abce')
        with self.assertRaisesRegex(cli.SafeError, 'changed'):
            self.run_download(FakeClient())
        self.assertFalse(self.path().exists())

    def test_missing_strong_etag_refused(self):
        with self.assertRaises(cli.SafeError):
            self.run_download(FakeClient(initial_response(BODY[:4], declared=8, etag='W/"v1"')))
        with self.assertRaisesRegex(cli.SafeError, 'strong ETag'):
            self.run_download(FakeClient())

    def test_reflected_token_is_never_saved_as_a_validator(self):
        with self.assertRaises(cli.SafeError):
            self.run_download(FakeClient(initial_response(BODY[:4], declared=8, etag='"%s"' % TOKEN)))
        state = self.path('test.safetensors.part.meta').read_text()
        self.assertNotIn(TOKEN, state)
        with self.assertRaisesRegex(cli.SafeError, 'strong ETag'):
            self.run_download(FakeClient())

    def test_short_body_and_hash_mismatch_are_not_promoted(self):
        with self.assertRaisesRegex(cli.SafeError, 'shorter'):
            self.run_download(FakeClient(initial_response(BODY[:4], declared=8)))
        self.assertFalse(self.path().exists())
        # A fresh name tests a complete transfer with the wrong published digest.
        file = model_file(name='other.safetensors')
        file['hashes']['SHA256'] = '0' * 64
        with self.assertRaisesRegex(cli.SafeError, 'SHA256 mismatch'):
            self.run_download(FakeClient(initial_response()), file)
        self.assertFalse(self.path('other.safetensors').exists())
        self.assertTrue(self.path('other.safetensors.part').exists())
        self.assertTrue(self.path('other.safetensors.part.meta').exists())

    def test_empty_file_is_never_promoted(self):
        for hashed, name in ((True, 'empty-hash.safetensors'), (False, 'empty-nohash.safetensors')):
            with self.subTest(hashed=hashed):
                with self.assertRaisesRegex(cli.SafeError, 'empty'):
                    self.run_download(FakeClient(initial_response(b'')), model_file(b'', hashed=hashed, name=name))
                self.assertFalse(self.path(name).exists())

    def test_unverified_warning_and_length_rules(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.download(FakeClient(initial_response()), self.dfd, 9, model_file(hashed=False))
        self.assertIn('not hash-verified', output.getvalue())
        self.assertEqual(self.path().read_bytes(), BODY)
        no_info = model_file(hashed=False, name='missing.safetensors')
        with self.assertRaisesRegex(cli.SafeError, 'No response length'):
            self.run_download(FakeClient(Response(200, BODY)), no_info)
        self.assertFalse(self.path('missing.safetensors').exists())
        with_hash = model_file(name='hashonly.safetensors')
        self.run_download(FakeClient(Response(200, BODY)), with_hash)
        self.assertEqual(self.path('hashonly.safetensors').read_bytes(), BODY)

    def test_overlong_response_refused(self):
        with self.assertRaisesRegex(cli.SafeError, 'exceeded'):
            self.run_download(FakeClient(Response(200, BODY, {'Content-Length': '4'})))
        self.assertFalse(self.path().exists())

    def test_existing_file_or_symlink_never_clobbered(self):
        self.path().write_bytes(b'original')
        client = FakeClient()
        with self.assertRaisesRegex(cli.SafeError, 'already exists'):
            self.run_download(client)
        self.assertEqual(self.path().read_bytes(), b'original')
        self.assertEqual(client.requests, [])
        self.path().unlink()
        self.path().symlink_to('missing-target')
        with self.assertRaisesRegex(cli.SafeError, 'already exists'):
            self.run_download(FakeClient())
        self.assertTrue(self.path().is_symlink())

    def test_final_appearing_during_transfer_is_not_clobbered(self):
        owner = self
        class RaceResponse(Response):
            def read(self, size=-1):
                result = super().read(size)
                if not result:
                    owner.path().write_bytes(b'other process')
                return result
        with self.assertRaisesRegex(cli.SafeError, 'appeared'):
            self.run_download(FakeClient(RaceResponse(200, BODY, {'Content-Length': '8', 'ETag': '"v1"'})))
        self.assertEqual(self.path().read_bytes(), b'other process')
        self.assertTrue(self.path('test.safetensors.part').exists())

    def test_lock_exclusive(self):
        import fcntl
        fd = os.open('.', os.O_RDONLY | os.O_DIRECTORY, dir_fd=self.dfd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(cli.SafeError, 'lock'):
                self.run_download(FakeClient())
        finally:
            os.close(fd)

    def test_symlink_and_unsafe_state_mode_refused(self):
        self.path('test.safetensors.part').symlink_to('/etc/passwd')
        self.path('test.safetensors.part.meta').write_text('{}')
        os.chmod(self.path('test.safetensors.part.meta'), 0o600)
        with self.assertRaises(OSError):
            self.run_download(FakeClient())
        self.assertFalse(self.path().exists())
        self.path('test.safetensors.part').unlink()
        self.path('test.safetensors.part').write_bytes(b'')
        os.chmod(self.path('test.safetensors.part'), 0o644)
        with self.assertRaisesRegex(cli.SafeError, 'permissions'):
            self.run_download(FakeClient())

    def test_disk_reserve_refuses(self):
        with mock.patch.object(cli, 'available_bytes', return_value=cli.HEADROOM + 7):
            with self.assertRaisesRegex(cli.SafeError, 'disk space'):
                self.run_download(FakeClient(initial_response()))
        self.assertFalse(self.path().exists())

    def test_archive_metadata_and_magic_are_refused(self):
        file = model_file()
        file['metadata'] = {'format': 'ZIP'}
        with self.assertRaisesRegex(cli.SafeError, 'Archive'):
            self.run_download(FakeClient(), file)
        disguised = b'PK\x03\x04not-a-model'
        file = model_file(disguised)
        with self.assertRaisesRegex(cli.SafeError, 'Archive'):
            self.run_download(FakeClient(initial_response(disguised)), file)
        self.assertFalse(self.path().exists())
        self.assertEqual(self.path('test.safetensors.part').read_bytes(), disguised)


class InputAndMetadataTests(unittest.TestCase):
    def test_filename_rejections(self):
        for name in ('', '.', '..', '.hidden', '../evil.safetensors', 'x/y', 'x\\y',
                     'a\x1b[31m.safetensors', 'x\u202efoo', 'foo.', 'name ', 'x.zip',
                     'x.tar.gz', 'x' * 221, 'file?secret', TOKEN + '.safetensors'):
            with self.subTest(name=name), self.assertRaises(cli.SafeError):
                cli.filename_ok(name, TOKEN)
        self.assertEqual(cli.filename_ok('Fine model.safetensors'), 'Fine model.safetensors')

    def test_input_parsing(self):
        self.assertEqual(cli.parse_model_input('123'), (None, 123))
        self.assertEqual(cli.parse_model_input('https://civitai.com/models/123/slug?modelVersionId=456'), (123, 456))
        self.assertEqual(cli.parse_model_input('https://civitai.com/models/123?versionId=456'), (123, 456))
        self.assertEqual(cli.parse_model_input('https://civitai.com/models/123'), (123, None))
        for bad in ('https://civitai.com.evil.test/models/1', 'http://civitai.com/models/1',
                    'https://civitai.com/models/1?versionId=2&modelVersionId=3', '0'):
            with self.subTest(bad=bad), self.assertRaises(cli.SafeError):
                cli.parse_model_input(bad)

    def test_resolve_version_and_exact_file_download_url(self):
        version = {'id': 10, 'modelId': 2, 'name': 'v1', 'baseModel': 'SD 1.5', 'files': [model_file()]}
        model = {'id': 2, 'name': 'Model', 'type': 'LORA', 'modelVersions': [version]}
        def response(obj):
            data = json.dumps(obj).encode()
            return Response(200, data, {'Content-Length': str(len(data))})
        client = FakeClient(response(model), response(version))
        with mock.patch('builtins.input', side_effect=['1', '1']), contextlib.redirect_stdout(io.StringIO()):
            m, v, f = cli.resolve_selection(client, 2, None, TOKEN)
        self.assertEqual((m['id'], v['id'], f['downloadUrl']), (2, 10, URL))
        self.assertEqual([r[0] for r in client.requests], [cli.API_BASE + 'models/2', cli.API_BASE + 'model-versions/10'])

    def test_model_version_must_belong_to_requested_page(self):
        data = json.dumps({'id': 10, 'modelId': 3}).encode()
        client = FakeClient(Response(200, data, {'Content-Length': str(len(data))}))
        with self.assertRaisesRegex(cli.SafeError, 'does not belong'):
            cli.resolve_selection(client, 2, 10, TOKEN)

    def test_metadata_length_and_bounds(self):
        client = FakeClient(Response(200, b'{}', {'Content-Length': '10'}))
        with self.assertRaisesRegex(cli.SafeError, 'truncated'):
            cli.api_json(client, 'models/1')
        client = FakeClient(Response(200, b'', {'Content-Length': str(cli.MAX_METADATA + 1)}))
        with self.assertRaisesRegex(cli.SafeError, 'too large'):
            cli.api_json(client, 'models/1')

    def test_interactive_success_and_explicit_cancel(self):
        version = {'id': 9, 'modelId': 2, 'name': 'v1', 'baseModel': 'SD 1.5', 'files': [model_file()]}
        model = {'id': 2, 'name': 'Model', 'type': 'LORA'}
        def metadata(obj):
            data = json.dumps(obj).encode()
            return Response(200, data, {'Content-Length': str(len(data))})
        for answer, confirmed in (('no', False), ('', False), ('YES', True), ('yes', True), ('Y', True)):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as tmp:
                client = FakeClient(metadata(version), metadata(model), initial_response())
                inputs = ['', 'https://civitai.com/models/2?versionId=9', '1', '2', answer]
                stdout = io.StringIO()
                with mock.patch.object(cli.getpass, 'getpass', return_value=TOKEN), \
                     mock.patch.object(cli, 'read_saved_token', return_value=None), \
                     mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                     mock.patch.object(cli, 'SecureClient', return_value=client), \
                     mock.patch('builtins.input', side_effect=inputs), \
                     contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
                    result = cli.main(['--models-dir', tmp])
                self.assertEqual(result, 0 if confirmed else 1)
                self.assertEqual((Path(tmp) / 'loras/test.safetensors').exists(), confirmed)
                self.assertEqual(len(client.requests), 3 if confirmed else 2)
                self.assertNotIn(TOKEN, stdout.getvalue())
                if confirmed:
                    self.assertEqual(client.requests[-1][0], URL)


class NetworkTests(unittest.TestCase):
    def test_real_http_client_against_mock_server_with_redirect_and_resume(self):
        # Test-only transport maps both validated hostnames to an in-process
        # loopback server. Production uses PinnedHTTPSConnection, not this map.
        seen = []
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_GET(self):
                seen.append((self.path, self.headers.get('Authorization'),
                             self.headers.get('Range'), self.headers.get('If-Range')))
                if self.path.startswith('/api/download/'):
                    self.send_response(302)
                    self.send_header('Location', 'https://storage.example/file?signed=private')
                    self.end_headers()
                else:
                    self.send_response(206)
                    self.send_header('ETag', '"v1"')
                    self.send_header('Content-Length', '4')
                    self.send_header('Content-Range', 'bytes 4-7/8')
                    self.end_headers()
                    self.wfile.write(BODY[4:])
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        class TestConnection(http.client.HTTPConnection):
            def __init__(self, _host, _port, timeout, context):
                super().__init__('127.0.0.1', server.server_port, timeout=timeout)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dfd = cli.safe_dir(tmp)
                try:
                    first = initial_response(BODY[:4], declared=8)
                    first.final_url_sha256 = hashlib.sha256(b'https://storage.example/file?signed=private').hexdigest()
                    with self.assertRaises(cli.SafeError), contextlib.redirect_stdout(io.StringIO()):
                        cli.download(FakeClient(first), dfd, 9, model_file())
                    with contextlib.redirect_stdout(io.StringIO()):
                        cli.download(cli.SecureClient(TOKEN, TestConnection), dfd, 9, model_file())
                    self.assertEqual((Path(tmp) / 'test.safetensors').read_bytes(), BODY)
                finally:
                    os.close(dfd)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][1], 'Bearer ' + TOKEN)
            self.assertIsNone(seen[1][1])
            self.assertEqual(seen[1][2:], ('bytes=4-', '"v1"'))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_redirect_bearer_stripped_permanently_and_urls_not_printed(self):
        calls = []
        responses = [Response(302, headers={'Location': 'https://storage.example/path?signed=secret'}),
                     Response(302, headers={'Location': 'https://civitai.com/back'}),
                     Response(200, b'ok')]
        class Connection:
            def __init__(self, host, port, **kwargs):
                self.host = host
            def request(self, method, path, headers):
                calls.append((self.host, path, headers.copy()))
            def getresponse(self):
                return responses.pop(0)
            def close(self):
                pass
        client = cli.SecureClient(TOKEN, Connection)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            response = client.open(URL)
            self.assertEqual(response.read(), b'ok')
            response.close()
        self.assertEqual(calls[0][2]['Authorization'], 'Bearer ' + TOKEN)
        self.assertNotIn('Authorization', calls[1][2])
        self.assertNotIn('Authorization', calls[2][2])
        self.assertNotIn(TOKEN, output.getvalue())
        self.assertNotIn('signed=secret', output.getvalue())

    def test_redirect_policy_rejects_token_url_non_https_and_too_many_hops(self):
        for location in ('http://evil.example/x', 'https://evil.example/x?token=' + TOKEN,
                         'https://u:p@evil.example/x', 'https://evil.example:444/x'):
            class Connection:
                def __init__(self, *a, **k): pass
                def request(self, *a, **k): pass
                def getresponse(self): return Response(302, headers={'Location': location})
                def close(self): pass
            with self.subTest(location=location), self.assertRaises(cli.SafeError):
                cli.SecureClient(TOKEN, Connection).open(URL)
        class LoopConnection:
            def __init__(self, *a, **k): pass
            def request(self, *a, **k): pass
            def getresponse(self): return Response(302, headers={'Location': '/again'})
            def close(self): pass
        with self.assertRaisesRegex(cli.SafeError, 'limit'):
            cli.SecureClient(TOKEN, LoopConnection).open(URL)

    def test_public_ip_policy_and_pinned_tls(self):
        for ip in ('127.0.0.1', '10.0.0.1', '169.254.169.254', '::1', '::ffff:127.0.0.1', '224.0.0.1',
                   '192.0.0.9', '2002:0a00:0001::1', '64:ff9b::a00:1', '64:ff9b:1::1', '3fff::1'):
            self.assertFalse(cli.public_ip(ip), ip)
        self.assertTrue(cli.public_ip('8.8.8.8'))
        calls = []
        class Sock:
            def __init__(self, *args): calls.append(('socket', args))
            def settimeout(self, timeout): pass
            def connect(self, addr): calls.append(('connect', addr))
            def close(self): pass
        class Context:
            def wrap_socket(self, sock, server_hostname):
                calls.append(('tls', server_hostname))
                return sock
        dns = [(2, 1, 6, '', ('127.0.0.1', 443)), (2, 1, 6, '', ('8.8.8.8', 443))]
        with mock.patch.object(cli.socket, 'getaddrinfo', return_value=dns), mock.patch.object(cli.socket, 'socket', Sock):
            connection = cli.PinnedHTTPSConnection('storage.example', 443, timeout=10, context=Context())
            connection.connect()
        self.assertIn(('connect', ('8.8.8.8', 443)), calls)
        self.assertNotIn(('connect', ('127.0.0.1', 443)), calls)
        self.assertIn(('tls', 'storage.example'), calls)

    def test_main_sanitizes_exception_and_display(self):
        error = OSError('leak ' + TOKEN + ' https://civitai.com/?key=secret')
        stream = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=TOKEN), \
             mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
             mock.patch('builtins.input', return_value='1'), \
             mock.patch.object(cli, 'resolve_selection', side_effect=error), \
             contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            result = cli.main(['--models-dir', '/tmp'])
        self.assertEqual(result, 1)
        self.assertNotIn(TOKEN, stream.getvalue())
        self.assertNotIn('https://', stream.getvalue())
        self.assertNotIn(TOKEN, cli.clean_text('abc' + TOKEN + ' https://civitai.com/?private', TOKEN))
        self.assertNotIn('https://', cli.clean_text('https://evil.test/?x=1'))


class TokenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.home_patch = mock.patch.object(cli.Path, 'home', return_value=self.home)
        self.home_patch.start()
    def tearDown(self):
        self.home_patch.stop()
        self.tmp.cleanup()
    def test_save_read_modes_and_no_overwrite(self):
        cli.save_token(TOKEN)
        directory = self.home / '.config/civitai-safe'
        token = directory / 'token'
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)
        self.assertEqual(cli.read_saved_token(), TOKEN)
        with self.assertRaises(FileExistsError):
            cli.save_token('another-secret-token')
        self.assertEqual(token.read_text().strip(), TOKEN)
    def test_symlink_and_unsafe_permissions_refused(self):
        (self.home / '.config').symlink_to('/tmp')
        with self.assertRaises(OSError):
            cli.save_token(TOKEN)
        (self.home / '.config').unlink()
        cli.save_token(TOKEN)
        token = self.home / '.config/civitai-safe/token'
        os.chmod(token, 0o644)
        with self.assertRaises(cli.SafeError):
            cli.read_saved_token()
        token.unlink()
        token.symlink_to('/etc/passwd')
        with self.assertRaises(OSError):
            cli.read_saved_token()
    def test_hidden_memory_default(self):
        with mock.patch.object(cli.getpass, 'getpass', return_value=TOKEN), mock.patch('builtins.input', return_value=''):
            self.assertEqual(cli.obtain_token(), TOKEN)
        self.assertFalse((self.home / '.config').exists())


if __name__ == '__main__':
    unittest.main()
