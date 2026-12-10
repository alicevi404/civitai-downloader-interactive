"""Offline tests of NSFW origin selection, redirects, prompts and transfers.

All URLs, tokens, metadata and model bytes below are synthetic. Network calls
are forbidden, and tests that use local preferences have a temporary HOME.
"""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli

PinnedHTTPSConnection = cli.PinnedHTTPSConnection


TOKEN = 'synthetic-private-token-2026'
BODY = b'abcdefgh'
DIGEST = hashlib.sha256(BODY).hexdigest()
RED_BASE = 'https://civitai.red/api/v1/'
COM_BASE = 'https://civitai.com/api/v1/'
RED_FILE = 'https://civitai.red/api/download/models/6202?fileId=6459'


class Response:
    def __init__(self, status=200, body=b'', headers=None):
        self.status = status
        self.body = io.BytesIO(body)
        self.headers = {key.lower(): value for key, value in (headers or {}).items()}
        self.closed = False

    def getheader(self, name):
        return self.headers.get(name.lower())

    def read(self, size=-1):
        return self.body.read(size)

    def close(self):
        self.closed = True


def json_response(value):
    body = json.dumps(value).encode('utf-8')
    return Response(200, body, {'Content-Length': str(len(body))})


class ScriptedTransport:
    """A connection factory that can only consume prearranged responses."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def connect(self, host, port, **kwargs):
        owner = self

        class Connection:
            def request(self, method, target, headers):
                owner.calls.append((host, port, method, target, dict(headers)))

            def getresponse(self):
                if not owner.responses:
                    raise AssertionError('Unexpected request; no scripted response remains')
                return owner.responses.pop(0)

            def close(self):
                pass

        return Connection()


class OfflineTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        home = Path(self.home.name)
        # Neither DNS nor a default connection may be used in these tests.
        patches = [mock.patch.dict(os.environ, {'HOME': str(home)}),
                   mock.patch.object(cli.Path, 'home', return_value=home),
                   mock.patch.object(cli.socket, 'getaddrinfo',
                                     side_effect=AssertionError('Unexpected DNS')),
                   mock.patch.object(cli, 'PinnedHTTPSConnection',
                                     side_effect=AssertionError('Unexpected network connection'))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)


class OriginAndSelectorTests(OfflineTest):
    def test_initial_origin_exact_host_and_port_allowlist(self):
        for host in ('civitai.com', 'civitai.red'):
            for authority in (host, host.upper(), host + ':443', host.upper() + ':443'):
                with self.subTest(host=host, authority=authority):
                    self.assertEqual(cli.valid_url('https://' + authority + '/a?x=%2F',
                                                   initial=True, initial_host=host),
                                     (host, '/a?x=%2F'))
            for authority in (host + '.evil.example', 'evil-' + host, host + '.',
                              host + ':444', host + ':0443', host + ':',
                              'user@' + host, ':pass@' + host,
                              'user:pass@' + host, host + '@evil.example'):
                with self.subTest(host=host, authority=authority):
                    with self.assertRaises(cli.SafeError):
                        cli.valid_url('https://' + authority + '/a', initial=True,
                                      initial_host=host, token=TOKEN)
        for url, host in (('https://civitai.red/a', 'civitai.com'),
                          ('https://civitai.com/a', 'civitai.red'),
                          ('https://storage.example/a', 'storage.example')):
            with self.subTest(url=url, host=host), self.assertRaises(cli.SafeError):
                cli.valid_url(url, initial=True, initial_host=host)

    def test_malformed_url_and_secrets_are_refused_without_disclosure(self):
        encoded = ''.join('%%%02X' % ord(char) for char in TOKEN)
        twice = encoded.replace('%', '%25')
        too_nested = '%41'
        for _ in range(cli.MAX_DECODE_ROUNDS + 1):
            too_nested = too_nested.replace('%', '%25')
        urls = [
            'http://civitai.red/a', 'ftp://civitai.red/a',
            'https://civitai.red/a#fragment', 'https://civitai.red:bad/a',
            'https://civitai.red:65536/a', 'https://@civitai.red/a',
            'https://civitai.red/a?token=' + TOKEN,
            'https://civitai.red/' + encoded,
            'https://civitai.red/a?key=' + twice,
            'https://civitai.red/a?value=' + too_nested,
            'https://civitai.red/a\nheader',
        ]
        for url in urls:
            with self.subTest(url=url), self.assertRaises(cli.SafeError) as raised:
                cli.valid_url(url, initial=True, initial_host='civitai.red', token=TOKEN)
            self.assertNotIn(TOKEN, str(raised.exception))

    def test_page_links_accept_both_origins_without_changing_client_mode(self):
        for host in ('civitai.com', 'civitai.red'):
            for suffix, expected in (('/models/4384/slug?modelVersionId=6202', (4384, 6202)),
                                     ('/models/4384?versionId=6202', (4384, 6202)),
                                     ('/models/4384', (4384, None))):
                for port in ('', ':443'):
                    with self.subTest(host=host, port=port, suffix=suffix):
                        self.assertEqual(cli.parse_model_input('https://' + host + port + suffix), expected)
        self.assertEqual(cli.parse_model_input('6202'), (None, 6202))
        for url in ('http://civitai.red/models/1', 'https://civitai.red.evil/models/1',
                    'https://civitai.red:444/models/1', 'https://u@civitai.red/models/1',
                    'https://civitai.red/models/1#section',
                    'https://civitai.red/models/1?versionId=2&modelVersionId=3'):
            with self.subTest(url=url), self.assertRaises(cli.SafeError):
                cli.parse_model_input(url)

    def test_selected_url_preserves_exact_red_and_swaps_only_canonical_com_host(self):
        red = cli.SecureClient(TOKEN, nsfw=True)
        standard = cli.SecureClient(TOKEN)
        cases = [
            ('https://civitai.com/api/download/models/6202?type=Model&format=SafeTensor&size=pruned&fp=fp16&fileId=6459',
             'https://civitai.red/api/download/models/6202?type=Model&format=SafeTensor&size=pruned&fp=fp16&fileId=6459'),
            ('HTTPS://CIVITAI.COM:443/a/%2f%2F/%7e?b=a+b&x=%2f&x=%2F&blank=&flag',
             'HTTPS://civitai.red:443/a/%2f%2F/%7e?b=a+b&x=%2f&x=%2F&blank=&flag'),
            ('https://civitai.com:443/api/download/models/7?',
             'https://civitai.red:443/api/download/models/7?'),
        ]
        for original, expected in cases:
            with self.subTest(original=original):
                self.assertEqual(cli.selected_download_url(red, original, TOKEN), expected)
                self.assertEqual(cli.selected_download_url(standard, original, TOKEN), original)
        exact_red = 'https://CIVITAI.RED:443/a/%2f%2F?fileId=6459&x=a+b&x=%2F'
        self.assertEqual(cli.selected_download_url(red, exact_red, TOKEN), exact_red)
        with self.assertRaises(cli.SafeError):
            cli.selected_download_url(standard, exact_red, TOKEN)
        for url in ('https://civitai.com.evil/a?fileId=1', 'https://u@civitai.com/a',
                    'https://civitai.com:444/a', 'https://civitai.red/a#fragment',
                    'http://civitai.com/a', 'https://civitai.com/a?token=' + TOKEN,
                    'https://civitai.com/a?token=' + ''.join('%%%02X' % ord(c) for c in TOKEN)):
            with self.subTest(url=url), self.assertRaises(cli.SafeError):
                cli.selected_download_url(red, url, TOKEN)


class MetadataAndRedirectTests(OfflineTest):
    def test_tls_uses_selected_host_and_only_public_resolved_addresses(self):
        for host in ('civitai.com', 'civitai.red'):
            with self.subTest(host=host):
                calls = []
                class Socket:
                    def __init__(self, *args): pass
                    def settimeout(self, timeout): pass
                    def connect(self, address): calls.append(('connect', address))
                    def close(self): pass
                class Context:
                    def wrap_socket(self, sock, server_hostname):
                        calls.append(('tls', server_hostname))
                        return sock
                addresses = [(2, 1, 6, '', ('127.0.0.1', 443)),
                             (2, 1, 6, '', ('8.8.8.8', 443))]
                with mock.patch.object(cli.socket, 'getaddrinfo', return_value=addresses) as dns, \
                        mock.patch.object(cli.socket, 'socket', Socket):
                    connection = PinnedHTTPSConnection(host, 443, timeout=10, context=Context())
                    connection.connect()
                dns.assert_called_once_with(host, 443, type=cli.socket.SOCK_STREAM)
                self.assertEqual(calls, [('connect', ('8.8.8.8', 443)), ('tls', host)])

    def test_client_mode_selects_api_base_and_initial_origin(self):
        for mode, base, good, bad in (
                (False, COM_BASE, 'https://civitai.com/a', 'https://civitai.red/a'),
                (True, RED_BASE, 'https://civitai.red/a', 'https://civitai.com/a')):
            transport = ScriptedTransport([json_response({'ok': True}), Response(200, b'good')])
            client = cli.SecureClient(TOKEN, transport.connect, nsfw=mode)
            with self.subTest(mode=mode):
                self.assertEqual(client.api_base, base)
                self.assertEqual(cli.api_json(client, 'models/1'), {'ok': True})
                response = client.open(good)
                self.assertEqual(response.read(), b'good')
                response.close()
                with self.assertRaises(cli.SafeError):
                    client.open(bad)
                self.assertEqual([call[0] for call in transport.calls],
                                 [client.api_host, client.api_host])
                self.assertEqual(transport.calls[0][3], '/api/v1/models/1')
                self.assertTrue(all(call[4]['Authorization'] == 'Bearer ' + TOKEN
                                    for call in transport.calls))

    def test_metadata_redirect_is_same_origin_only(self):
        for location in ('/api/v1/models/1?redirected=%2F',
                         'https://civitai.red:443/api/v1/models/1?redirected=%2F'):
            with self.subTest(location=location):
                transport = ScriptedTransport([Response(302, headers={'Location': location}),
                                               json_response({'ok': True})])
                client = cli.SecureClient(TOKEN, transport.connect, nsfw=True)
                self.assertEqual(cli.api_json(client, 'models/1'), {'ok': True})
                self.assertEqual([call[0] for call in transport.calls], ['civitai.red'] * 2)
                self.assertEqual(transport.calls[1][3], '/api/v1/models/1?redirected=%2F')
                self.assertTrue(all(call[4]['Authorization'] == 'Bearer ' + TOKEN
                                    for call in transport.calls))
        for location in ('https://civitai.com/api/v1/models/1',
                         'https://storage.example/api/v1/models/1'):
            with self.subTest(location=location):
                transport = ScriptedTransport([Response(302, headers={'Location': location})])
                client = cli.SecureClient(TOKEN, transport.connect, nsfw=True)
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    with self.assertRaises(cli.SafeError) as raised:
                        cli.api_json(client, 'models/1')
                self.assertEqual(len(transport.calls), 1)
                self.assertNotIn(TOKEN, output.getvalue() + str(raised.exception))

    def test_file_redirect_strips_bearer_permanently(self):
        for off_host in ('storage.example', 'civitai.com'):
            with self.subTest(off_host=off_host):
                off_url = 'https://' + off_host + '/object?signed=synthetic-secret'
                transport = ScriptedTransport([
                    Response(302, headers={'Location': off_url}),
                    Response(302, headers={'Location': 'https://civitai.red/back?fileId=6459'}),
                    Response(200, b'ok'),
                ])
                client = cli.SecureClient(TOKEN, transport.connect, nsfw=True)
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    response = client.open(RED_FILE, {'Range': 'bytes=4-', 'If-Range': '"v1"'})
                    self.assertEqual(response.read(), b'ok')
                    self.assertEqual(response.final_url_sha256,
                                     hashlib.sha256(b'https://civitai.red/back?fileId=6459').hexdigest())
                    response.close()
                self.assertEqual([call[0] for call in transport.calls],
                                 ['civitai.red', off_host, 'civitai.red'])
                self.assertEqual(transport.calls[0][4]['Authorization'], 'Bearer ' + TOKEN)
                for call in transport.calls[1:]:
                    headers = call[4]
                    self.assertFalse(any(key.lower() == 'authorization' for key in headers))
                    self.assertFalse(any(TOKEN in value for value in headers.values()))
                    self.assertEqual(headers['Range'], 'bytes=4-')
                    self.assertEqual(headers['If-Range'], '"v1"')
                self.assertNotIn(TOKEN, output.getvalue())
                self.assertNotIn('synthetic-secret', output.getvalue())

    def test_redirects_with_token_or_unsafe_locations_are_rejected_before_second_request(self):
        encoded = ''.join('%%%02X' % ord(c) for c in TOKEN).replace('%', '%25')
        locations = ('http://storage.example/object', 'https://u:p@storage.example/object',
                     'https://storage.example:444/object', 'https://storage.example/object#x',
                     'https://storage.example/object?key=' + TOKEN,
                     'https://storage.example/object?key=' + encoded)
        for location in locations:
            with self.subTest(location=location):
                transport = ScriptedTransport([Response(302, headers={'Location': location})])
                client = cli.SecureClient(TOKEN, transport.connect, nsfw=True)
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    with self.assertRaises(cli.SafeError) as raised:
                        client.open(RED_FILE)
                self.assertEqual(len(transport.calls), 1)
                self.assertNotIn(TOKEN, output.getvalue() + str(raised.exception))

    def test_token_bearing_caller_headers_never_reach_any_origin(self):
        encoded = ''.join('%%%02X' % ord(c) for c in TOKEN).replace('%', '%25')
        for headers in ({'Authorization': 'Bearer ' + TOKEN},
                        {'If-Range': '"' + TOKEN + '"'},
                        {'If-Range': '"' + encoded + '"'}):
            with self.subTest(headers=headers):
                transport = ScriptedTransport([])
                client = cli.SecureClient(TOKEN, transport.connect, nsfw=True)
                with self.assertRaises(cli.SafeError) as raised:
                    client.open(RED_FILE, headers)
                self.assertEqual(transport.calls, [])
                self.assertNotIn(TOKEN, str(raised.exception))


class MarkerTests(OfflineTest):
    class Stream(io.StringIO):
        def __init__(self, is_tty):
            super().__init__()
            self._is_tty = is_tty

        def isatty(self):
            return self._is_tty

    def render_review(self, mode, tty, environment):
        model = {'id': 1, 'name': 'Synthetic model', 'type': 'Checkpoint'}
        version = {'id': 2, 'modelId': 1, 'name': 'v2', 'baseModel': 'SD',
                   'files': [{'id': 3, 'name': 'model.safetensors',
                              'downloadUrl': RED_FILE if mode else RED_FILE.replace('.red/', '.com/')} ]}
        client = mock.Mock(nsfw=mode)
        output = self.Stream(tty)
        with mock.patch.dict(os.environ, environment, clear=True), \
                mock.patch.object(cli, 'api_json', side_effect=[version, model]), \
                mock.patch('builtins.input', return_value='1'), \
                contextlib.redirect_stdout(output):
            cli.resolve_selection(client, 1, 2, TOKEN)
        return output.getvalue()

    def test_marker_once_on_model_review_line_color_only_on_suitable_tty(self):
        cases = [(True, {'TERM': 'xterm-256color'}, True),
                 (False, {'TERM': 'xterm-256color'}, False),
                 (True, {'TERM': 'xterm', 'NO_COLOR': ''}, False),
                 (True, {}, False),
                 (True, {'TERM': 'dumb'}, False)]
        for tty, env, colored in cases:
            with self.subTest(tty=tty, env=env):
                output = self.render_review(True, tty, env)
                self.assertEqual(output.count('NSFW MODE'), 1)
                review = next(line for line in output.splitlines() if line.startswith('Model:'))
                self.assertIn('NSFW MODE', review)
                self.assertEqual('\x1b[31mNSFW MODE\x1b[0m' in review, colored)
                if not colored:
                    self.assertNotIn('\x1b', output)
                self.assertNotIn(TOKEN, output)
        self.assertNotIn('NSFW MODE', self.render_review(False, True, {'TERM': 'xterm'}))


class PreferenceAndFlagTests(OfflineTest):
    def test_interactive_prompt_uses_saved_default_and_saves_answer(self):
        state = {'value': False}
        def read(*_args):
            return state['value']
        def write(value, *_args):
            state['value'] = value
        with mock.patch.object(cli.nsfw_preferences, 'read_preference', side_effect=read) as load, \
                mock.patch.object(cli.nsfw_preferences, 'write_preference', side_effect=write) as save, \
                mock.patch('builtins.input', side_effect=['', 'yes', '', 'no']) as prompt:
            self.assertFalse(cli.select_nsfw_mode(None))
            self.assertTrue(cli.select_nsfw_mode(None))
            self.assertTrue(cli.select_nsfw_mode(None))
            self.assertFalse(cli.select_nsfw_mode(None))
        self.assertEqual(load.call_count, 4)
        self.assertEqual([call.args[0] for call in save.call_args_list], [False, True, True, False])
        self.assertEqual([call.args[0] for call in prompt.call_args_list],
                         ['Enable NSFW mode? [y/N]: ', 'Enable NSFW mode? [y/N]: ',
                          'Enable NSFW mode? [Y/n]: ', 'Enable NSFW mode? [Y/n]: '])

    def test_explicit_mode_never_reads_writes_or_prompts(self):
        with mock.patch.object(cli.nsfw_preferences, 'read_preference') as load, \
                mock.patch.object(cli.nsfw_preferences, 'write_preference') as save, \
                mock.patch.object(cli, 'ask_yes_no') as prompt:
            self.assertTrue(cli.select_nsfw_mode(True))
            self.assertFalse(cli.select_nsfw_mode(False))
        load.assert_not_called()
        save.assert_not_called()
        prompt.assert_not_called()

    def test_preference_errors_default_off_and_are_sanitized(self):
        output = io.StringIO()
        with mock.patch.object(cli.nsfw_preferences, 'read_preference',
                               side_effect=cli.nsfw_preferences.PreferenceError(TOKEN)), \
                mock.patch.object(cli.nsfw_preferences, 'write_preference') as save, \
                mock.patch.object(cli, 'ask_yes_no', return_value=True) as prompt, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertTrue(cli.select_nsfw_mode(None))
        self.assertFalse(prompt.call_args.kwargs['default'])
        save.assert_not_called()
        self.assertNotIn(TOKEN, output.getvalue())
        output = io.StringIO()
        with mock.patch.object(cli.nsfw_preferences, 'read_preference', return_value=False), \
                mock.patch.object(cli.nsfw_preferences, 'write_preference',
                                  side_effect=cli.nsfw_preferences.PreferenceError(TOKEN)), \
                mock.patch.object(cli, 'ask_yes_no', return_value=True), \
                contextlib.redirect_stderr(output):
            self.assertTrue(cli.select_nsfw_mode(None))
        self.assertNotIn(TOKEN, output.getvalue())

    def test_eof_does_not_save_preference(self):
        with mock.patch.object(cli.nsfw_preferences, 'read_preference', return_value=True), \
                mock.patch.object(cli.nsfw_preferences, 'write_preference') as save, \
                mock.patch('builtins.input', side_effect=EOFError):
            with self.assertRaises(cli.SafeError):
                cli.select_nsfw_mode(None)
        save.assert_not_called()

    def test_preference_is_local_and_explicit_overrides_are_not_persisted(self):
        with mock.patch('builtins.input', return_value='yes'):
            self.assertTrue(cli.select_nsfw_mode(None))
        preference = Path(self.home.name) / '.config/civitai-safe/preferences.json'
        self.assertEqual(json.loads(preference.read_text()), {'nsfw': True})
        with mock.patch('builtins.input', side_effect=AssertionError('flag must not prompt')):
            self.assertFalse(cli.select_nsfw_mode(False))
        self.assertEqual(json.loads(preference.read_text()), {'nsfw': True})
        with mock.patch('builtins.input', return_value='') as prompt:
            self.assertTrue(cli.select_nsfw_mode(None))
        self.assertIn('[Y/n]', prompt.call_args.args[0])

    def test_main_flags_override_only_this_run_and_select_after_token_before_model(self):
        for args, explicit, link in (([], None, 'https://civitai.red/models/10'),
                                     (['--nsfw'], True, 'https://civitai.com/models/10'),
                                     (['--no-nsfw'], False, 'https://civitai.red/models/10')):
            with self.subTest(args=args):
                events = []
                mode = bool(explicit)
                def token():
                    events.append('token')
                    return TOKEN
                def select(value):
                    events.append(('mode', value))
                    return mode
                def model_input(_prompt):
                    events.append('input')
                    return link
                def client_factory(token_value, *, nsfw):
                    events.append(('client', token_value, nsfw))
                    return mock.Mock(nsfw=nsfw)
                def stop(*_args, **_kwargs):
                    events.append('resolve')
                    raise cli.SafeError('Stopped for test.')
                output = io.StringIO()
                with mock.patch.object(cli, 'obtain_token', side_effect=token), \
                        mock.patch.object(cli.comfy_extra_paths, 'yaml', object()), \
                        mock.patch.object(cli, 'select_nsfw_mode', side_effect=select), \
                        mock.patch.object(cli, 'SecureClient', side_effect=client_factory), \
                        mock.patch.object(cli, 'resolve_selection', side_effect=stop), \
                        mock.patch('builtins.input', side_effect=model_input), \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    self.assertEqual(cli.main(args), 1)
                self.assertEqual(events, ['token', ('mode', explicit), 'input',
                                          ('client', TOKEN, mode), 'resolve'])
                self.assertNotIn(TOKEN, output.getvalue())

    def test_main_flags_use_real_selector_without_preference_io(self):
        for flag, mode, page in (('--nsfw', True, 'https://civitai.com/models/10'),
                                 ('--no-nsfw', False, 'https://civitai.red/models/10')):
            with self.subTest(flag=flag):
                output = io.StringIO()
                with mock.patch.object(cli, 'obtain_token', return_value=TOKEN), \
                        mock.patch.object(cli.comfy_extra_paths, 'yaml', object()), \
                        mock.patch.object(cli.nsfw_preferences, 'read_preference') as load, \
                        mock.patch.object(cli.nsfw_preferences, 'write_preference') as save, \
                        mock.patch.object(cli, 'SecureClient') as client, \
                        mock.patch.object(cli, 'resolve_selection', side_effect=cli.SafeError('Stopped.')), \
                        mock.patch('builtins.input', return_value=page) as prompt, \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    self.assertEqual(cli.main([flag]), 1)
                load.assert_not_called()
                save.assert_not_called()
                prompt.assert_called_once()
                self.assertIn('Model page', prompt.call_args.args[0])
                client.assert_called_once_with(TOKEN, nsfw=mode)
                self.assertNotIn(TOKEN, output.getvalue())

    def test_main_rejects_conflicting_flags_before_token_or_preference(self):
        with mock.patch.object(cli, 'obtain_token') as token, \
                mock.patch.object(cli, 'select_nsfw_mode') as select, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                cli.main(['--nsfw', '--no-nsfw'])
        self.assertEqual(raised.exception.code, 2)
        token.assert_not_called()
        select.assert_not_called()


class EndToEndTests(OfflineTest):
    def test_changing_mode_refuses_to_resume_a_different_request_identity(self):
        original_url = 'https://civitai.com/api/download/models/6202?fileId=6459'
        selected_file = {'id': 6459, 'name': 'chosen.safetensors',
                         'downloadUrl': original_url, 'hashes': {'SHA256': DIGEST}}

        class PartialClient:
            token = TOKEN
            nsfw = False
            def open(self, url, headers=None):
                response = Response(200, BODY[:4], {'Content-Length': '8', 'ETag': '"v1"'})
                response.final_url_sha256 = hashlib.sha256(url.encode()).hexdigest()
                return response

        class RedClient:
            token = TOKEN
            nsfw = True
            def open(self, url, headers=None):
                raise AssertionError('A changed identity must not be requested')

        with tempfile.TemporaryDirectory() as directory:
            dfd = cli.safe_dir(directory)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(cli.SafeError, 'shorter'):
                        cli.download(PartialClient(), dfd, 6202, selected_file)
                    with self.assertRaisesRegex(cli.SafeError, 'identity'):
                        cli.download(RedClient(), dfd, 6202, selected_file)
                self.assertEqual((Path(directory) / 'chosen.safetensors.part').read_bytes(), BODY[:4])
                self.assertFalse((Path(directory) / 'chosen.safetensors').exists())
            finally:
                os.close(dfd)

    def test_red_selection_com_file_and_storage_transfer_with_identity(self):
        original_url = ('https://civitai.com:443/api/download/models/6202/%2Fraw'
                        '?type=Model&format=SafeTensor&size=pruned&fp=fp16&fileId=6459'
                        '&x=a+b&x=%2f&blank=')
        selected_url = original_url.replace('civitai.com', 'civitai.red', 1)
        storage_url = 'https://storage.example/object/%2Fmodel?signed=synthetic-secret&x=%2f'
        selected_file = {'id': 6459, 'name': 'chosen.safetensors', 'type': 'Pruned Model',
                         'sizeKB': 1, 'metadata': {'format': 'SafeTensor', 'fp': 'fp16'},
                         'downloadUrl': original_url, 'hashes': {'SHA256': DIGEST}}
        other_file = {'id': 111, 'name': 'other.safetensors', 'type': 'Model',
                      'metadata': {'format': 'SafeTensor'},
                      'downloadUrl': 'https://civitai.com/api/download/models/6202?fileId=111',
                      'hashes': {'SHA256': DIGEST}}
        version = {'id': 6202, 'modelId': 4384, 'name': 'Selected version',
                   'baseModel': 'SD 1.5', 'files': [other_file, selected_file]}
        model = {'id': 4384, 'name': 'Synthetic ' + TOKEN + ' https://private.example/a',
                 'type': 'Checkpoint', 'modelVersions': [
                     {'id': 9999, 'name': 'Other version', 'baseModel': 'SDXL'},
                     {'id': 6202, 'name': 'Selected version', 'baseModel': 'SD 1.5'}]}
        transport = ScriptedTransport([json_response(model), json_response(version),
                                       Response(302, headers={'Location': storage_url}),
                                       Response(200, BODY, {'Content-Length': '8', 'ETag': '"v1"'})])
        real_client = cli.SecureClient
        real_write_state = cli.write_state
        snapshots = []
        def capture_state(dirfd, name, oldfd, state, token):
            snapshots.append(copy.deepcopy(state))
            return real_write_state(dirfd, name, oldfd, state, token)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, \
                mock.patch.object(cli, 'obtain_token', return_value=TOKEN), \
                mock.patch.object(cli.comfy_extra_paths, 'yaml', object()), \
                mock.patch.object(cli, 'SecureClient',
                                  side_effect=lambda token, *, nsfw: real_client(token, transport.connect, nsfw=nsfw)), \
                mock.patch.object(cli, 'write_state', side_effect=capture_state), \
                mock.patch.object(cli, 'download', wraps=cli.download) as download, \
                mock.patch('builtins.input', side_effect=[
                    'https://civitai.red/models/4384/example', '2', '2', '', 'yes']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = cli.main(['--nsfw', '--models-dir', root, '--ignore-extra-paths'])
            saved = Path(root) / 'checkpoints/chosen.safetensors'
            self.assertEqual(result, 0, output.getvalue())
            self.assertEqual(saved.read_bytes(), BODY)
            self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), DIGEST)
            self.assertFalse((saved.parent / 'other.safetensors').exists())
            self.assertFalse((saved.parent / 'chosen.safetensors.part').exists())
        self.assertEqual(download.call_count, 1)
        self.assertEqual(download.call_args.args[2], 6202)
        self.assertEqual(download.call_args.args[3], selected_file)
        self.assertEqual([(c[0], c[1], c[2], c[3]) for c in transport.calls], [
            ('civitai.red', 443, 'GET', '/api/v1/models/4384'),
            ('civitai.red', 443, 'GET', '/api/v1/model-versions/6202'),
            ('civitai.red', 443, 'GET', '/api/download/models/6202/%2Fraw'
             '?type=Model&format=SafeTensor&size=pruned&fp=fp16&fileId=6459&x=a+b&x=%2f&blank='),
            ('storage.example', 443, 'GET', '/object/%2Fmodel?signed=synthetic-secret&x=%2f'),
        ])
        for call in transport.calls[:3]:
            self.assertEqual(call[4]['Authorization'], 'Bearer ' + TOKEN)
        self.assertFalse(any(key.lower() == 'authorization' for key in transport.calls[-1][4]))
        self.assertFalse(any(TOKEN in value for value in transport.calls[-1][4].values()))
        self.assertEqual(snapshots[-1]['identity'], {
            'version_id': 6202, 'file_id': 6459, 'filename': 'chosen.safetensors',
            'expected_sha256': DIGEST,
            'url_sha256': hashlib.sha256(selected_url.encode()).hexdigest()})
        self.assertEqual(snapshots[-1]['final_url_sha256'], hashlib.sha256(storage_url.encode()).hexdigest())
        self.assertEqual(snapshots[-1]['offset'], 8)
        self.assertEqual(snapshots[-1]['prefix_sha256'], DIGEST)
        text = output.getvalue()
        self.assertEqual(text.count('NSFW MODE'), 1)
        review = next(line for line in text.splitlines() if line.startswith('Model:'))
        self.assertIn('Type: Checkpoint', review)
        self.assertIn('Version: Selected version', review)
        self.assertIn('Base: SD 1.5', review)
        self.assertIn('NSFW MODE', review)
        self.assertIn('Pruned Model', text)
        self.assertIn('fp16', text)
        self.assertIn('chosen.safetensors', text)
        self.assertIn('SHA256 verified', text)
        self.assertNotIn(TOKEN, text)
        self.assertNotIn('synthetic-secret', text)
        self.assertNotIn('https://', text)


if __name__ == '__main__':
    unittest.main()
