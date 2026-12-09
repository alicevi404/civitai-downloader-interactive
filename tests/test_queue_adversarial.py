"""Additional offline edge cases for queue parsing and safety boundaries."""
import contextlib
import hashlib
import inspect
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import civitai_download as cli
import test_cli as transfer_fixtures
import test_queue as fixtures


class QueueParsingTests(unittest.TestCase):
    def test_ambiguous_urls_are_rejected_in_any_position(self):
        for text in (
            'https://civitai.com/models/12/name,103',
            '101,https://civitai.com/models/12/name,103',
            '101,https://civitai.com/models/12?utm_source=a,b',
            'https://civitai.com/models/12?utm_source=a,103',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(cli.SafeError, 'Ambiguous'):
                cli.parse_queue_input(text)

    def test_quoted_urls_with_or_without_commas_are_preserved(self):
        self.assertEqual(cli.parse_queue_input(
            '101,"https://civitai.com/models/12/name,extra?test=a,b",103'),
            ['101', 'https://civitai.com/models/12/name,extra?test=a,b', '103'])
        self.assertEqual(cli.parse_queue_input(
            '"https://civitai.com/models/12/name",103'),
            ['https://civitai.com/models/12/name', '103'])
        self.assertEqual(cli.parse_queue_input(
            'https://civitai.com/models/12,https://civitai.com/models/13'),
            ['https://civitai.com/models/12', 'https://civitai.com/models/13'])

    def test_malformed_quotes_and_oversized_input_are_rejected(self):
        for text in ('"https://civitai.com/models/1', '"101"oops,102', '101,"",102',
                     '10"1,102', 'x' * (cli.MAX_QUEUE_TEXT + 1)):
            with self.subTest(length=len(text)), self.assertRaises(cli.SafeError):
                cli.parse_queue_input(text)

    def test_encoded_url_and_token_do_not_appear_in_general_display(self):
        for value in (fixtures.ENCODED_TOKEN, fixtures.NESTED_TOKEN,
                      'https%3A%2F%2Fexample.invalid%2Fprivate',
                      'ftp://example.invalid/private'):
            shown = cli.clean_text('metadata ' + value, fixtures.TOKEN)
            self.assertNotIn(value, shown)
            self.assertIn('redacted', shown)


class QueueFailureTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.QueueCLITests(methodName='runTest')
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_partial_state_names_cannot_be_used_as_other_queue_targets(self):
        def select(_client, _model_id, version_id, _token):
            model, version, file = fixtures.selection(version_id)
            file['name'] = 'shared.safetensors' if version_id == 101 else 'shared.safetensors.part'
            return model, version, file
        self.case.resolve_override = select
        result, output = self.case.run_cli(['101,102', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual([x[0] for x in self.case.transfers], [101])
        self.assertIn('conflict', output.lower())

    def test_same_name_failure_does_not_mark_later_entry_skipped(self):
        def select(_client, _model_id, version_id, _token):
            model, version, file = fixtures.selection(version_id)
            file['name'] = 'same.safetensors'
            return model, version, file
        def transfer(_client, dirfd, version_id, file):
            if version_id == 101:
                raise cli.SafeError('Test failure before partial state is created.')
            fd = os.open(file['name'], os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=dirfd)
            os.close(fd)
        self.case.resolve_override = select
        self.case.download_override = transfer
        result, output = self.case.run_cli(['101,102', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual([x[0] for x in self.case.transfers], [101, 102])
        self.assertTrue((self.case.root / 'loras/same.safetensors').exists())

    def test_symlink_created_after_review_is_skipped_not_followed(self):
        victim = self.case.home / 'victim'
        victim.write_bytes(b'unchanged')
        self.case.on_confirmation = lambda: (self.case.root / 'loras/file-101.safetensors').symlink_to(victim)
        result, output = self.case.run_cli(['101,102', '', '', 'yes'])
        self.assertEqual(result, 0, output)
        self.assertEqual([x[0] for x in self.case.transfers], [102])
        self.assertEqual(victim.read_bytes(), b'unchanged')
        self.assertIn('skip', output.lower())

    def test_partial_state_is_disclosed_before_confirmation(self):
        dest = self.case.root / 'loras'
        dest.mkdir(mode=0o700)
        (dest / 'file-101.safetensors.part').write_bytes(b'partial')
        result, output = self.case.run_cli(['101', '', 'no'])
        self.assertNotEqual(result, 0, output)
        prompt = self.case.confirmations()[0][1]
        self.assertIn('Partial state exists', output[:prompt])
        self.assertEqual(self.case.transfers, [])

    def test_cancellation_reports_later_items_as_unattempted(self):
        result, output = self.case.run_cli(['101,102', EOFError()])
        self.assertNotEqual(result, 0, output)
        self.assertRegex(output.lower(), r'item 2: not attempted')

    def test_cleanup_error_stops_queue(self):
        self.case.download_override = lambda *_args: (_ for _ in ()).throw(cli.CleanupError('cleanup failed'))
        result, output = self.case.run_cli(['101,102', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual([x[0] for x in self.case.transfers], [101])
        self.assertIn('not attempted', output.lower())

    def test_ignore_extra_paths_still_validates_explicit_installation(self):
        install = self.case.home / 'not-comfy'
        (install / 'models').mkdir(mode=0o700, parents=True)
        result, output = self.case.run_cli(['101', ''],
                                           args=['--comfy-dir', str(install), '--ignore-extra-paths'])
        self.assertNotEqual(result, 0, output)
        self.assertIn('expected installation files', output)
        self.assertEqual(self.case.transfers, [])

    def test_explicit_installation_is_revalidated_before_transfer(self):
        install = self.case.home / 'comfy'
        (install / 'models').mkdir(mode=0o700, parents=True)
        (install / 'main.py').touch()
        (install / 'folder_paths.py').touch()
        self.case.on_confirmation = lambda: (install / 'main.py').unlink()
        result, output = self.case.run_cli(['101', '', 'yes'],
                                           args=['--comfy-dir', str(install), '--ignore-extra-paths'])
        self.assertNotEqual(result, 0, output)
        self.assertIn('expected installation files', output)
        self.assertEqual(self.case.transfers, [])

    def test_interrupt_during_fd_handoff_keeps_ownership_unambiguous(self):
        lines, first = inspect.getsourcelines(cli.prepare_queue)
        ready_line = first + next(i for i, line in enumerate(lines)
                                  if "item['status'] = 'ready'" in line)
        def trace(frame, event, _arg):
            if frame.f_code is cli.prepare_queue.__code__ and event == 'line' and frame.f_lineno == ready_line:
                raise KeyboardInterrupt()
            return trace
        sys.settrace(trace)
        try:
            result, output = self.case.run_cli(['101', ''])
        finally:
            sys.settrace(None)
        self.assertEqual(result, 130, output)
        self.assertIn('not attempted', output.lower())


class DescriptorTests(unittest.TestCase):
    def test_response_failure_still_closes_connection(self):
        response = mock.Mock()
        response.close.side_effect = OSError('sensitive detail')
        connection = mock.Mock()
        wrapper = cli.ConnectionResponse(response, connection, 'a' * 64)
        with self.assertRaises(cli.CleanupError):
            wrapper.close()
        connection.close.assert_called_once()

    def test_transfer_cleanup_error_closes_local_descriptors(self):
        with tempfile.TemporaryDirectory() as directory:
            dirfd = cli.safe_dir(directory)
            self.addCleanup(os.close, dirfd)
            before = fixtures.directory_fds(Path(directory))
            response = transfer_fixtures.initial_response()
            response.close = mock.Mock(side_effect=OSError('sensitive detail'))
            client = transfer_fixtures.FakeClient(response)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(cli.CleanupError):
                    cli.download(client, dirfd, 9, transfer_fixtures.model_file())
            self.assertEqual(fixtures.directory_fds(Path(directory)), before)

    def test_safe_dir_closes_open_fd_on_keyboard_interrupt(self):
        real_open, real_fstat = os.open, os.fstat
        opened = []
        def opening(*args, **kwargs):
            if opened:
                raise KeyboardInterrupt()
            fd = real_open(*args, **kwargs)
            opened.append(fd)
            return fd
        with mock.patch.object(cli.os, 'open', side_effect=opening):
            with self.assertRaises(KeyboardInterrupt):
                cli.safe_dir('/some-component')
        with self.assertRaises(OSError):
            real_fstat(opened[0])

    def test_open_regular_closes_open_fd_when_fstat_raises(self):
        real_open, real_fstat = os.open, os.fstat
        with tempfile.TemporaryDirectory() as directory:
            dirfd = real_open(directory, os.O_RDONLY | os.O_DIRECTORY)
            self.addCleanup(os.close, dirfd)
            (Path(directory) / 'x').touch(mode=0o600)
            opened = []
            def opening(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                opened.append(fd)
                return fd
            with mock.patch.object(cli.os, 'open', side_effect=opening), \
                    mock.patch.object(cli.os, 'fstat', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    cli.open_regular(dirfd, 'x', os.O_RDONLY)
            with self.assertRaises(OSError):
                real_fstat(opened[0])


class RealTransferQueueTests(unittest.TestCase):
    def run_queue(self, versions, responses):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models'
            root.mkdir(mode=0o700)
            metadata = {}
            for version_id, filename in versions:
                model, version, file = fixtures.selection(version_id)
                file['name'] = filename
                file['hashes'] = {'SHA256': hashlib.sha256(transfer_fixtures.BODY).hexdigest()}
                metadata['models/%d' % model['id']] = model
                metadata['model-versions/%d' % version_id] = version
            if callable(responses):
                responses = responses(root)
            client = transfer_fixtures.FakeClient(*responses)
            text = io.StringIO()
            answers = [','.join(str(version_id) for version_id, _ in versions)]
            answers += ['1', ''] * len(versions) + ['yes']
            with mock.patch.object(cli, 'obtain_token', return_value=transfer_fixtures.TOKEN), \
                    mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                    mock.patch.object(cli, 'SecureClient', return_value=client), \
                    mock.patch.object(cli, 'api_json', side_effect=lambda _client, path: metadata[path]), \
                    mock.patch('builtins.input', side_effect=answers), \
                    contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
                result = cli.main(['--models-dir', str(root), '--ignore-extra-paths'])
            contents = {path.name: path.read_bytes() for path in (root / 'loras').iterdir()}
            return result, text.getvalue(), contents, client.requests

    def test_short_first_transfer_leaves_partial_and_second_verifies(self):
        responses = [transfer_fixtures.initial_response(b'abcd', declared=8),
                     transfer_fixtures.initial_response()]
        result, output, contents, requests = self.run_queue(
            [(101, 'first.safetensors'), (102, 'second.safetensors')], responses)
        self.assertNotEqual(result, 0, output)
        self.assertEqual(len(requests), 2)
        self.assertEqual(contents['first.safetensors.part'], b'abcd')
        self.assertNotIn('first.safetensors', contents)
        self.assertEqual(contents['second.safetensors'], transfer_fixtures.BODY)
        self.assertIn('SHA256 verified', output)

    def test_different_file_identity_cannot_resume_same_name_partial(self):
        response = transfer_fixtures.initial_response(b'abcd', declared=8)
        result, output, contents, requests = self.run_queue(
            [(101, 'same.safetensors'), (102, 'same.safetensors')], [response])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(len(requests), 1)
        self.assertEqual(contents['same.safetensors.part'], b'abcd')
        self.assertNotIn('same.safetensors', contents)
        self.assertIn('identity differs', output)

    def test_repeated_selection_can_safely_resume_failed_first_transfer(self):
        responses = [transfer_fixtures.initial_response(b'abcd', declared=8),
                     transfer_fixtures.Response(206, b'efgh', {
                         'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'})]
        result, output, contents, requests = self.run_queue(
            [(101, 'same.safetensors'), (101, 'same.safetensors')], responses)
        self.assertNotEqual(result, 0, output)  # The first attempt still failed.
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1][1]['Range'], 'bytes=4-')
        self.assertEqual(contents['same.safetensors'], transfer_fixtures.BODY)
        self.assertNotIn('same.safetensors.part', contents)

    def test_file_appearing_during_transfer_is_failure_not_existing_skip(self):
        def responses(root):
            class RaceResponse(transfer_fixtures.Response):
                def read(self, size=-1):
                    result = super().read(size)
                    if not result:
                        (root / 'loras/first.safetensors').write_bytes(b'other process')
                    return result
            return [RaceResponse(200, transfer_fixtures.BODY,
                                 {'Content-Length': '8', 'ETag': '"v1"'}),
                    transfer_fixtures.initial_response()]
        result, output, contents, requests = self.run_queue(
            [(101, 'first.safetensors'), (102, 'second.safetensors')], responses)
        self.assertEqual(result, 1, output)
        self.assertEqual(len(requests), 2)
        self.assertEqual(contents['first.safetensors'], b'other process')
        self.assertEqual(contents['first.safetensors.part'], transfer_fixtures.BODY)
        self.assertEqual(contents['second.safetensors'], transfer_fixtures.BODY)
        self.assertRegex(output.lower(), r'item 1.*failed.*appeared')


if __name__ == '__main__':
    unittest.main()
