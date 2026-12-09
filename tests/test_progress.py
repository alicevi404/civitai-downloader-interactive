"""Offline checks for progress reporting and transfer safety."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import test_cli as fixtures

cli = fixtures.cli


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.dfd = cli.safe_dir(self.path)

    def tearDown(self):
        os.close(self.dfd)
        self.tmp.cleanup()

    def download(self, client, file=None):
        with contextlib.redirect_stdout(io.StringIO()):
            cli.download(client, self.dfd, 9, file or fixtures.model_file())

    def test_fresh_transfer_reports_file_size_and_bytes(self):
        with mock.patch.object(cli, 'tqdm') as factory:
            bar = factory.return_value.__enter__.return_value
            self.download(fixtures.FakeClient(fixtures.initial_response()))
        options = factory.call_args.kwargs
        self.assertEqual((options['total'], options['initial']), (8, 0))
        self.assertEqual(options['desc'], 'test.safetensors')
        self.assertEqual(options['unit'], 'B')
        self.assertTrue(options['unit_scale'])
        bar.update.assert_called_once_with(8)
        factory.return_value.__exit__.assert_called_once()
        self.assertEqual((self.path / 'test.safetensors').read_bytes(), fixtures.BODY)

    def test_resume_starts_from_validated_offset(self):
        with self.assertRaises(cli.SafeError):
            self.download(fixtures.FakeClient(fixtures.initial_response(fixtures.BODY[:4], declared=8)))
        response = fixtures.Response(206, fixtures.BODY[4:], {
            'Content-Length': '4', 'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'})
        client = fixtures.FakeClient(response)
        with mock.patch.object(cli, 'tqdm') as factory:
            bar = factory.return_value.__enter__.return_value
            self.download(client)
        self.assertEqual((factory.call_args.kwargs['initial'], factory.call_args.kwargs['total']), (4, 8))
        bar.update.assert_called_once_with(4)
        self.assertEqual(client.requests[0][1], {'Range': 'bytes=4-', 'If-Range': '"v1"'})
        self.assertEqual((self.path / 'test.safetensors').read_bytes(), fixtures.BODY)

    def test_unknown_total_stays_unknown(self):
        response = fixtures.Response(200, fixtures.BODY, {'ETag': '"v1"'})
        with mock.patch.object(cli, 'tqdm') as factory:
            self.download(fixtures.FakeClient(response))
        self.assertIsNone(factory.call_args.kwargs['total'])
        self.assertEqual((self.path / 'test.safetensors').read_bytes(), fixtures.BODY)

    def test_incomplete_transfer_closes_bar_and_keeps_partial(self):
        with mock.patch.object(cli, 'tqdm') as factory:
            with self.assertRaisesRegex(cli.SafeError, 'shorter'):
                self.download(fixtures.FakeClient(fixtures.initial_response(fixtures.BODY[:4], declared=8)))
        factory.return_value.__exit__.assert_called_once()
        self.assertFalse((self.path / 'test.safetensors').exists())
        self.assertEqual((self.path / 'test.safetensors.part').read_bytes(), fixtures.BODY[:4])
        self.assertTrue((self.path / 'test.safetensors.part.meta').exists())

    def test_interrupt_closes_bar_and_keeps_checkpoint(self):
        class InterruptedResponse(fixtures.Response):
            def read(self, size=-1):
                block = super().read(size)
                if not block:
                    raise KeyboardInterrupt
                return block

        response = InterruptedResponse(200, fixtures.BODY[:4],
                                       {'Content-Length': '8', 'ETag': '"v1"'})
        with mock.patch.object(cli, 'tqdm') as factory:
            with self.assertRaises(KeyboardInterrupt):
                self.download(fixtures.FakeClient(response))
        factory.return_value.__exit__.assert_called_once()
        self.assertTrue(response.closed)
        self.assertEqual((self.path / 'test.safetensors.part').read_bytes(), fixtures.BODY[:4])
        self.assertTrue((self.path / 'test.safetensors.part.meta').exists())
        self.assertFalse((self.path / 'test.safetensors').exists())

    def test_non_terminal_uses_plain_progress(self):
        output, error = io.StringIO(), io.StringIO()
        with mock.patch.object(cli.time, 'monotonic', side_effect=[0, 6]), \
                mock.patch.object(cli, 'tqdm') as factory, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            cli.download(fixtures.FakeClient(fixtures.initial_response()), self.dfd, 9, fixtures.model_file())
        self.assertTrue(factory.call_args.kwargs['disable'])
        self.assertIn('Downloaded ', output.getvalue())
        self.assertEqual(error.getvalue(), '')

    def test_terminal_bar_displays_filename_without_credentials(self):
        output = io.StringIO()
        terminal = Terminal()
        client = fixtures.FakeClient(fixtures.initial_response())
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(terminal):
            cli.download(client, self.dfd, 9, fixtures.model_file())
        rendered = terminal.getvalue()
        self.assertIn('test.safetensors', rendered)
        self.assertIn('100%', rendered)
        self.assertNotIn(fixtures.TOKEN, rendered + output.getvalue())
        self.assertNotIn('https://', rendered + output.getvalue())
        self.assertIn('Verifying downloaded file...', output.getvalue())
        self.assertIn('SHA256 verified', output.getvalue())

    def test_missing_dependency_is_reported_before_token_or_files(self):
        output = io.StringIO()
        with mock.patch.object(cli, 'tqdm', None), \
                mock.patch.object(cli, 'obtain_token') as token, \
                contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(['--models-dir', str(self.path)]), 1)
            with self.assertRaisesRegex(cli.SafeError, 'tqdm is not installed'):
                cli.download(fixtures.FakeClient(), self.dfd, 9, fixtures.model_file())
        token.assert_not_called()
        self.assertIn('tqdm is not installed', output.getvalue())
        self.assertEqual(list(self.path.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
