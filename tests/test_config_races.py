"""Offline checks for settings-directory replacement and mode changes."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import civitai_download as cli


class ConfigurationRaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.config = self.home / '.config'
        self.config.mkdir(mode=0o700)
        self.state = self.config / 'civitai-safe'
        self.state.mkdir(mode=0o700)
        self.token = self.state / 'token'
        self.token.write_text('synthetic-token-value\n')
        self.token.chmod(0o600)
        self.home_mock = mock.patch.object(cli.Path, 'home', return_value=self.home)
        self.home_mock.start()
        self.addCleanup(self.home_mock.stop)

    def test_swapped_config_is_rejected_before_token_read(self):
        original = cli.open_private_state_dir
        state_fds = []
        def swap(parentfd, name, create):
            fd = original(parentfd, name, create)
            state_fds.append(fd)
            self.config.rename(self.home / 'renamed-config')
            self.config.mkdir(mode=0o700)
            return fd
        with mock.patch.object(cli, 'open_private_state_dir', side_effect=swap):
            with self.assertRaises(cli.SafeError):
                cli.read_saved_token()
        with self.assertRaises(OSError):
            os.fstat(state_fds[0])
        self.assertEqual((self.home / 'renamed-config/civitai-safe/token').read_text(),
                         'synthetic-token-value\n')
        self.assertEqual(list(self.config.iterdir()), [])

    def test_config_made_writable_during_open_is_rejected(self):
        original = cli.open_private_state_dir
        state_fds = []
        def chmod(parentfd, name, create):
            fd = original(parentfd, name, create)
            state_fds.append(fd)
            self.config.chmod(0o775)
            return fd
        with mock.patch.object(cli, 'open_private_state_dir', side_effect=chmod):
            with self.assertRaises(cli.SafeError):
                cli.read_saved_token()
        with self.assertRaises(OSError):
            os.fstat(state_fds[0])
        self.assertEqual(self.token.read_text(), 'synthetic-token-value\n')
        self.assertFalse((self.home / '.civitai-safe').exists())

    def test_home_made_writable_during_open_is_rejected(self):
        original = cli.open_private_state_dir
        state_fds = []
        def chmod(parentfd, name, create):
            fd = original(parentfd, name, create)
            state_fds.append(fd)
            self.home.chmod(0o775)
            return fd
        try:
            with mock.patch.object(cli, 'open_private_state_dir', side_effect=chmod):
                with self.assertRaises(cli.SafeError):
                    cli.read_saved_token()
        finally:
            self.home.chmod(0o700)
        with self.assertRaises(OSError):
            os.fstat(state_fds[0])
        self.assertEqual(self.token.read_text(), 'synthetic-token-value\n')

    def test_settings_directory_swap_is_rejected_and_open_fd_is_closed(self):
        original = cli.open_private_state_dir
        state_fds = []
        def swap(parentfd, name, create):
            fd = original(parentfd, name, create)
            state_fds.append(fd)
            self.state.rename(self.config / 'renamed-state')
            self.state.mkdir(mode=0o700)
            return fd
        with mock.patch.object(cli, 'open_private_state_dir', side_effect=swap):
            with self.assertRaises(cli.SafeError):
                cli.read_saved_token()
        with self.assertRaises(OSError):
            os.fstat(state_fds[0])
        self.assertEqual((self.config / 'renamed-state/token').read_text(), 'synthetic-token-value\n')
        self.assertEqual(list(self.state.iterdir()), [])

    def test_fallback_directory_swap_is_rejected_and_open_fd_is_closed(self):
        fallback = self.home / '.civitai-safe'
        fallback.mkdir(mode=0o700)
        original = cli.open_private_state_dir
        state_fds = []
        def swap(parentfd, name, create):
            fd = original(parentfd, name, create)
            state_fds.append(fd)
            fallback.rename(self.home / 'renamed-fallback')
            fallback.mkdir(mode=0o700)
            return fd
        with mock.patch.object(cli, 'open_private_state_dir', side_effect=swap), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(cli.SafeError):
                cli.save_token('synthetic-token-value')
        with self.assertRaises(OSError):
            os.fstat(state_fds[0])
        self.assertEqual(list((self.home / 'renamed-fallback').iterdir()), [])
        self.assertEqual(list(fallback.iterdir()), [])

    def test_fallback_created_by_another_run_prevents_writing_old_backend(self):
        self.token.unlink()
        cookie = cli._storage_session.set({})
        try:
            self.assertIsNone(cli.read_saved_token())  # Pins the safe .config backend.
            (self.home / '.civitai-safe').mkdir(mode=0o700)  # Another run selected fallback.
            with self.assertRaisesRegex(cli.SafeError, 'appeared.*restart'):
                cli.save_token('synthetic-token-value')
        finally:
            cli._storage_session.reset(cookie)
        self.assertFalse(self.token.exists())
        self.assertFalse((self.home / '.civitai-safe/token').exists())

    def test_storage_session_is_reset_after_main_returns(self):
        with mock.patch.object(cli, 'obtain_token', side_effect=cli.InputCancelled('cancelled')), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['--nsfw']), 1)
        self.assertIsNone(cli._storage_session.get())


if __name__ == '__main__':
    unittest.main()
