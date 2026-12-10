"""Offline tests for the private HOME fallback for local state."""

import contextlib
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli
import nsfw_preferences as prefs


TOKEN = 'fallback-private-token-2026'
OTHER_TOKEN = 'other-private-token-2026'
LEGACY_TOKEN = 'legacy-private-token-2026'


@contextlib.contextmanager
def umask(mask):
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


@contextlib.contextmanager
def foreign_owner_for(path):
    """Spoof just one real inode's owner without requiring root privileges."""
    target = os.stat(path, follow_symlinks=False)
    real_stat, real_fstat = os.stat, os.fstat

    def change_owner(info):
        if (info.st_dev, info.st_ino) != (target.st_dev, target.st_ino):
            return info
        fields = list(info)
        fields[stat.ST_UID] = os.geteuid() + 1
        return os.stat_result(fields)

    def checked_stat(*args, **kwargs):
        return change_owner(real_stat(*args, **kwargs))

    def checked_fstat(*args, **kwargs):
        return change_owner(real_fstat(*args, **kwargs))

    with mock.patch.object(os, 'stat', side_effect=checked_stat), \
            mock.patch.object(os, 'fstat', side_effect=checked_fstat):
        yield


@contextlib.contextmanager
def forbid_config_contents(config):
    """Fail if an operation attempts to access an entry inside unsafe .config.

    Inspecting/opening .config itself to validate its mode is allowed. The
    directory and its existing contents are real; calls are otherwise passed
    through to the OS. This also catches descriptor-relative operations.
    """
    identity = config.stat()
    config_name = os.path.abspath(config)
    real_fstat = os.fstat
    operations = ('open', 'stat', 'lstat', 'mkdir', 'listdir', 'scandir',
                  'readlink', 'unlink', 'rmdir')
    originals = {name: getattr(os, name) for name in operations}

    def guard(name):
        original = originals[name]

        def call(path, *args, **kwargs):
            dirfd = kwargs.get('dir_fd')
            if dirfd is not None:
                try:
                    parent = real_fstat(dirfd)
                except OSError:
                    pass
                else:
                    if (parent.st_dev, parent.st_ino) == (identity.st_dev, identity.st_ino):
                        raise AssertionError('Accessed an entry inside unsafe .config')
            if isinstance(path, int):
                if name in ('listdir', 'scandir'):
                    try:
                        parent = real_fstat(path)
                    except OSError:
                        pass
                    else:
                        if (parent.st_dev, parent.st_ino) == (identity.st_dev, identity.st_ino):
                            raise AssertionError('Listed unsafe .config')
            else:
                value = os.fsdecode(path)
                normalized = os.path.normpath(value)
                if os.path.isabs(normalized):
                    inside = normalized.startswith(config_name + os.sep)
                else:
                    parts = normalized.split(os.sep)
                    inside = '.config' in parts and parts.index('.config') < len(parts) - 1
                if inside:
                    raise AssertionError('Accessed a path inside unsafe .config')
            return original(path, *args, **kwargs)

        return call

    with contextlib.ExitStack() as stack:
        for name in operations:
            stack.enter_context(mock.patch.object(os, name, side_effect=guard(name)))
        yield


class ConfigFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='private-home-test-')
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.home.chmod(0o700)
        self.config = self.home / '.config'
        self.normal = self.config / 'civitai-safe'
        self.fallback = self.home / '.civitai-safe'
        home_patch = mock.patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def read_preference(self):
        return prefs.read_preference(cli.token_dir, cli.open_regular)

    def write_preference(self, value):
        return prefs.write_preference(value, cli.token_dir, cli.open_regular, cli.same_inode)

    def make_config(self, mode):
        self.config.mkdir(mode=0o700, exist_ok=True)
        self.config.chmod(mode)

    def make_normal_data(self, token=LEGACY_TOKEN, preference=b'{"nsfw":false}\n'):
        self.make_config(0o700)
        self.normal.mkdir(mode=0o700, exist_ok=True)
        self.normal.chmod(0o700)
        (self.normal / 'token').write_text(token + '\n')
        (self.normal / 'token').chmod(0o600)
        (self.normal / 'preferences.json').write_bytes(preference)
        (self.normal / 'preferences.json').chmod(0o600)

    def assert_private_files(self, directory):
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        for name in ('token', 'preferences.json', 'preferences.lock'):
            self.assertEqual(stat.S_IMODE((directory / name).stat().st_mode), 0o600, name)

    def test_safe_config_uses_existing_normal_location(self):
        self.make_normal_data()
        self.assertEqual(cli.read_saved_token(), LEGACY_TOKEN)
        self.assertIs(self.read_preference(), False)
        self.write_preference(True)
        self.assertIs(self.read_preference(), True)
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertFalse(self.fallback.exists())

    def test_new_safe_config_uses_normal_location(self):
        cli.save_token(TOKEN)
        self.write_preference(True)
        self.assertEqual(cli.read_saved_token(), TOKEN)
        self.assertIs(self.read_preference(), True)
        self.assert_private_files(self.normal)
        self.assertFalse(self.fallback.exists())

    def test_missing_state_reads_do_not_create_directories(self):
        self.assertIsNone(cli.token_dir(False))
        self.assertIsNone(cli.read_saved_token())
        self.assertIs(self.read_preference(), False)
        self.assertFalse(self.config.exists())
        self.assertFalse(self.fallback.exists())

    def test_unsafe_config_reads_do_not_create_or_access_contents(self):
        self.make_normal_data()
        for mode in (0o720, 0o702, 0o777):
            with self.subTest(mode=oct(mode)):
                self.config.chmod(mode)
                with forbid_config_contents(self.config):
                    self.assertIsNone(cli.token_dir(False))
                    self.assertIsNone(cli.read_saved_token())
                    self.assertIs(self.read_preference(), False)
                self.assertFalse(self.fallback.exists())
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_fallback_round_trip_under_group_and_world_writable_config(self):
        for mode in (0o720, 0o702, 0o777):
            with self.subTest(mode=oct(mode)), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                config = home / '.config'
                config.mkdir(mode=0o700)
                normal = config / 'civitai-safe'
                normal.mkdir(mode=0o700)
                (normal / 'token').write_text(LEGACY_TOKEN + '\n')
                (normal / 'token').chmod(0o600)
                (normal / 'preferences.json').write_bytes(b'{"nsfw":false}\n')
                (normal / 'preferences.json').chmod(0o600)
                config.chmod(mode)
                fallback = home / '.civitai-safe'
                with mock.patch.object(Path, 'home', return_value=home), \
                        forbid_config_contents(config), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    cli.save_token(TOKEN)
                    self.assertEqual(cli.read_saved_token(), TOKEN)
                    self.write_preference(True)
                    self.assertIs(self.read_preference(), True)
                    self.write_preference(False)
                    self.assertIs(self.read_preference(), False)
                    with self.assertRaises(FileExistsError):
                        cli.save_token(OTHER_TOKEN)
                self.assert_private_files(fallback)
                self.assertEqual((fallback / 'token').read_text(), TOKEN + '\n')
                self.assertEqual((normal / 'token').read_text(), LEGACY_TOKEN + '\n')
                self.assertEqual((normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')
                self.assertEqual(stat.S_IMODE(config.stat().st_mode), mode)

    def test_fallback_stays_preferred_after_config_becomes_safe(self):
        self.make_normal_data(preference=b'{"nsfw":false}\n')
        self.config.chmod(0o777)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.save_token(TOKEN)
            self.write_preference(True)
            self.config.chmod(0o700)
            self.assertEqual(cli.read_saved_token(), TOKEN)
            self.assertIs(self.read_preference(), True)
            self.write_preference(False)
            with self.assertRaises(FileExistsError):
                cli.save_token(OTHER_TOKEN)
        self.assertEqual((self.fallback / 'token').read_text(), TOKEN + '\n')
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')
        self.assertEqual((self.fallback / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_existing_fallback_is_preferred_even_with_safe_config(self):
        self.make_normal_data(preference=b'{"nsfw":true}\n')
        self.fallback.mkdir(mode=0o700)
        (self.fallback / 'token').write_text(TOKEN + '\n')
        (self.fallback / 'token').chmod(0o600)
        (self.fallback / 'preferences.json').write_bytes(b'{"nsfw":false}\n')
        (self.fallback / 'preferences.json').chmod(0o600)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.read_saved_token(), TOKEN)
            self.assertIs(self.read_preference(), False)
            self.write_preference(True)
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":true}\n')

    def test_existing_fallback_does_not_follow_config_symlink(self):
        self.fallback.mkdir(mode=0o700)
        (self.fallback / 'token').write_text(TOKEN + '\n')
        (self.fallback / 'token').chmod(0o600)
        target = self.home / 'other'
        target.mkdir(mode=0o700)
        self.config.symlink_to(target, target_is_directory=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.read_saved_token(), TOKEN)
            self.write_preference(True)
            self.assertIs(self.read_preference(), True)
        self.assertEqual(list(target.iterdir()), [])
        self.assertTrue(self.config.is_symlink())

    def test_umask_does_not_make_fallback_state_permissive(self):
        for mask in (0o002, 0o077):
            with self.subTest(mask=oct(mask)), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                config = home / '.config'
                config.mkdir(mode=0o700)
                config.chmod(0o777)
                with mock.patch.object(Path, 'home', return_value=home), umask(mask), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    cli.save_token(TOKEN)
                    self.write_preference(True)
                    self.assertEqual(cli.read_saved_token(), TOKEN)
                    self.assertIs(self.read_preference(), True)
                self.assert_private_files(home / '.civitai-safe')
                self.assertEqual(list(config.iterdir()), [])

    def test_opening_fallback_uses_no_follow(self):
        self.make_config(0o777)
        real_open = os.open
        seen = []

        def tracked_open(path, flags, *args, **kwargs):
            if os.path.basename(os.fsdecode(path)) == '.civitai-safe':
                seen.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(os, 'open', side_effect=tracked_open), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fd = cli.token_dir(True)
            self.assertIsNotNone(fd)
            os.close(fd)
        self.assertTrue(seen, 'Fallback directory was never opened')
        self.assertTrue(all(flags & os.O_NOFOLLOW for flags in seen))

    def assert_token_dir_refused(self):
        for create in (False, True):
            with self.subTest(create=create):
                with self.assertRaises((cli.SafeError, OSError)):
                    fd = cli.token_dir(create)
                    if fd is not None:
                        os.close(fd)

    def test_unsafe_fallback_symlinks_are_refused_even_if_config_is_safe(self):
        self.make_normal_data()
        target = self.home / 'target'
        target.mkdir(mode=0o700)
        marker = target / 'marker'
        marker.write_text('unchanged')
        for destination in (target, self.home / 'missing'):
            with self.subTest(destination=destination.name):
                self.fallback.symlink_to(destination, target_is_directory=True)
                self.assert_token_dir_refused()
                with self.assertRaises((cli.SafeError, OSError)):
                    cli.save_token(TOKEN)
                with self.assertRaises(prefs.PreferenceError):
                    self.write_preference(True)
                self.assertTrue(self.fallback.is_symlink())
                self.fallback.unlink()
        self.assertEqual(marker.read_text(), 'unchanged')
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_nonprivate_or_foreign_owned_fallback_is_refused(self):
        self.make_normal_data()
        self.fallback.mkdir(mode=0o700)
        marker = self.fallback / 'marker'
        marker.write_text('unchanged')
        for mode in (0o710, 0o750, 0o701, 0o702, 0o777):
            with self.subTest(mode=oct(mode)):
                self.fallback.chmod(mode)
                self.assert_token_dir_refused()
                with self.assertRaises((cli.SafeError, OSError)):
                    cli.read_saved_token()
                with self.assertRaises(prefs.PreferenceError):
                    self.write_preference(True)
        self.fallback.chmod(0o700)
        with foreign_owner_for(self.fallback):
            self.assert_token_dir_refused()
            with self.assertRaises((cli.SafeError, OSError)):
                cli.save_token(TOKEN)
            with self.assertRaises(prefs.PreferenceError):
                self.read_preference()
        self.assertEqual(marker.read_text(), 'unchanged')
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_foreign_owned_config_is_refused_not_used_as_fallback_trigger(self):
        self.make_config(0o777)
        with foreign_owner_for(self.config):
            self.assert_token_dir_refused()
            with self.assertRaises((cli.SafeError, OSError)):
                cli.read_saved_token()
            with self.assertRaises(prefs.PreferenceError):
                self.write_preference(True)
        self.assertFalse(self.fallback.exists())
        self.assertEqual(list(self.config.iterdir()), [])

    def test_unsafe_home_is_refused_even_with_existing_fallback(self):
        self.fallback.mkdir(mode=0o700)
        for mode in (0o720, 0o702, 0o777):
            with self.subTest(mode=oct(mode)):
                self.home.chmod(mode)
                self.assert_token_dir_refused()
                with self.assertRaises((cli.SafeError, OSError)):
                    cli.save_token(TOKEN)
                with self.assertRaises(prefs.PreferenceError):
                    self.write_preference(True)
        self.home.chmod(0o700)
        with foreign_owner_for(self.home):
            self.assert_token_dir_refused()
            with self.assertRaises((cli.SafeError, OSError)):
                cli.read_saved_token()
        self.assertEqual(list(self.fallback.iterdir()), [])
        self.assertFalse(self.config.exists())

    def test_symlink_home_is_refused(self):
        actual = self.home / 'actual'
        actual.mkdir(mode=0o700)
        link = self.home / 'home-link'
        link.symlink_to(actual, target_is_directory=True)
        with mock.patch.object(Path, 'home', return_value=link):
            self.assert_token_dir_refused()
        self.assertEqual(list(actual.iterdir()), [])

    def test_config_symlink_without_fallback_is_refused(self):
        target = self.home / 'elsewhere'
        target.mkdir(mode=0o700)
        self.config.symlink_to(target, target_is_directory=True)
        self.assert_token_dir_refused()
        with self.assertRaises((cli.SafeError, OSError)):
            cli.save_token(TOKEN)
        with self.assertRaises(prefs.PreferenceError):
            self.write_preference(True)
        self.assertTrue(self.config.is_symlink())
        self.assertFalse(self.fallback.exists())
        self.assertEqual(list(target.iterdir()), [])

    def test_cli_pins_fallback_if_config_becomes_safe_after_token_read(self):
        self.make_normal_data(preference=b'{"nsfw":false}\n')
        self.config.chmod(0o770)

        def provide_token(*_args):
            # The first token read selected the fallback but did not create it.
            self.assertFalse(self.fallback.exists())
            self.config.chmod(0o700)
            return TOKEN

        output = io.StringIO()
        with mock.patch.object(cli.getpass, 'getpass', side_effect=provide_token) as secret, \
                mock.patch.object(cli, 'tqdm', object()), \
                mock.patch.object(cli.comfy_extra_paths, 'yaml', object()), \
                mock.patch('builtins.input', side_effect=['no', 'yes', EOFError]) as prompt, \
                mock.patch.object(cli, 'SecureClient', side_effect=AssertionError('network forbidden')), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main([]), 1)  # Stop at the model prompt, before any network.
        secret.assert_called_once()
        self.assertEqual(prompt.call_count, 3)
        self.assertEqual((self.fallback / 'preferences.json').read_bytes(), b'{"nsfw":true}\n')
        self.assertFalse((self.fallback / 'token').exists())  # Memory-only token.
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_cli_refuses_to_switch_if_normal_config_becomes_unsafe_before_write(self):
        self.make_normal_data(preference=b'{"nsfw":false}\n')
        prompts = []

        def answer(prompt):
            prompts.append(prompt)
            if prompt.startswith('Use the existing'):
                return 'yes'
            if prompt.startswith('Enable NSFW mode?'):
                # Token and preference reads have already selected normal state.
                self.config.chmod(0o770)
                return 'yes'
            raise EOFError

        output = io.StringIO()
        real_write = prefs.write_preference
        failed_writes = []

        def track_write(*args, **kwargs):
            try:
                return real_write(*args, **kwargs)
            except prefs.PreferenceError:
                failed_writes.append(True)
                raise

        with mock.patch('builtins.input', side_effect=answer), \
                mock.patch.object(cli, 'tqdm', object()), \
                mock.patch.object(cli.comfy_extra_paths, 'yaml', object()), \
                mock.patch.object(prefs, 'write_preference', side_effect=track_write) as write, \
                mock.patch.object(cli, 'SecureClient', side_effect=AssertionError('network forbidden')), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main([]), 1)
        self.assertEqual(len(prompts), 3)
        write.assert_called_once()
        self.assertEqual(failed_writes, [True])
        self.assertRegex(output.getvalue().lower(), r'(could not|unable|unsafe|error|fail)')
        self.assertFalse(self.fallback.exists())
        self.assertEqual((self.normal / 'token').read_text(), LEGACY_TOKEN + '\n')
        self.assertEqual((self.normal / 'preferences.json').read_bytes(), b'{"nsfw":false}\n')

    def test_fallback_notice_is_fixed_and_excludes_secrets_and_paths(self):
        notices = []
        for index, token in enumerate((TOKEN, OTHER_TOKEN)):
            # Distinct private-looking HOME names reveal accidental path reporting.
            home = self.home / ('secret-home-%d' % index)
            home.mkdir(mode=0o700)
            config = home / '.config'
            config.mkdir(mode=0o700)
            config.chmod(0o777)
            # A notice may legitimately be emitted only once per process.
            script = ('import sys\nfrom pathlib import Path\nfrom unittest import mock\n'
                      'import civitai_download as cli\n'
                      'with mock.patch.object(Path, "home", return_value=Path(sys.argv[1])):\n'
                      '    cli.save_token(sys.argv[2])\n')
            result = subprocess.run([sys.executable, '-B', '-c', script, str(home), token],
                                    cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            notice = result.stdout + result.stderr
            self.assertTrue(notice.strip(), 'Fallback use must be reported')
            for sensitive in (TOKEN, OTHER_TOKEN, str(self.home), str(home), home.name):
                self.assertNotIn(sensitive, notice)
            notices.append(notice)
        self.assertEqual(notices[0], notices[1])


if __name__ == '__main__':
    unittest.main()
