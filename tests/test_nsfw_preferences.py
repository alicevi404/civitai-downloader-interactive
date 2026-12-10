"""Offline tests for the private NSFW preference store."""
import concurrent.futures
import fcntl
import io
import json
import multiprocessing
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli
import nsfw_preferences as prefs


def _process_writer(home, start, results, index):
    try:
        with mock.patch.object(Path, 'home', return_value=Path(home)):
            start.wait(10)
            for n in range(30):
                prefs.write_preference(bool((index + n) % 2), cli.token_dir,
                                       cli.open_regular, cli.same_inode)
                if type(prefs.read_preference(cli.token_dir, cli.open_regular)) is not bool:
                    raise AssertionError('Invalid read type')
        results.put(None)
    except Exception as exc:
        results.put(type(exc).__name__)


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.state = self.home / '.config' / 'civitai-safe'
        self.pref = self.state / 'preferences.json'
        self.lock = self.state / 'preferences.lock'
        self.home_patch = mock.patch.object(Path, 'home', return_value=self.home)
        self.home_patch.start()
        self.env_patch = mock.patch.dict(os.environ, {'HOME': str(self.home)})
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.home_patch.stop()
        self.tmp.cleanup()

    def read(self):
        return prefs.read_preference(cli.token_dir, cli.open_regular)

    def write(self, value):
        return prefs.write_preference(value, cli.token_dir, cli.open_regular, cli.same_inode)

    def make_state(self):
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.state.parent, 0o700)
        os.chmod(self.state, 0o700)

    def put(self, data, mode=0o600):
        self.make_state()
        self.pref.write_bytes(data)
        self.pref.chmod(mode)

    def no_temps(self):
        self.assertEqual(list(self.state.glob('.preferences-*.tmp')), [])

    def test_missing_is_false_without_creating_directories_or_files(self):
        self.assertIs(self.read(), False)
        self.assertFalse((self.home / '.config').exists())
        self.make_state()
        self.assertIs(self.read(), False)
        self.assertEqual(list(self.state.iterdir()), [])

    def test_round_trip_and_separate_private_lock(self):
        for value in (True, False, True):
            self.write(value)
            self.assertIs(self.read(), value)
            self.assertEqual(json.loads(self.pref.read_text()), {'nsfw': value})
            self.assertEqual(stat.S_IMODE(self.pref.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(self.lock.stat().st_mode), 0o600)
            self.assertNotEqual(self.pref.stat().st_ino, self.lock.stat().st_ino)
            self.no_temps()
        self.assertEqual({p.name for p in self.state.iterdir()}, {'preferences.json', 'preferences.lock'})

    def test_bad_values_are_rejected_before_any_filesystem_access(self):
        values = (None, 0, 1, 'true', [], {}, object())
        for value in values:
            with self.subTest(kind=type(value).__name__):
                with self.assertRaises(prefs.PreferenceError):
                    self.write(value)
        self.assertFalse((self.home / '.config').exists())

    def test_valid_json_whitespace_and_bool_variants(self):
        for payload, expected in ((b' { "nsfw" : true }\n', True),
                                  (b'{"nsfw": false}', False)):
            with self.subTest(payload=payload):
                self.put(payload)
                self.assertIs(self.read(), expected)
                self.write(not expected)
                self.assertIs(self.read(), not expected)

    def test_invalid_json_and_schema_are_not_read_or_overwritten(self):
        bad = (b'', b'null', b'[]', b'{}', b'{"nsfw": 1}',
               b'{"nsfw": 0}', b'{"nsfw": "true"}', b'{"nsfw": null}',
               b'{"NSFW": true}', b'{"nsfw": true, "other": false}',
               b'{"nsfw": true, "nsfw": false}', b'{"nsfw": NaN}',
               b'{"nsfw": Infinity}', b'{"nsfw": true} trailing',
               b'\xef\xbb\xbf{"nsfw":true}', b'\xff', b'{"nsfw":true}' + b' ' * 4096,
               b'[' * 2000 + b']' * 2000)
        for payload in bad:
            with self.subTest(payload=payload[:50]):
                self.put(payload)
                with self.assertRaises(prefs.PreferenceError):
                    self.read()
                with self.assertRaises(prefs.PreferenceError):
                    self.write(True)
                self.assertEqual(self.pref.read_bytes(), payload)
                self.no_temps()

    def test_size_limit_boundary_and_short_reads(self):
        payload = b'{"nsfw":true}'
        self.put(payload + b' ' * (prefs._MAX_BYTES - len(payload)))
        real_read = os.read
        with mock.patch.object(prefs.os, 'read', side_effect=lambda fd, count: real_read(fd, min(count, 7))):
            self.assertIs(self.read(), True)
        self.put(payload + b' ' * (prefs._MAX_BYTES + 1 - len(payload)))
        with self.assertRaises(prefs.PreferenceError):
            self.read()

    def test_unsafe_preference_modes_rejected_for_read_and_write(self):
        for mode in (0o604, 0o620, 0o660, 0o644, 0o666):
            with self.subTest(mode=oct(mode)):
                self.put(b'{"nsfw":false}', mode)
                for operation in (self.read, lambda: self.write(True)):
                    with self.assertRaises(prefs.PreferenceError):
                        operation()
                self.assertEqual(self.pref.read_bytes(), b'{"nsfw":false}')
                self.no_temps()

    def test_symlink_and_hardlink_preference_refused(self):
        for kind in ('symlink', 'hardlink', 'dangling'):
            with self.subTest(kind=kind):
                self.make_state()
                self.pref.unlink(missing_ok=True)
                target = self.home / 'other'
                target.write_bytes(b'{"nsfw":false}')
                target.chmod(0o600)
                if kind == 'symlink':
                    self.pref.symlink_to(target)
                elif kind == 'hardlink':
                    os.link(target, self.pref)
                else:
                    self.pref.symlink_to(self.home / 'missing')
                for operation in (self.read, lambda: self.write(True)):
                    with self.assertRaises(prefs.PreferenceError):
                        operation()
                self.assertEqual(target.read_bytes(), b'{"nsfw":false}')
                self.no_temps()
                self.pref.unlink()

    def test_fifo_is_rejected_without_blocking(self):
        self.make_state()
        os.mkfifo(self.pref, 0o600)
        with self.assertRaises(prefs.PreferenceError):
            self.read()
        with self.assertRaises(prefs.PreferenceError):
            self.write(True)
        self.assertTrue(stat.S_ISFIFO(self.pref.lstat().st_mode))

    def test_unsafe_lock_rejected_and_preference_preserved(self):
        for kind in ('mode', 'symlink', 'hardlink', 'directory'):
            with self.subTest(kind=kind):
                self.put(b'{"nsfw":false}')
                if self.lock.is_dir():
                    self.lock.rmdir()
                else:
                    self.lock.unlink(missing_ok=True)
                target = self.home / 'lock-target'
                target.unlink(missing_ok=True)
                target.write_bytes(b'untouched')
                target.chmod(0o600)
                if kind == 'mode':
                    self.lock.write_bytes(b'')
                    self.lock.chmod(0o660)
                elif kind == 'symlink':
                    self.lock.symlink_to(target)
                elif kind == 'hardlink':
                    os.link(target, self.lock)
                else:
                    self.lock.mkdir()
                with self.assertRaises(prefs.PreferenceError):
                    self.write(True)
                with self.assertRaises(prefs.PreferenceError):
                    self.read()
                self.assertEqual(self.pref.read_bytes(), b'{"nsfw":false}')
                self.assertEqual(target.read_bytes(), b'untouched')
                self.no_temps()

    def test_unsafe_directories_and_symlink_components_refused(self):
        self.make_state()
        for mode in (0o720, 0o750, 0o770):
            with self.subTest(mode=oct(mode)):
                self.state.chmod(mode)
                with self.assertRaises(prefs.PreferenceError):
                    self.read()
                with self.assertRaises(prefs.PreferenceError):
                    self.write(True)
        self.state.chmod(0o700)
        self.state.rmdir()
        other = self.home / 'other-dir'
        other.mkdir(mode=0o700)
        self.state.symlink_to(other, target_is_directory=True)
        with self.assertRaises(prefs.PreferenceError):
            self.write(True)
        self.assertEqual(list(other.iterdir()), [])

    def test_group_writable_config_directory_uses_private_fallback(self):
        self.make_state()
        self.state.parent.chmod(0o770)
        self.assertIs(self.read(), False)
        self.write(True)
        self.assertIs(self.read(), True)
        self.assertFalse(self.pref.exists())
        self.assertEqual(json.loads((self.home / '.civitai-safe/preferences.json').read_text()),
                         {'nsfw': True})

    def test_private_modes_under_umasks_without_broadening(self):
        self.make_state()  # Independent of the per-case umask.
        for mask, expected in ((0o000, 0o600), (0o077, 0o600), (0o277, 0o400)):
            with self.subTest(mask=oct(mask)):
                self.pref.unlink(missing_ok=True)
                self.lock.unlink(missing_ok=True)
                old = os.umask(mask)
                try:
                    self.write(True)
                    self.assertIs(self.read(), True)
                    self.write(False)
                    self.assertIs(self.read(), False)
                    self.assertEqual(stat.S_IMODE(self.pref.stat().st_mode), expected)
                    self.assertEqual(stat.S_IMODE(self.lock.stat().st_mode), expected)
                    self.no_temps()
                finally:
                    os.umask(old)

    def test_owner_read_masked_fails_without_publishing(self):
        self.make_state()
        old = os.umask(0o777)
        try:
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
            self.assertFalse(self.pref.exists())
            self.assertFalse(self.lock.exists())
            self.no_temps()
        finally:
            os.umask(old)

    def test_partial_write_and_failure_preserve_old_and_remove_temp(self):
        self.write(False)
        real_write = os.write
        calls = 0
        def fail_later(fd, data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_write(fd, data[:4])
            raise OSError('deliberate test failure')
        with mock.patch.object(prefs.os, 'write', side_effect=fail_later):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), False)
        self.no_temps()
        with mock.patch.object(prefs.os, 'write', return_value=0):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), False)
        self.no_temps()

    def test_partial_writes_are_completed(self):
        real_write = os.write
        with mock.patch.object(prefs.os, 'write', side_effect=lambda fd, data: real_write(fd, data[:2])):
            self.write(True)
        self.assertIs(self.read(), True)
        self.no_temps()

    def test_temp_fsync_and_replace_failures_preserve_old(self):
        self.write(False)
        with mock.patch.object(prefs.os, 'fsync', side_effect=OSError('failed')):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), False)
        self.no_temps()
        with mock.patch.object(prefs.os, 'replace', side_effect=OSError('failed')):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), False)
        self.no_temps()

    def test_directory_fsync_failure_is_reported_after_publication(self):
        self.write(False)
        real_fsync = os.fsync
        def fail_directory(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError('failed')
            real_fsync(fd)
        with mock.patch.object(prefs.os, 'fsync', side_effect=fail_directory):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), True)
        self.no_temps()

    def test_initial_creation_never_clobbers_racing_file_or_symlink(self):
        for kind in ('file', 'symlink'):
            with self.subTest(kind=kind):
                self.make_state()
                self.pref.unlink(missing_ok=True)
                target = self.home / 'target'
                target.write_bytes(b'untouched')
                target.chmod(0o600)
                real_link = os.link
                def race(src, dst, **kwargs):
                    self.assertTrue(src.startswith('/proc/self/fd/'))
                    if kind == 'file':
                        self.pref.write_bytes(b'other writer')
                        self.pref.chmod(0o600)
                    else:
                        self.pref.symlink_to(target)
                    return real_link(src, dst, **kwargs)
                with mock.patch.object(prefs.os, 'link', side_effect=race):
                    with self.assertRaises(prefs.PreferenceError):
                        self.write(True)
                if kind == 'file':
                    self.assertEqual(self.pref.read_bytes(), b'other writer')
                else:
                    self.assertTrue(self.pref.is_symlink())
                self.assertEqual(target.read_bytes(), b'untouched')
                self.no_temps()

    def test_unavailable_descriptor_link_fails_closed(self):
        self.make_state()
        with mock.patch.object(prefs.os, 'link', side_effect=OSError('unsupported')):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertFalse(self.pref.exists())
        self.no_temps()

    def test_random_temp_collision_does_not_delete_existing_entry(self):
        self.write(False)
        collision = self.state / ('.preferences-' + '0' * 32 + '.tmp')
        collision.write_bytes(b'not ours')
        collision.chmod(0o600)
        with mock.patch.object(prefs.secrets, 'token_hex', return_value='0' * 32):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertEqual(collision.read_bytes(), b'not ours')
        self.assertIs(self.read(), False)

    def test_race_swapping_existing_preference_or_lock_is_detected(self):
        for which in ('preference', 'lock', 'hardlink', 'modify'):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as tmp:
                # Each subcase uses a fresh isolated home.
                with mock.patch.object(Path, 'home', return_value=Path(tmp)):
                    self.write(False)
                    state = Path(tmp) / '.config' / 'civitai-safe'
                    pref, lock = state / 'preferences.json', state / 'preferences.lock'
                    target = Path(tmp) / 'target'
                    target.write_bytes(b'untouched')
                    target.chmod(0o600)
                    real_fsync = os.fsync
                    fired = False
                    def swap(fd):
                        nonlocal fired
                        real_fsync(fd)
                        if fired or not stat.S_ISREG(os.fstat(fd).st_mode):
                            return
                        fired = True
                        victim = lock if which == 'lock' else pref
                        if which == 'modify':
                            victim.write_bytes(b'{"nsfw":true}')
                        elif which == 'hardlink':
                            os.link(pref, state / 'extra-link')
                        else:
                            victim.rename(state / 'saved')
                            victim.symlink_to(target)
                    with mock.patch.object(prefs.os, 'fsync', side_effect=swap):
                        with self.assertRaises(prefs.PreferenceError):
                            self.write(True)
                    self.assertTrue(fired)
                    self.assertEqual(target.read_bytes(), b'untouched')
                    self.assertEqual(list(state.glob('.preferences-*.tmp')), [])
                    if which in ('preference', 'lock'):
                        self.assertEqual((state / 'saved').read_bytes(),
                                         b'{"nsfw":false}\n' if which == 'preference' else b'')

    def test_race_swapping_temp_is_detected_without_deleting_intruder(self):
        self.write(False)
        target = self.home / 'target'
        target.write_bytes(b'untouched')
        real_fsync = os.fsync
        intruder = None
        def swap(fd):
            nonlocal intruder
            real_fsync(fd)
            path = Path(os.readlink('/proc/self/fd/%d' % fd))
            if path.name.startswith('.preferences-'):
                intruder = path
                path.rename(self.state / 'saved-temp')
                path.symlink_to(target)
        with mock.patch.object(prefs.os, 'fsync', side_effect=swap):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertIs(self.read(), False)
        self.assertIsNotNone(intruder)
        self.assertTrue(intruder.is_symlink())
        self.assertEqual(target.read_bytes(), b'untouched')

    def test_temporary_hardlink_or_directory_permission_change_aborts(self):
        for attack in ('hardlink', 'directory'):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as tmp:
                with mock.patch.object(Path, 'home', return_value=Path(tmp)):
                    self.write(False)
                    state = Path(tmp) / '.config' / 'civitai-safe'
                    real_fsync = os.fsync
                    fired = False
                    def attack_after_sync(fd):
                        nonlocal fired
                        real_fsync(fd)
                        if not fired and stat.S_ISREG(os.fstat(fd).st_mode):
                            fired = True
                            if attack == 'hardlink':
                                os.link('/proc/self/fd/%d' % fd, state / 'extra', follow_symlinks=True)
                            else:
                                state.chmod(0o770)
                    with mock.patch.object(prefs.os, 'fsync', side_effect=attack_after_sync):
                        with self.assertRaises(prefs.PreferenceError):
                            self.write(True)
                    self.assertTrue(fired)
                    state.chmod(0o700)
                    self.assertIs(self.read(), False)
                    self.assertEqual(list(state.glob('.preferences-*.tmp')), [])

    def test_replacement_source_swap_at_syscall_is_detected(self):
        self.write(False)
        target = self.home / 'target'
        target.write_bytes(b'untouched')
        real_replace = os.replace
        def swap(src, dst, **kwargs):
            os.rename(src, 'saved-temp', src_dir_fd=kwargs['src_dir_fd'], dst_dir_fd=kwargs['src_dir_fd'])
            os.symlink(target, src, dir_fd=kwargs['src_dir_fd'])
            return real_replace(src, dst, **kwargs)
        with mock.patch.object(prefs.os, 'replace', side_effect=swap):
            with self.assertRaises(prefs.PreferenceError):
                self.write(True)
        self.assertEqual(target.read_bytes(), b'untouched')
        self.assertTrue(self.pref.is_symlink())
        with self.assertRaises(prefs.PreferenceError):
            self.read()

    def test_writer_waits_for_persistent_exclusive_lock(self):
        self.write(False)
        fd = os.open(self.lock, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        began = threading.Event()
        def writer():
            began.set()
            self.write(True)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(writer)
                self.assertTrue(began.wait(2))
                time.sleep(0.1)
                self.assertFalse(future.done())
                os.close(fd)
                fd = None
                future.result(timeout=5)
        finally:
            if fd is not None:
                os.close(fd)
        self.assertIs(self.read(), True)
        self.no_temps()

    def test_lock_replacement_while_waiting_is_detected(self):
        self.write(False)
        fd = os.open(self.lock, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        opened = threading.Event()
        def open_tracking(dirfd, name, flags, mode=0o600):
            result = cli.open_regular(dirfd, name, flags, mode)
            if name == 'preferences.lock':
                opened.set()
            return result
        def writer():
            prefs.write_preference(True, cli.token_dir, open_tracking, cli.same_inode)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(writer)
                self.assertTrue(opened.wait(3))
                self.lock.rename(self.state / 'old-lock')
                self.lock.write_bytes(b'')
                self.lock.chmod(0o600)
                os.close(fd)
                fd = None
                with self.assertRaises(prefs.PreferenceError):
                    future.result(timeout=5)
        finally:
            if fd is not None:
                os.close(fd)
        self.assertIs(self.read(), False)
        self.no_temps()

    def test_reader_waits_for_writer_lock(self):
        self.write(False)
        fd = os.open(self.lock, os.O_RDONLY)
        fcntl.flock(fd, fcntl.LOCK_EX)
        opened = threading.Event()
        def open_tracking(dirfd, name, flags, mode=0o600):
            result = cli.open_regular(dirfd, name, flags, mode)
            if name == 'preferences.lock':
                opened.set()
            return result
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(prefs.read_preference, cli.token_dir, open_tracking)
                self.assertTrue(opened.wait(3))
                time.sleep(0.1)
                self.assertFalse(future.done())
                os.close(fd)
                fd = None
                self.assertIs(future.result(timeout=5), False)
        finally:
            if fd is not None:
                os.close(fd)

    def test_reader_retries_when_first_writer_creates_lock_during_open(self):
        self.put(b'{"nsfw":false}')
        raced = False
        def open_race(dirfd, name, flags, mode=0o600):
            nonlocal raced
            if name == 'preferences.json' and not raced:
                raced = True
                self.write(True)
                # Simulate the helper detecting the just-unlinked old inode.
                raise cli.SafeError('changed during open')
            return cli.open_regular(dirfd, name, flags, mode)
        self.assertIs(prefs.read_preference(cli.token_dir, open_race), True)
        self.assertTrue(raced)

    def test_concurrent_writers_and_readers_never_observe_partial_json(self):
        self.write(False)
        barrier = threading.Barrier(9)
        def worker(index):
            barrier.wait(timeout=5)
            for n in range(25):
                if index < 6:
                    self.write(bool((n + index) % 2))
                else:
                    self.assertIs(type(self.read()), bool)
        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
            futures = [pool.submit(worker, i) for i in range(9)]
            for future in futures:
                future.result(timeout=30)
        self.assertIs(type(self.read()), bool)
        self.no_temps()

    def test_separate_processes_cooperate_on_one_lock(self):
        self.write(False)
        context = multiprocessing.get_context('spawn')
        start, results = context.Event(), context.Queue()
        processes = [context.Process(target=_process_writer,
                                     args=(str(self.home), start, results, i))
                     for i in range(5)]
        try:
            for process in processes:
                process.start()
            start.set()
            for _ in processes:
                self.assertIsNone(results.get(timeout=30))
            for process in processes:
                process.join(timeout=10)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            results.close()
            results.join_thread()
        self.assertIs(type(self.read()), bool)
        self.no_temps()

    def test_no_sensitive_values_in_messages_output_or_files(self):
        sentinel = 'secret-value-not-for-display'
        output = io.StringIO()
        def failing_dir(_create):
            raise RuntimeError(sentinel)
        with redirect_stdout(output), redirect_stderr(output):
            for operation in (lambda: self.write(sentinel),
                              lambda: prefs.read_preference(failing_dir, cli.open_regular),
                              lambda: prefs.write_preference(True, failing_dir, cli.open_regular, cli.same_inode)):
                with self.assertRaises(prefs.PreferenceError) as error:
                    operation()
                self.assertNotIn(sentinel, str(error.exception))
        self.assertNotIn(sentinel, output.getvalue())
        self.write(True)
        self.assertNotIn(sentinel.encode(), self.pref.read_bytes())


if __name__ == '__main__':
    unittest.main()
