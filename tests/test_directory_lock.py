"""Offline, real-flock regressions for destination-directory transfer locking.

Children communicate through pipes rather than sleeps.  They remain alive
until released so successful assertions cannot be explained by process exit
closing a leaked lock.  Every wait is bounded and child processes are reaped.
"""
import contextlib
import errno
import fcntl
import io
import multiprocessing
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import test_cli as fixtures
import civitai_download as cli


# These are generous for loaded CI machines, but even a blocking-lock regression
# is terminated by the parent rather than hanging the suite.
WAIT = 10
CHILD_WAIT = 30
CTX = multiprocessing.get_context('spawn')


class _QuietProgress:
    """The transfer's progress display is irrelevant to these lock tests."""
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, amount):
        pass


def _result(client, action):
    try:
        action()
    except BaseException as exc:
        return ('error', type(exc).__name__, str(exc), list(client.requests))
    return ('ok', '', '', list(client.requests))


def _download_worker(conn, release, directory, home, name, phase, outcome):
    """Run an offline transfer, optionally stopping at a selected transfer phase."""
    os.environ['HOME'] = str(home)
    fd = None
    released = False
    try:
        fd = cli.safe_dir(directory)

        def pause():
            nonlocal released
            conn.send(('phase', phase))
            if not release.poll(CHILD_WAIT):
                raise TimeoutError('parent did not release paused transfer')
            release.recv_bytes()
            released = True

        class Response(fixtures.Response):
            def read(self, size=-1):
                if phase == 'read' and not getattr(self, '_paused', False):
                    self._paused = True
                    pause()
                if phase == 'after_block':
                    if not getattr(self, '_read_first', False):
                        self._read_first = True
                        return super().read(4)
                    if not getattr(self, '_paused', False):
                        self._paused = True
                        pause()
                if outcome == 'interrupt':
                    raise KeyboardInterrupt('simulated transfer interruption')
                return super().read(size)

        if outcome == 'resume':
            response = Response(206, fixtures.BODY[4:], {'Content-Length': '4',
                                'Content-Range': 'bytes 4-7/8', 'ETag': '"v1"'})
        else:
            body = fixtures.BODY[:4] if outcome == 'short' else fixtures.BODY
            response = Response(200, body, {'Content-Length': '8', 'ETag': '"v1"'})
        client = fixtures.FakeClient(response)
        if outcome == 'open_error':
            def fail_open(url, headers=None):
                client.requests.append((url, headers or {}))
                raise OSError(errno.EIO, 'simulated transport failure')
            client.open = fail_open

        original_hash = cli.hash_fd
        original_link = os.link
        original_unlink = os.unlink
        original_flock = fcntl.flock
        lock_attempts = []

        def observed_flock(lock_fd, operation):
            lock_attempts.append((lock_fd, operation, stat.S_ISDIR(os.fstat(lock_fd).st_mode),
                                  lock_fd != fd))
            return original_flock(lock_fd, operation)

        def verify(*args, **kwargs):
            if phase == 'verify':
                pause()
            return original_hash(*args, **kwargs)

        def promote(*args, **kwargs):
            if phase == 'promote':
                pause()
            return original_link(*args, **kwargs)

        def cleanup(path, *args, **kwargs):
            if phase == 'cleanup' and path == name + '.part.meta':
                pause()
            return original_unlink(path, *args, **kwargs)

        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(cli, 'hash_fd', side_effect=verify), \
                mock.patch.object(cli, 'tqdm', _QuietProgress), \
                mock.patch.object(cli.os, 'link', side_effect=promote), \
                mock.patch.object(cli.os, 'unlink', side_effect=cleanup), \
                mock.patch.object(cli.fcntl, 'flock', side_effect=observed_flock):
            result = _result(client, lambda: cli.download(client, fd, 9, fixtures.model_file(name=name)))
        observations = []
        for lock_fd, operation, is_directory, independent in lock_attempts:
            try:
                os.fstat(lock_fd)
            except OSError as exc:
                closed = exc.errno == errno.EBADF
            else:
                closed = False
            observations.append((operation, is_directory, independent, closed))
        result += (observations,)
        conn.send(('result', result))
        # Keep the caller's directory fd and process alive after return/error.
        if not released and release.poll(CHILD_WAIT):
            release.recv_bytes()
    except BaseException as exc:
        try:
            conn.send(('worker_error', type(exc).__name__, str(exc)))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if fd is not None:
            os.close(fd)
        conn.close()
        release.close()


def _shared_fd_worker(conn, directory):
    """Two simultaneous calls deliberately share one caller directory fd."""
    fd = None
    release = threading.Event()
    entered = threading.Event()
    owner = None
    try:
        fd = cli.safe_dir(directory)

        class Paused(fixtures.Response):
            def read(self, size=-1):
                if not entered.is_set():
                    entered.set()
                    if not release.wait(CHILD_WAIT):
                        raise TimeoutError('parent did not release first transfer')
                return super().read(size)

        owner_client = fixtures.FakeClient(Paused(200, fixtures.BODY,
                                                   {'Content-Length': '8', 'ETag': '"v1"'}))
        owner_results = []
        owner = threading.Thread(target=lambda: owner_results.append(_result(
            owner_client, lambda: cli.download(owner_client, fd, 9,
                                                fixtures.model_file(name='first.safetensors')))))
        with contextlib.redirect_stdout(io.StringIO()):
            owner.start()
            if not entered.wait(WAIT):
                conn.send(('worker_error', 'first transfer did not reach read'))
                return
            client = fixtures.FakeClient(fixtures.initial_response())
            result = _result(client, lambda: cli.download(client, fd, 9,
                                                          fixtures.model_file(name='second.safetensors')))
            conn.send(('result', result))
            release.set()
            owner.join(WAIT)
            if owner.is_alive():
                conn.send(('worker_error', 'first transfer did not finish'))
                return
            conn.send(('owner', owner_results[0]))
    except BaseException as exc:
        try:
            conn.send(('worker_error', type(exc).__name__, str(exc)))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        release.set()
        if owner is not None:
            owner.join(WAIT)
        if fd is not None and (owner is None or not owner.is_alive()):
            os.close(fd)
        conn.close()


def _caller_lock_worker(conn, directory):
    """A held caller fd must conflict with download's independently opened fd."""
    fd = None
    try:
        fd = cli.safe_dir(directory)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = fixtures.FakeClient(fixtures.initial_response())
        with contextlib.redirect_stdout(io.StringIO()):
            result = _result(client, lambda: cli.download(client, fd, 9, fixtures.model_file()))
        # The caller's original lock and descriptor must still be intact.
        other = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                caller_still_locked = True
            else:
                caller_still_locked = False
        finally:
            os.close(other)
        conn.send(('result', result, caller_still_locked))
    except BaseException as exc:
        conn.send(('worker_error', type(exc).__name__, str(exc)))
    finally:
        if fd is not None:
            os.close(fd)
        conn.close()


def _unsupported_worker(conn, directory):
    fd = None
    try:
        fd = cli.safe_dir(directory)
        client = fixtures.FakeClient(fixtures.initial_response())
        attempted = []

        def unsupported(lock_fd, operation):
            attempted.append((lock_fd, operation, os.fstat(lock_fd).st_mode))
            raise OSError(errno.EOPNOTSUPP, 'flock not supported')

        with mock.patch.object(cli.fcntl, 'flock', side_effect=unsupported), \
                contextlib.redirect_stdout(io.StringIO()):
            result = _result(client, lambda: cli.download(client, fd, 9, fixtures.model_file()))
        observations = []
        for lock_fd, operation, mode in attempted:
            try:
                os.fstat(lock_fd)
            except OSError as exc:
                closed = exc.errno == errno.EBADF
            else:
                closed = False
            observations.append((operation, stat.S_ISDIR(mode), lock_fd != fd, closed))
        caller_open = stat.S_ISDIR(os.fstat(fd).st_mode)
        conn.send(('result', result, observations, caller_open))
    except BaseException as exc:
        conn.send(('worker_error', type(exc).__name__, str(exc)))
    finally:
        if fd is not None:
            os.close(fd)
        conn.close()


class _Release:
    """Idempotent pipe signal; safe even if the paused child was killed."""
    def __init__(self, conn):
        self.conn = conn
        self.sent = False

    def set(self):
        if not self.sent:
            self.sent = True
            try:
                self.conn.send_bytes(b'continue')
            except (BrokenPipeError, EOFError, OSError):
                pass


def _stop_process(process, conn, release=None):
    if release is not None:
        release.set()
    process.join(WAIT)
    if process.is_alive():
        process.kill()
        process.join(WAIT)
    conn.close()
    if release is not None:
        release.conn.close()


def _snapshot(directory):
    """Contents and stable identity metadata, excluding read-induced atime."""
    result = {}
    for path in Path(directory).iterdir():
        st = path.lstat()
        result[path.name] = (st.st_ino, stat.S_IMODE(st.st_mode), st.st_size,
                             st.st_mtime_ns, path.read_bytes() if path.is_file() else None)
    return result


class DirectoryLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / 'models'
        self.dest.mkdir(mode=0o700)
        self.other = self.root / 'other-models'
        self.other.mkdir(mode=0o700)
        self.home1 = self.root / 'home1'
        self.home2 = self.root / 'home2'
        self.home1.mkdir(mode=0o700)
        self.home2.mkdir(mode=0o700)

    def start_transfer(self, directory=None, home=None, name='first.safetensors',
                       phase=None, outcome='success'):
        parent, child = CTX.Pipe(duplex=False)
        release_child, release_parent = CTX.Pipe(duplex=False)
        release = _Release(release_parent)
        process = CTX.Process(target=_download_worker,
                              args=(child, release_child, str(directory or self.dest),
                                    str(home or self.home1), name, phase, outcome))
        process.start()
        child.close()
        release_child.close()
        self.addCleanup(_stop_process, process, parent, release)
        return process, parent, release

    def start_worker(self, target):
        parent, child = CTX.Pipe(duplex=False)
        process = CTX.Process(target=target, args=(child, str(self.dest)))
        process.start()
        child.close()
        self.addCleanup(_stop_process, process, parent)
        return process, parent

    def receive(self, process, conn):
        self.assertTrue(conn.poll(WAIT), 'child did not respond promptly (possibly blocking on flock)')
        try:
            message = conn.recv()
        except EOFError:
            self.fail('child exited without reporting a result (exit code %r)' % process.exitcode)
        self.assertNotEqual(message[0], 'worker_error', repr(message))
        return message

    def assert_busy_failure(self, result):
        self.assertEqual(result[0], 'error', repr(result))
        # A safe download-level refusal or the underlying flock error is fine;
        # an unrelated error, including a depleted fake response, is not.
        self.assertIn(result[1], ('SafeError', 'BlockingIOError', 'OSError'), repr(result))
        self.assertEqual(result[3], [], 'a refused contender made an HTTP request')

    def assert_directory_locked(self, directory):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            with self.assertRaises(BlockingIOError, msg='transfer did not lock the directory inode'):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)

    def assert_directory_unlocked(self, directory):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.fail('directory lock remained held after download returned')
        finally:
            os.close(fd)

    def test_distinct_names_and_homes_contend_before_writes_or_network(self):
        owner, owner_conn, release = self.start_transfer(phase='read')
        self.assertEqual(self.receive(owner, owner_conn), ('phase', 'read'))
        self.assert_directory_locked(self.dest)
        before = _snapshot(self.dest)
        contender, conn, _ = self.start_transfer(home=self.home2, name='second.safetensors')
        self.assert_busy_failure(self.receive(contender, conn)[1])
        self.assertEqual(_snapshot(self.dest), before)
        release.set()
        self.assertEqual(self.receive(owner, owner_conn)[1][0], 'ok')
        self.assertEqual((self.dest / 'first.safetensors').read_bytes(), fixtures.BODY)

    def test_filename_and_partial_state_names_cannot_overlap_concurrently(self):
        # The first model's final name is the second model's partial name.  If
        # per-file locks are used, the contender can create that partial while
        # the first transfer is still writing a different partial and sidecar.
        owner, owner_conn, release = self.start_transfer(name='model.safetensors.part', phase='read')
        self.assertEqual(self.receive(owner, owner_conn), ('phase', 'read'))
        self.assert_directory_locked(self.dest)
        before = _snapshot(self.dest)
        contender, conn, _ = self.start_transfer(home=self.home2, name='model.safetensors')
        self.assert_busy_failure(self.receive(contender, conn)[1])
        self.assertEqual(_snapshot(self.dest), before)
        release.set()
        self.assertEqual(self.receive(owner, owner_conn)[1][0], 'ok')

    def test_lock_covers_read_verification_promotion_and_cleanup(self):
        for phase in ('read', 'verify', 'promote', 'cleanup'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(dir=self.root) as directory:
                owner, conn, release = self.start_transfer(directory=directory, phase=phase)
                self.assertEqual(self.receive(owner, conn), ('phase', phase))
                self.assert_directory_locked(directory)
                self.assertEqual(list(Path(directory).glob('*.part.lock')), [])
                release.set()
                self.assertEqual(self.receive(owner, conn)[1][0], 'ok')
                self.assert_directory_unlocked(directory)

    def test_simultaneous_calls_sharing_caller_fd_still_conflict(self):
        process, conn = self.start_worker(_shared_fd_worker)
        message = self.receive(process, conn)
        self.assertEqual(message[0], 'result')
        self.assert_busy_failure(message[1])
        owner = self.receive(process, conn)
        self.assertEqual(owner[0], 'owner')
        self.assertEqual(owner[1][0], 'ok', repr(owner))
        self.assertFalse((self.dest / 'second.safetensors').exists())
        self.assertFalse((self.dest / 'second.safetensors.part').exists())

    def test_independent_open_not_dup_of_already_locked_caller_fd(self):
        process, conn = self.start_worker(_caller_lock_worker)
        message = self.receive(process, conn)
        self.assertEqual(message[0], 'result')
        self.assert_busy_failure(message[1])
        self.assertTrue(message[2], 'download disturbed the caller\'s existing lock')
        self.assertEqual(_snapshot(self.dest), {})

    def test_external_directory_lock_fails_nonblocking_before_any_writes(self):
        fd = os.open(self.dest, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = _snapshot(self.dest)
        contender, conn, _ = self.start_transfer(name='blocked.safetensors')
        self.assert_busy_failure(self.receive(contender, conn)[1])
        self.assertEqual(_snapshot(self.dest), before)

    def test_different_directories_transfer_independently(self):
        owner, conn, release = self.start_transfer(phase='read')
        self.assertEqual(self.receive(owner, conn), ('phase', 'read'))
        self.assert_directory_locked(self.dest)
        other, other_conn, _ = self.start_transfer(directory=self.other, home=self.home2,
                                                    name='first.safetensors')
        result = self.receive(other, other_conn)[1]
        self.assertEqual(result[0], 'ok', repr(result))
        self.assertEqual((self.other / 'first.safetensors').read_bytes(), fixtures.BODY)
        self.assert_directory_unlocked(self.other)
        release.set()
        self.assertEqual(self.receive(owner, conn)[1][0], 'ok')

    def test_lock_released_after_success_and_transfer_errors_while_process_alive(self):
        for outcome, expected in (('success', 'ok'), ('short', 'error'),
                                  ('open_error', 'error'), ('interrupt', 'error')):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory(dir=self.root) as directory:
                process, conn, _ = self.start_transfer(directory=directory, outcome=outcome)
                result = self.receive(process, conn)[1]
                self.assertEqual(result[0], expected, repr(result))
                self.assertTrue(process.is_alive(), 'worker exited before lock-release assertion')
                self.assertEqual(len(result[4]), 1, repr(result))
                operation, is_directory, independent, closed = result[4][0]
                self.assertEqual(operation & (fcntl.LOCK_EX | fcntl.LOCK_NB),
                                 fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(is_directory and independent and closed, repr(result))
                self.assert_directory_unlocked(directory)
                self.assertEqual(list(Path(directory).glob('*.part.lock')), [])

    def test_killed_transfer_releases_lock_and_preserves_resumable_partial(self):
        owner, conn, _ = self.start_transfer(name='killed.safetensors', phase='after_block')
        self.assertEqual(self.receive(owner, conn), ('phase', 'after_block'))
        self.assert_directory_locked(self.dest)
        self.assertEqual((self.dest / 'killed.safetensors.part').read_bytes(), fixtures.BODY[:4])
        owner.kill()
        owner.join(WAIT)
        self.assertFalse(owner.is_alive())
        self.assert_directory_unlocked(self.dest)
        # A later invocation may recover, not merely acquire the kernel lock.
        later, later_conn, _ = self.start_transfer(home=self.home2, name='killed.safetensors',
                                                   outcome='resume')
        result = self.receive(later, later_conn)[1]
        self.assertEqual(result[0], 'ok', repr(result))
        self.assertEqual(result[3][0][1], {'Range': 'bytes=4-', 'If-Range': '"v1"'})
        self.assertEqual((self.dest / 'killed.safetensors').read_bytes(), fixtures.BODY)
        self.assertEqual(list(self.dest.glob('*.part.lock')), [])

    def test_unsupported_flock_fails_closed_and_closes_opened_directory_fd(self):
        before = _snapshot(self.dest)
        process, conn = self.start_worker(_unsupported_worker)
        message = self.receive(process, conn)
        self.assertEqual(message[0], 'result')
        self.assert_busy_failure(message[1])
        self.assertEqual(_snapshot(self.dest), before)
        self.assertEqual(len(message[2]), 1)
        operation, is_directory, independent, closed = message[2][0]
        self.assertTrue(is_directory, 'flock was not attempted on a directory')
        self.assertTrue(independent, 'the caller descriptor must not be locked directly')
        self.assertEqual(operation & (fcntl.LOCK_EX | fcntl.LOCK_NB), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertTrue(closed, 'lock descriptor was not closed')
        self.assertTrue(message[3], 'the caller fd was closed')

    def test_legacy_lock_untouched_and_old_partial_resumes(self):
        initial, initial_conn, initial_release = self.start_transfer(name='test.safetensors', outcome='short')
        initial_result = self.receive(initial, initial_conn)[1]
        self.assertEqual(initial_result[:2], ('error', 'SafeError'), repr(initial_result))
        initial_release.set()
        self.assertEqual((self.dest / 'test.safetensors.part').read_bytes(), fixtures.BODY[:4])

        legacy = self.dest / 'test.safetensors.part.lock'
        legacy.write_bytes(b'legacy lock sentinel')
        legacy.chmod(0o600)
        before = legacy.stat()
        legacy_fd = os.open(legacy, os.O_RDWR | os.O_CLOEXEC)
        self.addCleanup(os.close, legacy_fd)
        fcntl.flock(legacy_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume, resume_conn, _ = self.start_transfer(name='test.safetensors', outcome='resume')
        result = self.receive(resume, resume_conn)[1]
        self.assertEqual(result[0], 'ok', repr(result))
        self.assertEqual(result[3][0][1], {'Range': 'bytes=4-', 'If-Range': '"v1"'})
        self.assertEqual((self.dest / 'test.safetensors').read_bytes(), fixtures.BODY)
        self.assertFalse((self.dest / 'test.safetensors.part').exists())
        self.assertFalse((self.dest / 'test.safetensors.part.meta').exists())
        after = legacy.stat()
        self.assertEqual((after.st_ino, after.st_mode, after.st_mtime_ns, after.st_size),
                         (before.st_ino, before.st_mode, before.st_mtime_ns, before.st_size))
        self.assertEqual(legacy.read_bytes(), b'legacy lock sentinel')

    def test_lock_open_error_is_safe_before_state_or_network(self):
        fd = cli.safe_dir(self.dest)
        self.addCleanup(os.close, fd)
        client = fixtures.FakeClient(fixtures.initial_response())
        with mock.patch.object(cli.os, 'open', side_effect=OSError(errno.EIO, 'private detail')):
            with self.assertRaisesRegex(cli.SafeError, 'locking'):
                cli.download(client, fd, 9, fixtures.model_file())
        self.assertEqual(client.requests, [])
        self.assertEqual(_snapshot(self.dest), {})

    def test_permission_change_during_lock_acquisition_is_refused(self):
        fd = cli.safe_dir(self.dest)
        self.addCleanup(os.close, fd)
        client = fixtures.FakeClient(fixtures.initial_response())
        real_flock = fcntl.flock
        def change_mode(lockfd, operation):
            real_flock(lockfd, operation)
            self.dest.chmod(0o777)
        try:
            with mock.patch.object(cli.fcntl, 'flock', side_effect=change_mode):
                with self.assertRaisesRegex(cli.SafeError, 'unsafe'):
                    cli.download(client, fd, 9, fixtures.model_file())
        finally:
            self.dest.chmod(0o700)
        self.assertEqual(client.requests, [])
        self.assertEqual(_snapshot(self.dest), {})
        self.assert_directory_unlocked(self.dest)

    def test_lock_close_failure_on_acquisition_is_a_global_cleanup_error(self):
        fd = cli.safe_dir(self.dest)
        self.addCleanup(os.close, fd)
        real_close = os.close
        closed = []
        def fail_close(lockfd):
            # Simulate an uncertain close result while still cleaning up the
            # real test descriptor; production must not assume it was closed.
            real_close(lockfd)
            closed.append(lockfd)
            raise OSError(errno.EIO, 'private detail')
        with mock.patch.object(cli.fcntl, 'flock', side_effect=OSError(errno.EIO, 'bad lock')), \
                mock.patch.object(cli.os, 'close', side_effect=fail_close):
            with self.assertRaises(cli.CleanupError):
                cli.lock_destination(fd)
        self.assertEqual(len(closed), 1)
        self.assertEqual(_snapshot(self.dest), {})

    def test_interrupt_during_lock_closes_only_the_new_descriptor(self):
        fd = cli.safe_dir(self.dest)
        self.addCleanup(os.close, fd)
        opened = []
        def interrupt(lockfd, _operation):
            opened.append(lockfd)
            raise KeyboardInterrupt()
        with mock.patch.object(cli.fcntl, 'flock', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                cli.lock_destination(fd)
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])
        self.assertTrue(stat.S_ISDIR(os.fstat(fd).st_mode))
        self.assertEqual(_snapshot(self.dest), {})

    def test_directory_identity_mismatch_fails_before_flock(self):
        fd = cli.safe_dir(self.dest)
        self.addCleanup(os.close, fd)
        real_fstat = os.fstat
        opened = []
        def mismatch(targetfd):
            value = real_fstat(targetfd)
            if targetfd != fd:
                opened.append(targetfd)
                fields = list(value)
                fields[stat.ST_INO] += 1
                return os.stat_result(fields)
            return value
        with mock.patch.object(cli.os, 'fstat', side_effect=mismatch), \
                mock.patch.object(cli.fcntl, 'flock') as flock:
            with self.assertRaisesRegex(cli.SafeError, 'changed'):
                cli.lock_destination(fd)
        flock.assert_not_called()
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])
        self.assertEqual(_snapshot(self.dest), {})


if __name__ == '__main__':
    unittest.main()
