"""Private persistence for the single NSFW preference.

The filesystem helpers are injected by the caller to avoid a dependency on the
CLI module.  Errors intentionally contain no file contents or user-supplied
values.  Writers cooperate using a persistent, separate flock file; readers
observe either a complete old document or a complete new one.
"""

import fcntl
import json
import os
import secrets
import stat


class PreferenceError(Exception):
    """The preference could not be safely read or saved."""


_PREFERENCE = 'preferences.json'
_LOCK = 'preferences.lock'
_TEMP_PREFIX = '.preferences-'
_MAX_BYTES = 4096


def _checked_stat(fd, *, allow_unlinked=False):
    """Recheck properties that could have changed since open_regular."""
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_nlink not in ((0, 1) if allow_unlinked else (1,))
            or info.st_mode & 0o077):
        raise PreferenceError('A preference state file is unsafe or changed.')
    return info


def _check_directory(fd):
    info = os.fstat(fd)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077):
        raise PreferenceError('The preference directory is unsafe or changed.')


def _check_identity(fd, dirfd, name, same_inode):
    _checked_stat(fd)
    if not same_inode(fd, dirfd, name):
        raise PreferenceError('A preference state file changed during the operation.')
    _checked_stat(fd)


def _check_read_lock(fd, dirfd):
    opened = _checked_stat(fd)
    actual = os.stat(_LOCK, dir_fd=dirfd, follow_symlinks=False)
    if (not stat.S_ISREG(actual.st_mode)
            or (opened.st_dev, opened.st_ino) != (actual.st_dev, actual.st_ino)):
        raise PreferenceError('The preference lock changed during the operation.')
    _checked_stat(fd)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate key')
        result[key] = value
    return result


def _read_value(fd, *, allow_unlinked=False):
    before = _checked_stat(fd, allow_unlinked=allow_unlinked)
    chunks = []
    size = 0
    while size <= _MAX_BYTES:
        block = os.read(fd, _MAX_BYTES + 1 - size)
        if not block:
            break
        chunks.append(block)
        size += len(block)
    # A cooperating atomic replacement can unlink the open old inode while a
    # reader is using it.  Its complete snapshot remains safe to read.
    after = _checked_stat(fd, allow_unlinked=allow_unlinked)
    if (size > _MAX_BYTES or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or (before.st_nlink == after.st_nlink
                and before.st_ctime_ns != after.st_ctime_ns)):
        raise PreferenceError('Preference data is invalid or changed.')
    try:
        data = json.loads(b''.join(chunks).decode('utf-8'),
                          object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError, RecursionError):
        raise PreferenceError('Preference data is invalid.') from None
    if not isinstance(data, dict) or set(data) != {'nsfw'} or type(data['nsfw']) is not bool:
        raise PreferenceError('Preference data is invalid.')
    return data['nsfw']


def read_preference(token_dir, open_regular):
    """Read the stored bool, returning False when the directory or file is absent.

    Unsafe or invalid state raises PreferenceError instead of becoming a default.
    The injected token_dir returns an owned directory descriptor, or None.
    """
    dirfd = fd = lockfd = None
    try:
        dirfd = token_dir(False)
        if dirfd is None:
            return False
        _check_directory(dirfd)
        for attempt in range(2):
            try:
                lockfd = open_regular(dirfd, _LOCK, os.O_RDONLY)
            except FileNotFoundError:
                lockfd = None
            if lockfd is not None:
                fcntl.flock(lockfd, fcntl.LOCK_SH)
                _check_read_lock(lockfd, dirfd)
            try:
                try:
                    fd = open_regular(dirfd, _PREFERENCE, os.O_RDONLY)
                except FileNotFoundError:
                    return False
                result = _read_value(fd, allow_unlinked=True)
                if lockfd is not None:
                    _check_read_lock(lockfd, dirfd)
                return result
            except Exception:
                # If the lock appeared during an unlocked read, a concurrent
                # first writer may have replaced the file between open and
                # open_regular's link-count check. Retry only under that lock.
                if lockfd is not None or attempt:
                    raise
                try:
                    os.stat(_LOCK, dir_fd=dirfd, follow_symlinks=False)
                except FileNotFoundError:
                    raise
                if fd is not None:
                    os.close(fd)
                    fd = None
    except PreferenceError:
        raise
    except Exception:
        raise PreferenceError('Unable to read preference safely.') from None
    finally:
        if fd is not None:
            os.close(fd)
        if lockfd is not None:
            os.close(lockfd)
        if dirfd is not None:
            os.close(dirfd)


def _write_all(fd, payload):
    remaining = memoryview(payload)
    while remaining:
        count = os.write(fd, remaining)
        if count <= 0:
            raise OSError('short write')
        remaining = remaining[count:]


def write_preference(value, token_dir, open_regular, same_inode):
    """Atomically save a bool under an exclusive, persistent writer lock.

    Only modes allowed by the process umask are used; neither the lock nor the
    temporary file is ever made more permissive after creation.  If the initial
    preference is absent, descriptor-based linking provides no-clobber creation.
    A failure after publication (such as a directory fsync failure) may mean the
    new value is visible but its durability is unknown.
    """
    if type(value) is not bool:
        raise PreferenceError('The preference must be a boolean.')
    dirfd = lockfd = oldfd = tempfd = None
    created_lock = False
    temp = None
    try:
        dirfd = token_dir(True)
        if dirfd is None:
            raise PreferenceError('Unable to open the preference directory.')
        _check_directory(dirfd)
        # An existing lock must never be replaced or removed by cooperating writers.
        # A read-only descriptor supports flock even when the umask removes
        # owner write permission. Never broaden the requested file mode.
        try:
            lockfd = open_regular(dirfd, _LOCK, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created_lock = True
        except FileExistsError:
            lockfd = open_regular(dirfd, _LOCK, os.O_RDONLY)
        fcntl.flock(lockfd, fcntl.LOCK_EX)
        _check_identity(lockfd, dirfd, _LOCK, same_inode)
        if not os.fstat(lockfd).st_mode & 0o400:
            # An inaccessible new lock would prevent later cooperating writers.
            if created_lock and same_inode(lockfd, dirfd, _LOCK):
                os.unlink(_LOCK, dir_fd=dirfd)
            raise PreferenceError('The umask prevents use of the preference lock.')
        try:
            oldfd = open_regular(dirfd, _PREFERENCE, os.O_RDONLY)
        except FileNotFoundError:
            oldfd = None
        if oldfd is not None:
            _check_identity(oldfd, dirfd, _PREFERENCE, same_inode)
            _read_value(oldfd)  # Invalid or unsafe existing state is not overwritten.
            _check_identity(oldfd, dirfd, _PREFERENCE, same_inode)
            oldstat = os.fstat(oldfd)

        temp = _TEMP_PREFIX + secrets.token_hex(16) + '.tmp'
        tempfd = open_regular(dirfd, temp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        if not os.fstat(tempfd).st_mode & 0o400:
            raise PreferenceError('The umask prevents reading the saved preference.')
        payload = b'{"nsfw":true}\n' if value else b'{"nsfw":false}\n'
        _write_all(tempfd, payload)
        os.fsync(tempfd)

        _check_directory(dirfd)
        _check_identity(lockfd, dirfd, _LOCK, same_inode)
        _check_identity(tempfd, dirfd, temp, same_inode)
        if oldfd is None:
            # Linking the open inode, not a mutable source pathname, ensures
            # no existing name (including a symlink) can be clobbered.
            os.link('/proc/self/fd/%d' % tempfd, _PREFERENCE,
                    dst_dir_fd=dirfd, follow_symlinks=True)
            if not same_inode(tempfd, dirfd, _PREFERENCE):
                raise PreferenceError('Preference publication could not be verified.')
            if not same_inode(tempfd, dirfd, temp):
                raise PreferenceError('Temporary preference changed during publication.')
            os.unlink(temp, dir_fd=dirfd)
            temp = None
        else:
            _check_identity(oldfd, dirfd, _PREFERENCE, same_inode)
            current = os.fstat(oldfd)
            if (current.st_size != oldstat.st_size or current.st_mtime_ns != oldstat.st_mtime_ns
                    or current.st_ctime_ns != oldstat.st_ctime_ns):
                raise PreferenceError('The preference changed during the operation.')
            os.replace(temp, _PREFERENCE, src_dir_fd=dirfd, dst_dir_fd=dirfd)
            temp = None
        _check_identity(tempfd, dirfd, _PREFERENCE, same_inode)
        _check_identity(lockfd, dirfd, _LOCK, same_inode)
        os.fsync(dirfd)
    except PreferenceError:
        raise
    except Exception:
        # Avoid exposing paths, injected helper messages, or stored contents.
        raise PreferenceError('Unable to save preference safely; it may already have changed.') from None
    finally:
        if tempfd is not None:
            # Never intentionally remove a name that no longer denotes our inode.
            if temp is not None and dirfd is not None:
                try:
                    if same_inode(tempfd, dirfd, temp):
                        os.unlink(temp, dir_fd=dirfd)
                except Exception:
                    pass
            os.close(tempfd)
        if oldfd is not None:
            os.close(oldfd)
        if lockfd is not None:
            os.close(lockfd)  # releases flock
        if dirfd is not None:
            os.close(dirfd)
