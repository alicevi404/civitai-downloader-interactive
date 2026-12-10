#!/usr/bin/env python3
"""Interactive Civitai downloader, adapted from ashleykleynhans/civitai-downloader.

Upstream: https://github.com/ashleykleynhans/civitai-downloader, commit
 a95f91dc4de050696e0ec2405e3ae5c57e5faacf; distributed under GPL-3.0.
See upstream/LICENSE in the source project, or LICENSE in an installed copy,
for the complete license. This adaptation is also GPL-3.0; no warranty.
This adaptation was modified on 9 December 2026.
"""
import argparse
import contextvars
import fcntl
import getpass
import hashlib
import http.client
import ipaddress
import json
import os
import re
import secrets
import socket
import ssl
import stat
import sys
import time
import unicodedata
import warnings
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit

from comfy_discovery import MODEL_CATEGORIES, discover_model_roots, suggest_category
import comfy_extra_paths
import nsfw_preferences

try:
    from tqdm import tqdm
except ModuleNotFoundError as exc:
    if exc.name != 'tqdm':
        raise
    tqdm = None

API_HOST = 'civitai.com'
API_BASE = 'https://civitai.com/api/v1/'
NSFW_HOST = 'civitai.red'
TIMEOUT = 30
MAX_REDIRECTS = 5
MAX_METADATA = 4 * 1024 * 1024
MAX_DECODE_ROUNDS = 16
MAX_REVIEW_ENTRIES = 30
MAX_REVIEW_TEXT = 160
MAX_QUEUE_ITEMS = 32
MAX_QUEUE_TEXT = 131072
COMMERCIAL_LABELS = {
    'Image': 'sell generated images',
    'RentCivit': 'use on Civitai generation service',
    'Rent': 'use on other generation services',
    'Sell': 'sell this model',
    'SellMerge': 'sell merges using this model',
}
CHUNK = 1024 * 1024
HEADROOM = 256 * 1024 * 1024
USER_AGENT = 'civitai-downloader-interactive-dev/0.1'
DENY_IP_NETWORKS = tuple(ipaddress.ip_network(value) for value in (
    '0.0.0.0/8', '10.0.0.0/8', '100.64.0.0/10', '127.0.0.0/8',
    '169.254.0.0/16', '172.16.0.0/12', '192.0.0.0/24', '192.0.2.0/24',
    '192.88.99.0/24', '192.168.0.0/16', '198.18.0.0/15', '198.51.100.0/24',
    '203.0.113.0/24', '224.0.0.0/4', '240.0.0.0/4',
    '64:ff9b::/96', '64:ff9b:1::/48', '100::/64', '2001::/23',
    '2001:db8::/32', '2002::/16', '3fff::/20', 'fc00::/7',
    'fe80::/10', 'ff00::/8'))


class SafeError(Exception):
    """Messages must be non-sensitive; interpolate only sanitized values."""


class InputCancelled(SafeError):
    """Input ended or the user explicitly cancelled."""


class AlreadyExists(SafeError):
    """A file already occupies the destination or another known location."""


class CleanupError(SafeError):
    """A resource could not be closed; stop the queue rather than continue."""


def contains_token_or_unbounded_encoding(value, token):
    # This detects literal and repeatedly percent-encoded tokens, not every
    # possible transformation or indirect disclosure of a secret.
    candidate = value
    for _ in range(MAX_DECODE_ROUNDS + 1):
        if token and token in candidate:
            return True
        decoded = unquote(candidate)
        if decoded == candidate:
            return False
        candidate = decoded
    return True


def valid_url(url, initial=False, token=None, initial_host=API_HOST):
    if not isinstance(url, str) or len(url) > 16384 or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise SafeError('Invalid HTTPS address.')
    if contains_token_or_unbounded_encoding(url, token):
        raise SafeError('An address contains a token or excessive nested encoding; refusing it.')
    try:
        p = urlsplit(url)
        host = p.hostname
        port = p.port
        if (p.scheme.lower() != 'https' or not host or p.username is not None or
                p.password is not None or p.fragment or port not in (None, 443)):
            raise ValueError
        host = host.encode('idna').decode('ascii').lower()
        if host.endswith('.') or '%' in host or any(c.isspace() for c in host):
            raise ValueError
        if initial and (initial_host not in (API_HOST, NSFW_HOST) or host != initial_host or
                        p.netloc.lower() not in (initial_host, initial_host + ':443')):
            raise ValueError
        if not p.path.startswith('/') and p.path:
            raise ValueError
        path = urlunsplit(('', '', p.path or '/', p.query, ''))
        return host, path
    except (ValueError, UnicodeError):
        raise SafeError('Invalid or disallowed HTTPS address.') from None


def public_ip(address):
    try:
        ip = ipaddress.ip_address(address)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return (ip.is_global and not (ip.is_multicast or ip.is_unspecified or ip.is_reserved or ip.is_loopback or ip.is_link_local)
                and not any(ip.version == net.version and ip in net for net in DENY_IP_NETWORKS))
    except ValueError:
        return False


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Resolve once, connect only to a checked address, then verify TLS for host."""
    def connect(self):
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        last = None
        for family, kind, proto, _canon, sockaddr in addresses:
            if not public_ip(sockaddr[0]):
                continue
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(self.timeout)
                sock.connect(sockaddr)  # numeric result already checked; never resolve again
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except (OSError, ssl.SSLError) as exc:
                last = exc
                sock.close()
        raise OSError('No validated public address could be connected') from last


class SecureClient:
    def __init__(self, token, connection_factory=None, *, nsfw=False):
        if type(nsfw) is not bool:
            raise ValueError('Mode must be a boolean.')
        self.token = token
        self.nsfw = nsfw
        self.api_host = NSFW_HOST if nsfw else API_HOST
        self.api_base = 'https://%s/api/v1/' % self.api_host
        self.connection_factory = connection_factory or PinnedHTTPSConnection
        # create_default_context() honors SSLKEYLOGFILE, which would leak TLS
        # session secrets. PROTOCOL_TLS_CLIENT verifies certificates/hostnames.
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.context.load_default_certs()

    def open_metadata(self, url):
        return self.open(url, metadata=True)

    def open(self, url, headers=None, *, metadata=False):
        # Every initial API/file URL must use the selected exact origin. No proxy is used.
        valid_url(url, initial=True, token=self.token, initial_host=self.api_host)
        forwarded = {}
        for key, value in (headers or {}).items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SafeError('Invalid request header.')
            lower = key.lower()
            if lower in forwarded or lower not in ('range', 'if-range'):
                raise SafeError('Disallowed request header.')
            if (contains_token_or_unbounded_encoding(value, self.token) or
                    (lower == 'range' and not re.fullmatch(r'bytes=[0-9]{1,20}-', value)) or
                    (lower == 'if-range' and not safe_etag(value, self.token))):
                raise SafeError('Invalid request header.')
            forwarded[lower] = value
        send_auth = True
        for hop in range(MAX_REDIRECTS + 1):
            host, path = valid_url(url, initial=(metadata or hop == 0), token=self.token,
                                   initial_host=self.api_host)
            if host != self.api_host:
                send_auth = False  # permanently strip, even if a later hop returns
            reqheaders = {'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'}
            for key, value in forwarded.items():
                reqheaders['Range' if key == 'range' else 'If-Range'] = value
            if send_auth:
                reqheaders['Authorization'] = 'Bearer ' + self.token
            elif any(contains_token_or_unbounded_encoding(value, self.token) for value in reqheaders.values()):
                raise SafeError('A request header appears to contain the token; refusing it.')
            conn = self.connection_factory(host, 443, timeout=TIMEOUT, context=self.context)
            try:
                conn.request('GET', path, headers=reqheaders)
                response = conn.getresponse()
                if response.status not in (301, 302, 303, 307, 308):
                    return ConnectionResponse(response, conn, hashlib.sha256(url.encode('utf-8')).hexdigest())
                location = response.getheader('Location')
                response.close()
                conn.close()
                if not location or hop == MAX_REDIRECTS:
                    raise SafeError('Invalid redirect or redirect limit exceeded.')
                url = urljoin(url, location)
                valid_url(url, initial=metadata, token=self.token, initial_host=self.api_host)
            except Exception:
                conn.close()
                raise
        raise SafeError('Redirect limit exceeded.')


class ConnectionResponse:
    def __init__(self, response, connection, final_url_sha256):
        self.response, self.connection = response, connection
        self.status = response.status
        self.final_url_sha256 = final_url_sha256
    def getheader(self, key):
        return self.response.getheader(key)
    def read(self, size=-1):
        return self.response.read(size)
    def close(self):
        cleanup_failed = False
        try:
            try:
                self.response.close()
            except Exception:
                cleanup_failed = True
        finally:
            try:
                self.connection.close()
            except Exception:
                cleanup_failed = True
            if cleanup_failed:
                raise CleanupError('Could not close a network resource; queue stopped.') from None


def content_length(response):
    value = response.getheader('Content-Length')
    if value is None:
        return None
    if not re.fullmatch(r'[0-9]{1,20}', value):
        raise SafeError('Invalid response length.')
    return int(value)


def check_encoding(response):
    value = response.getheader('Content-Encoding')
    if value and value.strip().lower() != 'identity':
        raise SafeError('Compressed HTTP responses are not accepted.')


def api_json(client, path):
    response = client.open_metadata(getattr(client, 'api_base', API_BASE) + path)
    try:
        if response.status != 200:
            raise SafeError('The API request failed (HTTP status %d).' % response.status)
        check_encoding(response)
        length = content_length(response)
        if length is not None and length > MAX_METADATA:
            raise SafeError('API metadata is too large.')
        data = bytearray()
        while True:
            chunk = response.read(min(65536, MAX_METADATA + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > MAX_METADATA:
                raise SafeError('API metadata is too large.')
        if length is not None and len(data) != length:
            raise SafeError('API metadata was truncated.')
        try:
            result = json.loads(data.decode('utf-8'))
        except (ValueError, UnicodeError, RecursionError):
            raise SafeError('API returned invalid metadata.') from None
        if not isinstance(result, dict):
            raise SafeError('API returned invalid metadata.')
        return result
    finally:
        response.close()


def positive_id(value):
    text = str(value)
    if not re.fullmatch(r'[1-9][0-9]{0,18}', text):
        raise SafeError('A valid positive numeric ID is required.')
    return int(text)


def parse_model_input(text):
    text = text.strip()
    if re.fullmatch(r'[0-9]+', text):
        return None, positive_id(text)
    try:
        valid_url(text, initial=True, initial_host=API_HOST)
    except SafeError:
        valid_url(text, initial=True, initial_host=NSFW_HOST)
    p = urlsplit(text)
    match = re.fullmatch(r'/models/([1-9][0-9]*)(?:/[^/]*)?/?', p.path)
    if not match:
        raise SafeError('Enter a Civitai model page or a numeric version ID.')
    query = parse_qs(p.query, keep_blank_values=True)
    versions = query.get('modelVersionId', []) + query.get('versionId', [])
    if len(versions) > 1:
        raise SafeError('Model page contains ambiguous version IDs.')
    return positive_id(match.group(1)), positive_id(versions[0]) if versions else None


def clean_text(value, token='', limit=160):
    value = str(value if value is not None else 'unknown')
    if contains_token_or_unbounded_encoding(value, token):
        return '[redacted]'
    candidate = value
    for _ in range(MAX_DECODE_ROUNDS + 1):
        if candidate != value and re.search(r'(?i)[a-z][a-z0-9+.-]{0,31}://', candidate):
            return '[address redacted]'
        decoded = unquote(candidate)
        if decoded == candidate:
            break
        candidate = decoded
    value = ''.join(c if not unicodedata.category(c).startswith('C') else '?' for c in value)
    value = re.sub(r'(?i)[a-z][a-z0-9+.-]{0,31}://[^\s]+', '[address redacted]', value)
    if token:
        value = value.replace(token, '[redacted]')
    return value[:limit]


def filename_ok(name, token=''):
    if not isinstance(name, str) or not name or name in ('.', '..') or name.startswith('.'):
        raise SafeError('The selected filename is unsafe.')
    if (name != name.strip() or name.endswith('.') or len(name.encode('utf-8')) > 220 or
            any(c in '/\\<>:"|?*' or unicodedata.category(c).startswith('C') for c in name) or
            contains_token_or_unbounded_encoding(name, token)):
        raise SafeError('The selected filename is unsafe.')
    if name.lower().endswith(('.zip', '.tar', '.tgz', '.gz', '.gzip', '.bz2', '.xz', '.7z', '.rar', '.zst', '.lz', '.lzma', '.cab', '.iso', '.deb', '.rpm')):
        raise SafeError('Archive downloads are not supported.')
    return name


def reject_archive(file):
    metadata = file.get('metadata') if isinstance(file.get('metadata'), dict) else {}
    fmt = metadata.get('format')
    if isinstance(fmt, str) and fmt.strip().lower() in ('archive', 'zip', 'tar', 'gzip', '7z', 'rar', 'xz', 'bzip2', 'zstd'):
        raise SafeError('Archive downloads are not supported.')


def archive_magic(data):
    return (data.startswith((b'PK\x03\x04', b'PK\x05\x06', b'PK\x07\x08',
                             b'\x1f\x8b', b'BZh', b'\xfd7zXZ\x00', b'7z\xbc\xaf\x27\x1c',
                             b'Rar!\x1a\x07', b'\x28\xb5\x2f\xfd', b'!<arch>\n', b'MSCF'))
            or len(data) >= 262 and data[257:262] == b'ustar')


def choose(items, title, render, default=None):
    if not isinstance(items, list) or not items or len(items) > 10000:
        raise SafeError('No usable choices were returned.')
    if default is not None and (type(default) is not int or not 1 <= default <= len(items)):
        raise SafeError('Invalid default selection.')
    print(title)
    for i, item in enumerate(items, 1):
        print('  %d. %s%s' % (i, render(item), ' (suggested)' if i == default else ''))
    try:
        value = input('Select number%s: ' % (' [%d]' % default if default is not None else '')).strip()
    except EOFError:
        raise InputCancelled('Input ended; cancelled.') from None
    if not value and default is not None:
        return items[default - 1]
    if not value.isascii() or not value.isdigit() or not 1 <= int(value) <= len(items):
        raise SafeError('Invalid selection.')
    return items[int(value) - 1]


def selected_download_url(client, url, token):
    """Validate a file-specific URL and, if necessary, change only its origin."""
    if not getattr(client, 'nsfw', False):
        valid_url(url, initial=True, token=token, initial_host=API_HOST)
        return url
    try:
        valid_url(url, initial=True, token=token, initial_host=NSFW_HOST)
        return url
    except SafeError:
        # Accept a canonical .com file URL returned by the API if present.
        # Revalidate the entire URL before changing just the exact hostname.
        valid_url(url, initial=True, token=token, initial_host=API_HOST)
        parts = urlsplit(url)
        start = url.find('://') + 3
        end = start + len(parts.netloc)
        port = ':443' if parts.netloc.lower().endswith(':443') else ''
        result = url[:start] + NSFW_HOST + port + url[end:]
        valid_url(result, initial=True, token=token, initial_host=NSFW_HOST)
        return result


def nsfw_marker():
    label = 'NSFW MODE'
    if (sys.stdout.isatty() and 'NO_COLOR' not in os.environ and
            os.environ.get('TERM') not in (None, '', 'dumb')):
        return '\x1b[31m' + label + '\x1b[0m'
    return label


def review_string(value, token):
    """Quote bounded, untrusted metadata without exposing tokens or controls."""
    candidate = value
    for _ in range(MAX_DECODE_ROUNDS + 1):
        if ((token and token in candidate) or
                re.search(r'(?i)[a-z][a-z0-9+.-]{0,31}://', candidate)):
            return json.dumps('[redacted]')
        decoded = unquote(candidate)
        if decoded == candidate:
            break
        candidate = decoded
    else:
        return json.dumps('[redacted]')
    cleaned = clean_text(value, token, limit=MAX_REVIEW_TEXT + 1)
    if len(cleaned) > MAX_REVIEW_TEXT:
        cleaned = cleaned[:MAX_REVIEW_TEXT] + '... [truncated; see model page]'
    return json.dumps(cleaned, ensure_ascii=False)


def review_list(value, token, *, empty):
    if value is None:
        return 'not provided'
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return 'unavailable (unexpected format)'
    if not value:
        return empty
    shown = ', '.join(review_string(item, token) for item in value[:MAX_REVIEW_ENTRIES])
    if len(value) > MAX_REVIEW_ENTRIES:
        shown += ', [... %d more; see model page]' % (len(value) - MAX_REVIEW_ENTRIES)
    return shown


def review_permission(value):
    if value is None:
        return 'not provided'
    if type(value) is not bool:
        return 'unavailable (unexpected format)'
    return 'yes' if value else 'no'


def print_review_information(model, version, token):
    words = review_list(version.get('trainedWords'), token, empty='none listed')
    commercial = model.get('allowCommercialUse')
    if isinstance(commercial, str):
        commercial_text = review_string(commercial, token)
    elif isinstance(commercial, list):
        commercial_text = review_list(commercial, token, empty='')
        if commercial_text != 'unavailable (unexpected format)':
            commercial_text = '[' + commercial_text + ']'
    else:
        commercial_text = 'not provided' if commercial is None else 'unavailable (unexpected format)'
    print('Trigger words (selected version): ' + words)
    print('Usage permissions (Civitai API; check model page and base-model terms):')
    print('  Use without credit: ' + review_permission(model.get('allowNoCredit')))
    print('  Commercial use (API values): ' + commercial_text)
    # A scalar may be a historical cumulative value, not a modern set of grants.
    # Explain known labels only when the API returned an array of strings.
    if isinstance(commercial, list) and all(isinstance(item, str) for item in commercial):
        known = []
        for item in commercial[:MAX_REVIEW_ENTRIES]:
            if (item in COMMERCIAL_LABELS and item not in known and
                    review_string(item, token) != '"[redacted]"'):
                known.append(item)
        if known:
            print('  Listed commercial labels: ' + '; '.join(
                '%s = %s' % (item, COMMERCIAL_LABELS[item]) for item in known))
    print('  Share merges (API setting): ' + review_permission(model.get('allowDerivatives')))
    print('  Different merge permissions (raw API setting; only if merges can be shared): ' +
          review_permission(model.get('allowDifferentLicense')))


def print_model_review(client, model, version, token):
    review = 'Model: %s | Type: %s | Version: %s | Base: %s' % (
        clean_text(model.get('name'), token), clean_text(model.get('type'), token),
        clean_text(version.get('name'), token), clean_text(version.get('baseModel'), token))
    if getattr(client, 'nsfw', False):
        review += ' | ' + nsfw_marker()
    print(review)
    print_review_information(model, version, token)


def resolve_selection(client, model_id, version_id, token, *, display_review=True):
    model = None
    if model_id and not version_id:
        model = api_json(client, 'models/%d' % model_id)
        if positive_id(model.get('id')) != model_id:
            raise SafeError('Model identity mismatch.')
        versions = model.get('modelVersions')
        choice = choose(versions, 'Available versions:', lambda x: '%s (ID %s; base %s)' % (
            clean_text(x.get('name'), token), clean_text(x.get('id'), token), clean_text(x.get('baseModel'), token)) if isinstance(x, dict) else 'invalid', default=1)
        if not isinstance(choice, dict):
            raise SafeError('Invalid version metadata.')
        version_id = positive_id(choice.get('id'))
    version = api_json(client, 'model-versions/%d' % version_id)
    if positive_id(version.get('id')) != version_id:
        raise SafeError('Version identity mismatch.')
    actual_model_id = positive_id(version.get('modelId'))
    if model_id and actual_model_id != model_id:
        raise SafeError('The selected version does not belong to this model.')
    if model is None:
        model = api_json(client, 'models/%d' % actual_model_id)
    if positive_id(model.get('id')) != actual_model_id:
        raise SafeError('Model identity mismatch.')
    if display_review:
        print_model_review(client, model, version, token)
    def describe(f):
        if not isinstance(f, dict):
            return 'invalid file'
        md = f.get('metadata') if isinstance(f.get('metadata'), dict) else {}
        return 'ID %s | %s | type %s | format %s | precision %s | size %s KB (estimate)' % (
            clean_text(f.get('id'), token), clean_text(f.get('name'), token),
            clean_text(f.get('type'), token), clean_text(md.get('format'), token),
            clean_text(md.get('fp'), token), clean_text(f.get('sizeKB'), token))
    file = choose(version.get('files'), 'Available files:', describe)
    if not isinstance(file, dict):
        raise SafeError('Invalid file metadata.')
    positive_id(file.get('id'))
    filename_ok(file.get('name'), token)
    reject_archive(file)
    selected_download_url(client, file.get('downloadUrl'), token)
    expected_hash(file)
    return model, version, file


def expected_hash(file):
    hashes = file.get('hashes')
    if hashes is None:
        return None
    if not isinstance(hashes, dict):
        raise SafeError('Invalid published hash metadata.')
    matches = [v for k, v in hashes.items() if isinstance(k, str) and k.lower() == 'sha256']
    if not matches:
        return None
    if len(matches) != 1 or not isinstance(matches[0], str) or not re.fullmatch(r'[a-fA-F0-9]{64}', matches[0]):
        raise SafeError('Invalid published SHA256.')
    return matches[0].lower()


def safe_dir(path, create_last=False):
    # Walk component by component with O_NOFOLLOW; no path-component symlinks.
    path = os.path.abspath(os.path.expanduser(str(path)))
    parts = [p for p in path.split('/') if p]
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for index, part in enumerate(parts):
            if create_last and index == len(parts) - 1:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            newfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = newfd
        st = os.fstat(fd)
        if st.st_uid != os.geteuid() or st.st_mode & 0o022:
            raise SafeError('Directory must be owned by you and not writable by others.')
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_regular(dirfd, name, flags, mode=0o600):
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, mode, dir_fd=dirfd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1 or st.st_mode & 0o077:
            raise SafeError('A local state file has unsafe ownership, links, or permissions.')
        return fd
    except BaseException:
        os.close(fd)
        raise


_fallback_notice_shown = False
_storage_session = contextvars.ContextVar('civitai_storage_session', default=None)


def notice_fallback():
    global _fallback_notice_shown
    session = _storage_session.get()
    shown = session.get('notice_shown', False) if session is not None else _fallback_notice_shown
    if not shown:
        print('Using ~/.civitai-safe for private local settings; ~/.config/civitai-safe is not used.',
              file=sys.stderr)
        if session is not None:
            session['notice_shown'] = True
        else:
            _fallback_notice_shown = True


def open_private_state_dir(parentfd, name, create):
    """Open a private direct child of an already-checked directory."""
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parentfd)
        except FileExistsError:
            pass
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parentfd)
    except FileNotFoundError:
        if create:
            raise
        return None
    try:
        st = os.fstat(fd)
        if st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise SafeError('Private settings directory must be owned by you and private (0700).')
        return fd
    except BaseException:
        os.close(fd)
        raise


def token_dir(create=False):
    """Select one private state directory without changing other permissions."""
    home_path = os.path.abspath(str(Path.home()))
    homefd = safe_dir(home_path)
    configfd = None
    session = _storage_session.get()
    try:
        home_info = os.fstat(homefd)
        home_identity = (home_path, home_info.st_dev, home_info.st_ino)
        if session is not None:
            previous_home = session.setdefault('home', home_identity)
            if previous_home != home_identity:
                raise SafeError('Home directory changed during this run.')
        pinned = session.get('backend') if session is not None else None
        def check_home():
            current = os.fstat(homefd)
            if current.st_uid != os.geteuid() or current.st_mode & 0o022:
                raise SafeError('Home directory became unsafe during this run.')
            other = safe_dir(home_path)
            try:
                reopened = os.fstat(other)
                if (current.st_dev, current.st_ino) != (reopened.st_dev, reopened.st_ino):
                    raise SafeError('Home directory changed during this run.')
            finally:
                os.close(other)

        def check_config(parentfd):
            now = os.fstat(parentfd)
            actual = os.stat('.config', dir_fd=homefd, follow_symlinks=False)
            if (now.st_uid != os.geteuid() or now.st_mode & 0o022 or
                    (now.st_dev, now.st_ino) != (actual.st_dev, actual.st_ino)):
                raise SafeError('Configuration directory changed or became unsafe during this run.')

        def select(backend, parentfd, name):
            if session is not None:
                session['backend'] = backend
            check_home()
            if backend == 'config':
                check_config(parentfd)
            statefd = open_private_state_dir(parentfd, name, create)
            try:
                if session is not None:
                    previous = session.get('state_identity')
                    if statefd is None:
                        if previous is not None:
                            raise SafeError('Private settings directory disappeared during this run.')
                    else:
                        info = os.fstat(statefd)
                        identity = (info.st_dev, info.st_ino)
                        if previous is not None and previous != identity:
                            raise SafeError('Private settings directory changed during this run.')
                        session['state_identity'] = identity
                if statefd is not None:
                    current = os.fstat(statefd)
                    actual = os.stat(name, dir_fd=parentfd, follow_symlinks=False)
                    if (not stat.S_ISDIR(actual.st_mode) or current.st_uid != os.geteuid() or
                            current.st_mode & 0o077 or
                            (current.st_dev, current.st_ino) != (actual.st_dev, actual.st_ino)):
                        raise SafeError('Private settings directory changed or became unsafe during this run.')
                if backend == 'config':
                    check_config(parentfd)
                check_home()
                return statefd
            except BaseException:
                if statefd is not None:
                    os.close(statefd)
                raise

        # Once created, the fallback stays selected even if .config is repaired.
        # This avoids silently switching back to older token/preference data.
        if pinned == 'fallback' or (pinned is None and exists_at(homefd, '.civitai-safe')):
            notice_fallback()
            return select('fallback', homefd, '.civitai-safe')
        if pinned == 'config' and exists_at(homefd, '.civitai-safe'):
            raise SafeError('A fallback settings directory appeared during this run; restart before saving settings.')
        try:
            if create:
                try:
                    os.mkdir('.config', 0o700, dir_fd=homefd)
                except FileExistsError:
                    pass
            configfd = os.open('.config', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                               dir_fd=homefd)
        except FileNotFoundError:
            if create:
                raise
            check_home()
            if session is not None:
                if session.get('config_identity') is not None:
                    raise SafeError('Configuration directory disappeared during this run.')
                session['backend'] = 'config'
            return None
        info = os.fstat(configfd)
        if info.st_uid != os.geteuid():
            raise SafeError('Configuration directory must be owned by you.')
        config_identity = (info.st_dev, info.st_ino)
        if session is not None and pinned == 'config':
            previous = session.setdefault('config_identity', config_identity)
            if previous != config_identity:
                raise SafeError('Configuration directory changed during this run.')
        if info.st_mode & 0o022:
            if pinned == 'config':
                raise SafeError('Configuration directory became unsafe during this run.')
            notice_fallback()
            return select('fallback', homefd, '.civitai-safe')
        if session is not None:
            session['config_identity'] = config_identity
        return select('config', configfd, 'civitai-safe')
    finally:
        if configfd is not None:
            os.close(configfd)
        os.close(homefd)


def read_saved_token():
    dfd = token_dir(False)
    if dfd is None:
        return None
    try:
        try:
            fd = open_regular(dfd, 'token', os.O_RDONLY)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, 'rb') as f:
            value = f.read(4097)
        if len(value) > 4096:
            raise SafeError('Saved token is invalid.')
        try:
            return validate_token(value.decode('utf-8').strip())
        except UnicodeError:
            raise SafeError('Saved token is invalid.') from None
    finally:
        os.close(dfd)


def validate_token(token):
    if not isinstance(token, str) or not 8 <= len(token) <= 4096 or not token.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in token):
        raise SafeError('Token is invalid or empty.')
    return token


def save_token(token):
    validate_token(token)
    dfd = token_dir(True)
    try:
        # Never overwrite an existing token, including a symlink.
        fd = open_regular(dfd, 'token', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, 'wb') as f:
            f.write((token + '\n').encode())
            f.flush()
            os.fsync(f.fileno())
    finally:
        os.close(dfd)


def ask_yes_no(question, default=False):
    """Ask until yes or no; Enter selects the displayed default."""
    prompt = '%s [%s]: ' % (question, 'Y/n' if default else 'y/N')
    while True:
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            raise InputCancelled('Input ended; cancelled.') from None
        if not answer:
            return default
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False
        print('Please enter yes or no.')


def obtain_token():
    saved = read_saved_token()
    if saved and ask_yes_no('Use the existing locally stored plaintext token?', default=False):
        return saved
    with warnings.catch_warnings():
        warnings.simplefilter('error', getpass.GetPassWarning)
        try:
            token = validate_token(getpass.getpass('Civitai API token (hidden, memory only by default): ').strip())
        except getpass.GetPassWarning:
            raise SafeError('A hidden terminal token prompt is unavailable.') from None
        except EOFError:
            raise InputCancelled('Input ended; cancelled.') from None
    if saved:
        print('The existing token file is unchanged; this token is memory only.')
    elif ask_yes_no('Store this token as user-only plaintext for later use?', default=False):
        print('Warning: the token is stored as plaintext on this computer.')
        save_token(token)
    return token


def select_nsfw_mode(explicit):
    # Flags are session-only. The interactive answer becomes the local default.
    if explicit is not None:
        return explicit
    can_save = True
    try:
        saved = nsfw_preferences.read_preference(token_dir, open_regular)
    except (OSError, SafeError, nsfw_preferences.PreferenceError):
        saved = False
        can_save = False
        print('Could not safely read the local mode preference; using an off default for this run.', file=sys.stderr)
    selected = ask_yes_no('Enable NSFW mode?', default=saved)
    if can_save:
        try:
            nsfw_preferences.write_preference(selected, token_dir, open_regular, same_inode)
        except (OSError, SafeError, nsfw_preferences.PreferenceError):
            print('Could not safely save the mode preference; using this choice for this run.', file=sys.stderr)
    return selected


def exists_at(dirfd, name):
    try:
        os.stat(name, dir_fd=dirfd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def same_inode(fd, dirfd, name):
    try:
        actual = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    opened = os.fstat(fd)
    return (stat.S_ISREG(actual.st_mode) and
            (actual.st_dev, actual.st_ino) == (opened.st_dev, opened.st_ino))


def write_state(dirfd, name, oldfd, state, token):
    """Atomically replace our sidecar; leave the old checkpoint on write failure."""
    payload = json.dumps(state, sort_keys=True, separators=(',', ':')).encode('ascii')
    if len(payload) > 16384:
        raise SafeError('Partial metadata is too large.')
    if contains_token_or_unbounded_encoding(payload.decode('ascii'), token):
        raise SafeError('Partial metadata contains a token or excessive nested encoding.')
    temp = '.civitai-meta-' + secrets.token_hex(16) + '.tmp'
    fd = open_regular(dirfd, temp, os.O_RDWR | os.O_CREAT | os.O_EXCL)
    try:
        view = memoryview(payload)
        while view:
            n = os.write(fd, view)
            if not n:
                raise OSError('Short state write')
            view = view[n:]
        os.fsync(fd)
        if not same_inode(oldfd, dirfd, name) or os.fstat(oldfd).st_nlink != 1:
            raise SafeError('Partial metadata changed during download.')
        if not same_inode(fd, dirfd, temp) or os.fstat(fd).st_nlink != 1:
            raise SafeError('Temporary metadata changed during download.')
        os.replace(temp, name, src_dir_fd=dirfd, dst_dir_fd=dirfd)
        if not same_inode(fd, dirfd, name) or os.fstat(fd).st_nlink != 1:
            raise SafeError('Partial metadata changed during download.')
        os.fsync(dirfd)
    except BaseException:
        if same_inode(fd, dirfd, temp):
            os.unlink(temp, dir_fd=dirfd)
        os.close(fd)
        raise
    os.close(oldfd)
    return fd


def read_state(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    data = os.read(fd, 16385)
    if len(data) > 16384:
        raise SafeError('Partial metadata is invalid.')
    try:
        state = json.loads(data)
    except (ValueError, UnicodeError, RecursionError):
        raise SafeError('Partial metadata is invalid.') from None
    if not isinstance(state, dict):
        raise SafeError('Partial metadata is invalid.')
    return state


def hash_fd(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    count = 0
    while True:
        chunk = os.read(fd, CHUNK)
        if not chunk:
            break
        digest.update(chunk)
        count += len(chunk)
    return digest, count


def check_archive_fd(fd):
    if archive_magic(os.pread(fd, 512, 0)):
        raise SafeError('Archive content is not supported; partial retained.')


def strong_etag(value):
    # RFC 9110 strong entity-tag; reject weak and unquoted validators.
    return isinstance(value, str) and bool(re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]*"', value))


def safe_etag(value, token):
    if not strong_etag(value):
        return False
    return not contains_token_or_unbounded_encoding(value, token)


def available_bytes(fd):
    v = os.fstatvfs(fd)
    return v.f_bavail * v.f_frsize


def room_check(dirfd, additional):
    if available_bytes(dirfd) < additional + HEADROOM:
        raise SafeError('Insufficient disk space with the required 256 MiB reserve.')


def lock_destination(dirfd):
    """Lock a separately opened directory description for this transfer."""
    try:
        lockfd = os.open('.', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                         dir_fd=dirfd)
    except OSError:
        raise SafeError('Cannot open the destination for locking; transfer refused.') from None
    try:
        def validate():
            original, opened = os.fstat(dirfd), os.fstat(lockfd)
            if ((original.st_dev, original.st_ino) != (opened.st_dev, opened.st_ino) or
                    not stat.S_ISDIR(opened.st_mode) or opened.st_uid != os.geteuid() or
                    opened.st_mode & 0o022):
                raise SafeError('Destination changed or is unsafe; transfer refused.')
        validate()
        try:
            fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SafeError('Another download owns the destination lock.') from None
        except OSError:
            raise SafeError('Cannot lock the destination filesystem; transfer refused.') from None
        validate()
        return lockfd
    except BaseException:
        try:
            os.close(lockfd)
        except OSError:
            raise CleanupError('Could not close the destination lock; queue stopped.') from None
        raise


def download(client, dirfd, version_id, file):
    if tqdm is None:
        raise SafeError('tqdm is not installed; see the README for setup.')
    name = filename_ok(file.get('name'), client.token)
    reject_archive(file)
    file_id = positive_id(file.get('id'))
    version_id = positive_id(version_id)
    url = selected_download_url(client, file.get('downloadUrl'), client.token)
    expected = expected_hash(file)
    part, meta = name + '.part', name + '.part.meta'
    identity = {'version_id': version_id, 'file_id': file_id, 'filename': name,
                'expected_sha256': expected, 'url_sha256': hashlib.sha256(url.encode('utf-8')).hexdigest()}
    lock = pfd = mfd = None
    response = None
    try:
        lock = lock_destination(dirfd)
        if exists_at(dirfd, name):
            raise AlreadyExists('Destination already exists; refusing to overwrite.')
        has_part, has_meta = exists_at(dirfd, part), exists_at(dirfd, meta)
        if has_part != has_meta:
            raise SafeError('Partial and sidecar do not match; manual inspection is required.')
        if not has_part:
            pfd = open_regular(dirfd, part, os.O_RDWR | os.O_CREAT | os.O_EXCL)
            mfd = open_regular(dirfd, meta, os.O_RDWR | os.O_CREAT | os.O_EXCL)
            digest = hashlib.sha256()
            offset = 0
            state = {'identity': identity, 'offset': 0, 'prefix_sha256': digest.hexdigest(),
                     'etag': None, 'total': None, 'final_url_sha256': None}
            mfd = write_state(dirfd, meta, mfd, state, client.token)
        else:
            pfd = open_regular(dirfd, part, os.O_RDWR)
            mfd = open_regular(dirfd, meta, os.O_RDWR)
            state = read_state(mfd)
            if state.get('identity') != identity:
                raise SafeError('Partial file identity differs; resume refused.')
            digest, offset = hash_fd(pfd)
            if type(state.get('offset')) is not int or state['offset'] != offset or state.get('prefix_sha256') != digest.hexdigest():
                raise SafeError('Partial data or metadata changed; resume refused.')
        check_archive_fd(pfd)
        total = state.get('total')
        if total is not None and (type(total) is not int or total < 0 or offset > total):
            raise SafeError('Partial total is invalid; resume refused.')

        # A complete checkpoint requires an independent published digest. Never
        # request bytes=total- or trust length alone after an interruption.
        complete = has_part and total is not None and offset == total
        if complete:
            if not expected:
                raise SafeError('Partial is already complete but has no published SHA256; manual inspection is required.')
            if digest.hexdigest() != expected:
                raise SafeError('SHA256 mismatch; partial retained and not promoted.')
        else:
            if offset:
                if not safe_etag(state.get('etag'), client.token):
                    raise SafeError('Partial has no strong ETag; safe resume is unavailable.')
                if not isinstance(state.get('final_url_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', state['final_url_sha256']):
                    raise SafeError('Partial has no final resource fingerprint; resume refused.')
                headers = {'Range': 'bytes=%d-' % offset, 'If-Range': state['etag']}
            else:
                headers = {}
            response = client.open(url, headers)
            # Test transports must explicitly expose this fingerprint too; never
            # infer it from the initial URL, since redirects may have occurred.
            final_hash = getattr(response, 'final_url_sha256', None)
            if not isinstance(final_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', final_hash):
                raise SafeError('Final resource fingerprint is unavailable; transfer refused.')
            check_encoding(response)
            length = content_length(response)
            etag = response.getheader('ETag')
            if offset:
                if response.status != 206:
                    raise SafeError('Server did not honor the validated resume request.')
                if not safe_etag(etag, client.token) or etag != state['etag']:
                    raise SafeError('Server validator changed; resume refused.')
                match = re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)', response.getheader('Content-Range') or '')
                if not match:
                    raise SafeError('Invalid resume Content-Range.')
                start, end, total = map(int, match.groups())
                if start != offset or end != total - 1 or total <= offset or (state.get('total') is not None and state['total'] != total):
                    raise SafeError('Resume range or total does not match the partial.')
                if length is not None and length != end - start + 1:
                    raise SafeError('Resume response length disagrees with its range.')
                expected_transfer = end - start + 1
                changed_state = state.get('total') is None
                state['total'] = total
                if final_hash != state['final_url_sha256']:
                    if not expected:
                        raise SafeError('Final resource changed and no published SHA256 is available; resume refused.')
                    # Signed URLs may rotate. The full published digest remains
                    # mandatory before promotion when a fingerprint changes.
                    print('Resource fingerprint changed; the complete published SHA256 must match before saving.')
                    state['final_url_sha256'] = final_hash
                    changed_state = True
                if changed_state:
                    mfd = write_state(dirfd, meta, mfd, state, client.token)
            else:
                if response.status != 200:
                    raise SafeError('Download request failed (HTTP status %d).' % response.status)
                if response.getheader('Content-Range') is not None:
                    raise SafeError('Unexpected partial response.')
                total, expected_transfer = length, length
                state['etag'] = etag if safe_etag(etag, client.token) else None
                state['total'] = total
                state['final_url_sha256'] = final_hash
                mfd = write_state(dirfd, meta, mfd, state, client.token)
                if length is None and expected is None:
                    raise SafeError('No response length or published SHA256; completion cannot be verified.')
            if expected_transfer is not None:
                room_check(dirfd, expected_transfer)
            else:
                room_check(dirfd, 0)
            os.lseek(pfd, offset, os.SEEK_SET)
            received = 0
            print('Downloading%s: %s' % (' (resuming)' if offset else '',
                                       clean_text(name, client.token, 220)), flush=True)
            # The bar tracks transferred bytes, not the subsequent verification.
            # Keep occasional plain text updates when stderr is not a terminal.
            interactive = sys.stderr.isatty()
            last_progress = time.monotonic()
            with tqdm(total=total, initial=offset, desc=clean_text(name, client.token, 220),
                      unit='B', unit_scale=True, unit_divisor=1024,
                      dynamic_ncols=True, disable=not interactive) as progress:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    if expected_transfer is not None and received + len(block) > expected_transfer:
                        raise SafeError('Download response exceeded the declared length.')
                    room_check(dirfd, len(block))
                    view = memoryview(block)
                    while view:
                        n = os.write(pfd, view)
                        if not n:
                            raise OSError('Short write')
                        view = view[n:]
                    received += len(block)
                    digest.update(block)
                    # A crash before the atomic checkpoint results in a safe refusal.
                    os.fsync(pfd)
                    state.update(offset=offset + received, prefix_sha256=digest.hexdigest())
                    mfd = write_state(dirfd, meta, mfd, state, client.token)
                    check_archive_fd(pfd)
                    progress.update(len(block))
                    if not interactive:
                        now = time.monotonic()
                        if now - last_progress >= 5:
                            done_mib = (offset + received) / (1024 ** 2)
                            if total is None:
                                print('Downloaded %.1f MiB...' % done_mib, flush=True)
                            else:
                                print('Downloaded %.1f / %.1f MiB...' % (done_mib, total / (1024 ** 2)), flush=True)
                            last_progress = now
            if expected_transfer is not None and received != expected_transfer:
                raise SafeError('Download was shorter than the declared response length.')
            if total is not None and offset + received != total:
                raise SafeError('Download length does not match the total.')

        # Re-read the open file, rather than relying solely on the rolling hash.
        print('Verifying downloaded file...', flush=True)
        check_archive_fd(pfd)
        verified, size = hash_fd(pfd)
        if size == 0:
            raise SafeError('The downloaded file is empty; it will not be saved as a model.')
        if size != state['offset'] or verified.hexdigest() != state['prefix_sha256']:
            raise SafeError('Partial data or metadata changed; promotion refused.')
        if total is not None and size != total:
            raise SafeError('Download length does not match the total.')
        if expected and verified.hexdigest() != expected:
            raise SafeError('SHA256 mismatch; partial retained and not promoted.')
        if not expected:
            print('Warning: no published SHA256; this file is not hash-verified.')
        if not same_inode(pfd, dirfd, part) or os.fstat(pfd).st_nlink != 1:
            raise SafeError('Partial file changed during download.')
        try:
            # Linux procfs resolves directly to the already-open inode. Never
            # fall back to linking the mutable partial pathname.
            os.link('/proc/self/fd/%d' % pfd, name, dst_dir_fd=dirfd, follow_symlinks=True)
        except FileExistsError:
            raise SafeError('Destination appeared during download; refusing to overwrite; partial retained.') from None
        except OSError:
            raise SafeError('Secure descriptor-based promotion is unavailable; partial retained.') from None
        if not same_inode(pfd, dirfd, name):
            raise SafeError('Final file identity could not be verified; manual inspection is required.')
        os.fsync(dirfd)
        # Avoid unlinking a replacement when a local actor has changed a name.
        if not same_inode(pfd, dirfd, part) or not same_inode(mfd, dirfd, meta):
            raise SafeError('Local state changed during promotion; manual inspection is required.')
        os.unlink(part, dir_fd=dirfd)
        os.unlink(meta, dir_fd=dirfd)
        os.fsync(dirfd)
        if not same_inode(pfd, dirfd, name):
            raise SafeError('Final file identity could not be verified; manual inspection is required.')
        print('Saved: %s%s' % (clean_text(name, client.token, 220),
                              ' (SHA256 verified)' if expected else ' (no SHA256 verification)'))
    finally:
        cleanup_failed = False
        try:
            try:
                if response is not None:
                    response.close()
            except Exception:
                cleanup_failed = True
        finally:
            for fd in (pfd, mfd, lock):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        cleanup_failed = True
            if cleanup_failed:
                raise CleanupError('Could not close a transfer resource; queue stopped. Inspect local files.') from None


def normalized_input_path(value):
    if not isinstance(value, str) or not value:
        raise SafeError('An existing path is required.')
    expanded = os.path.expanduser(value)
    if '..' in expanded.split('/'):
        raise SafeError('Path cannot contain .. segments; enter an explicit path.')
    return os.path.abspath(expanded)


def ask_existing_directory(prompt):
    try:
        value = input(prompt).strip()
    except EOFError:
        raise InputCancelled('Input ended; cancelled.') from None
    if not value:
        raise InputCancelled('No directory selected; cancelled.')
    return normalized_input_path(value)


def select_models_root(token):
    # Discovery is deliberately bounded and cannot see runtime overrides.
    roots = discover_model_roots()
    print('Only common ComfyUI locations are checked; runtime overrides may differ.')
    if not roots:
        print('No standard ComfyUI model directory found in those locations.')
        return ask_existing_directory('Enter an existing model root: ')
    manual = 'Enter a different existing model root'
    options = list(roots) + [manual]
    selected = choose(options, 'Possible ComfyUI model roots:',
                      lambda x: clean_text(x, token, 4096), default=1 if len(roots) == 1 else None)
    if selected == manual:
        return ask_existing_directory('Enter an existing model root: ')
    return str(selected)


def open_exact_destination(path, token):
    path = normalized_input_path(path)
    try:
        return safe_dir(path), path
    except FileNotFoundError:
        raise SafeError('Destination does not exist: %s' % clean_text(path, token, 4096)) from None


def open_destination(models_dir, category, token):
    """Open the selected directory without following symlinks."""
    if category is None:
        return open_exact_destination(ask_existing_directory('Enter an existing destination directory: '), token)
    if category not in MODEL_CATEGORIES:
        raise SafeError('Unknown destination category.')
    root = normalized_input_path(models_dir)
    try:
        basefd = safe_dir(root)
    except FileNotFoundError:
        raise SafeError('Model root does not exist: %s' % clean_text(root, token, 4096)) from None
    try:
        try:
            os.mkdir(category, 0o700, dir_fd=basefd)
        except FileExistsError:
            pass
        destfd = os.open(category, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=basefd)
    finally:
        os.close(basefd)
    try:
        st = os.fstat(destfd)
        if st.st_uid != os.geteuid() or st.st_mode & 0o022:
            raise SafeError('Destination directory must be owned by you and not writable by others.')
        return destfd, os.path.join(root, category)
    except BaseException:
        os.close(destfd)
        raise


def configured_path_sources(models_dir, comfy_dir, extra_configs):
    """Find a standard config and any explicitly named configs, without executing them."""
    root = normalized_input_path(models_dir)
    if comfy_dir is not None:
        install = normalized_input_path(comfy_dir)
        if not (Path(install, 'main.py').is_file() and Path(install, 'folder_paths.py').is_file()):
            raise SafeError('The ComfyUI directory does not contain the expected installation files.')
    elif os.path.basename(root) == 'models':
        candidate = os.path.dirname(root)
        install = candidate if (Path(candidate, 'main.py').is_file() and
                                Path(candidate, 'folder_paths.py').is_file()) else None
    else:
        install = None
    sources = {}
    if install is not None:
        sources[os.path.join(install, 'extra_model_paths.yaml')] = False
    for path in extra_configs:
        path = normalized_input_path(path)
        sources[path] = True
    return list(sources.items())


def check_other_known_paths(root, category, configured, selected, filename, token):
    """Skip an exact-name collision in other accessible known category paths."""
    if filename is None:
        return
    filename = filename_ok(filename, token)
    canonical = comfy_extra_paths.ALIASES.get(category, category)
    siblings = {
        'text_encoders': ('text_encoders', 'clip'),
        'diffusion_models': ('diffusion_models', 'unet'),
        'controlnet': ('controlnet', 't2i_adapter'),
    }.get(canonical, (category,))
    candidates = [os.path.join(root, part) for part in siblings] + list(configured)
    seen = {selected}
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        try:
            fd = safe_dir(path)
        except (OSError, SafeError):
            continue
        try:
            if exists_at(fd, filename):
                raise AlreadyExists('Filename already exists in another known model path; skipped: %s' %
                                    clean_text(path, token, 4096))
        finally:
            os.close(fd)


def load_configured_category_paths(category, sources, token):
    """Load and validate paths again without prompting or creating directories."""
    canonical = comfy_extra_paths.ALIASES.get(category, category)
    configured = []
    for path, required in sources:
        try:
            data = comfy_extra_paths.load_extra_model_paths(path)
        except FileNotFoundError:
            if required:
                raise SafeError('A specified extra model-path configuration was not found.') from None
            continue
        except comfy_extra_paths.ConfigError as exc:
            raise SafeError('Cannot read extra model paths: %s' % str(exc)) from None
        except OSError:
            raise SafeError('Cannot safely read an extra model-path configuration.') from None
        configured.extend(data.get(canonical, []))
    unique = {}
    for path, preferred in configured:
        if contains_token_or_unbounded_encoding(path, token):
            raise SafeError('A configured path contains sensitive token content; refusing it.')
        unique[path] = unique.get(path, False) or preferred
    return unique


def open_configured_destination(models_dir, category, sources, token, filename=None):
    """Offer configured paths, then reopen the chosen path with safety checks."""
    unique = load_configured_category_paths(category, sources, token)
    root = normalized_input_path(models_dir)
    standard = os.path.join(root, category)
    valid, rejected = [], []
    for path, preferred in unique.items():
        if path == standard:
            continue
        try:
            fd = safe_dir(path)
        except (OSError, SafeError):
            rejected.append(path)
        else:
            os.close(fd)
            valid.append((path, preferred))
    if not valid and not rejected:
        check_other_known_paths(root, category, unique, standard, filename, token)
        return open_destination(models_dir, category, token)
    print('Configured ComfyUI paths found for %s; choose where to save.' % category)
    for path in rejected:
        print('  Unavailable (missing, unsafe permissions or symlink): %s' % clean_text(path, token, 4096))
    options = [('standard', standard, False)]
    options.extend(('configured', path, preferred) for path, preferred in valid)
    options.append(('manual', '', False))
    def describe(item):
        kind, path, preferred = item
        if kind == 'manual':
            return 'Enter another existing destination directory'
        label = 'standard' if kind == 'standard' else ('configured, marked default' if preferred else 'configured')
        return '%s (%s)' % (clean_text(path, token, 4096), label)
    selected = choose(options, 'Destination paths:', describe)
    if selected[0] == 'manual':
        path = ask_existing_directory('Enter an existing destination directory: ')
        check_other_known_paths(root, category, unique, path, filename, token)
        return open_exact_destination(path, token)
    check_other_known_paths(root, category, unique, selected[1], filename, token)
    if selected[0] == 'standard':
        return open_destination(models_dir, category, token)
    return open_exact_destination(selected[1], token)


def parse_queue_input(text):
    """Split one CSV-style line; require quotes when commas make a URL ambiguous."""
    if len(text) > MAX_QUEUE_TEXT:
        raise SafeError('Queue input is too long.')
    entries, quoted = [], []
    pos = 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        is_quoted = pos < len(text) and text[pos] == '"'
        if is_quoted:
            pos += 1
            start = pos
            while pos < len(text) and text[pos] != '"':
                pos += 1
            if pos == len(text):
                raise SafeError('Invalid queue input; close the quoted entry.')
            entry = text[start:pos].strip()
            pos += 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] != ',':
                raise SafeError('Invalid queue input after a quoted entry.')
        else:
            start = pos
            while pos < len(text) and text[pos] != ',':
                if text[pos] == '"':
                    raise SafeError('Invalid queue input; quote the whole entry.')
                pos += 1
            entry = text[start:pos].strip()
        if not entry:
            raise SafeError('Enter one or more links or IDs without empty entries.')
        entries.append(entry)
        quoted.append(is_quoted)
        if len(entries) > MAX_QUEUE_ITEMS:
            raise SafeError('A queue can contain at most %d entries.' % MAX_QUEUE_ITEMS)
        if pos == len(text):
            break
        pos += 1
    # A URL followed by unquoted fields may itself include their commas. Reject
    # any such ambiguous interpretation rather than silently changing the link.
    for i, entry in enumerate(entries):
        if quoted[i] or not entry.lower().startswith(('https://', 'http://')):
            continue
        candidate = entry
        for j in range(i + 1, len(entries)):
            if quoted[j]:
                break
            candidate += ',' + entries[j]
            try:
                parse_model_input(candidate)
            except SafeError:
                continue
            raise SafeError('Ambiguous commas: quote the URL before or containing them.')
    return entries


def report_error(exc, token):
    # Only SafeError has intentionally useful messages. Never print arbitrary
    # OS, HTTP, or library exception strings, which can include secrets/URLs.
    if isinstance(exc, SafeError):
        return clean_text(str(exc), token, 500)
    return 'Operation failed; check access, network, disk space, and local state.'


def check_destination_again(entry, args, token):
    """Ensure the reviewed pathname still identifies the safe open directory."""
    fd = entry['fd']
    original = os.fstat(fd)
    if original.st_uid != os.geteuid() or original.st_mode & 0o022:
        raise SafeError('Destination directory permissions changed; transfer refused.')
    try:
        fresh = safe_dir(entry['path'])
    except (OSError, SafeError):
        raise SafeError('Destination directory changed or is unsafe; transfer refused.') from None
    try:
        current = os.fstat(fresh)
        if (original.st_dev, original.st_ino) != (current.st_dev, current.st_ino):
            raise SafeError('Destination directory changed since review; transfer refused.')
    finally:
        os.close(fresh)
    if entry['category'] is not None:
        root = entry['root']
        try:
            rootfd = safe_dir(root)
        except (OSError, SafeError):
            raise SafeError('Model root changed or is unsafe; transfer refused.') from None
        os.close(rootfd)
        sources = configured_path_sources(root, args.comfy_dir, args.extra_model_paths_config)
        if args.ignore_extra_paths:
            sources = []
        configured = load_configured_category_paths(entry['category'], sources, token)
        check_other_known_paths(root, entry['category'], configured, entry['path'], entry['file']['name'], token)
    if exists_at(fd, entry['file']['name']):
        raise AlreadyExists('Destination already exists; skipped without overwriting.')


def queue_names(name):
    return {name, name + '.part', name + '.part.meta', name + '.part.lock'}


def prepare_queue(entries, client, args, token, queue):
    """Gather choices and hold selected directories until the run ends."""
    reserved = []
    selected_root = None
    queue.extend({'index': index, 'status': 'not attempted'} for index in range(1, len(entries) + 1))
    for item, raw in zip(queue, entries):
        index = item['index']
        item['status'] = 'preparing'
        fd = None
        print('\nPreparing item %d of %d:' % (index, len(entries)))
        try:
            model_id, version_id = parse_model_input(raw)
            model, version, file = resolve_selection(client, model_id, version_id, token, display_review=False)
            item.update(model=model, version=version, file=file)
            manual = 'Enter another existing destination directory'
            options = list(MODEL_CATEGORIES) + [manual]
            suggestion = suggest_category(model, file)
            default = options.index(suggestion) + 1 if suggestion in options else None
            if default is None:
                print('File type is unclear; choose a destination explicitly.')
            selected = choose(options, 'Destination:', lambda x: x, default=default)
            category = None if selected == manual else selected
            root = None
            if category is None:
                fd, path = open_destination(None, None, token)
            else:
                if args.models_dir is not None:
                    root = args.models_dir
                elif args.comfy_dir is not None:
                    root = os.path.join(normalized_input_path(args.comfy_dir), 'models')
                else:
                    root = selected_root if selected_root is not None else select_models_root(token)
                root = normalized_input_path(root)
                sources = configured_path_sources(root, args.comfy_dir, args.extra_model_paths_config)
                if args.ignore_extra_paths:
                    sources = []
                fd, path = open_configured_destination(root, category, sources, token, file['name'])
                selected_root = root
            item.update(path=path, category=category, root=root)
            if exists_at(fd, file['name']):
                raise AlreadyExists('Destination already exists; skipped without overwriting.')
            identity = os.fstat(fd)
            name = file['name']
            for device, inode, other_name in reserved:
                if ((identity.st_dev, identity.st_ino) == (device, inode) and name != other_name and
                        queue_names(name) & queue_names(other_name)):
                    raise SafeError('Filename conflicts with another queued file or its download state.')
            item['free'] = available_bytes(fd)
            item['partial'] = (exists_at(fd, name + '.part') or exists_at(fd, name + '.part.meta'))
            item['fd'] = fd  # the queue owns it as soon as this assignment completes
            item['status'] = 'ready'
            reserved.append((identity.st_dev, identity.st_ino, name))
        except InputCancelled:
            raise
        except AlreadyExists as exc:
            item.update(status='skipped', detail=report_error(exc, token))
        except CleanupError as exc:
            item.update(status='failed', detail=report_error(exc, token))
            raise
        except (SafeError, OSError, http.client.HTTPException, UnicodeError) as exc:
            item.update(status='failed', detail=report_error(exc, token))
        finally:
            if fd is not None and item.get('fd') != fd:
                os.close(fd)


def print_queue_review(queue, client, token):
    print('\nQueue review:')
    for item in queue:
        print('\nItem %d:' % item['index'])
        if 'model' in item:
            model, version, file = item['model'], item['version'], item['file']
            print_model_review(client, model, version, token)
            metadata = file.get('metadata') if isinstance(file.get('metadata'), dict) else {}
            print('Selected version ID: %s' % clean_text(version.get('id'), token))
            print('Selected file: %s | ID %s | format %s | precision %s | size %s KB (estimate)' % (
                clean_text(file.get('name'), token, 220), clean_text(file.get('id'), token),
                clean_text(metadata.get('format'), token), clean_text(metadata.get('fp'), token),
                clean_text(file.get('sizeKB'), token)))
            file_format = metadata.get('format')
            if (not file['name'].lower().endswith('.safetensors') or
                    (isinstance(file_format, str) and file_format.lower() not in ('safetensor', 'safetensors'))):
                print('Warning: filename or metadata indicates a non-safetensors format; it may be unsafe.')
        if 'path' in item:
            print('Destination: %s / %s' % (clean_text(item['path'], token, 4096),
                                           clean_text(item['file']['name'], token, 220)))
        if item['status'] == 'ready':
            print('Free space: %.2f GiB; 0.25 GiB is reserved.' % (item['free'] / (1024 ** 3)))
            if item['partial']:
                print('Partial state exists; it will resume only if the safety checks pass.')
        else:
            print('%s: %s' % (item['status'].capitalize(), item.get('detail', 'Not prepared.')))


def print_queue_results(queue, token):
    print('\nQueue results:')
    for item in queue:
        status = item['status']
        if status in ('preparing', 'ready'):
            status = 'not attempted'
        detail = item.get('detail')
        file = item.get('file')
        label = (' | ' + clean_text(file.get('name'), token, 220)) if isinstance(file, dict) else ''
        print('  Item %d%s: %s%s' % (item['index'], label, status, ' - ' + detail if detail else ''))


def run_queue(queue, client, args, token):
    for item in queue:
        if item['status'] != 'ready':
            continue
        print('\nDownloading item %d:' % item['index'])
        try:
            check_destination_again(item, args, token)
            download(client, item['fd'], item['version']['id'], item['file'])
            item['status'] = 'downloaded (SHA256 verified)' if expected_hash(item['file']) else 'downloaded (no SHA256 verification)'
        except InputCancelled:
            item.update(status='not attempted', detail='Input ended; cancelled.')
            raise
        except AlreadyExists as exc:
            item.update(status='skipped', detail=report_error(exc, token))
        except CleanupError as exc:
            item.update(status='failed', detail=report_error(exc, token))
            raise
        except (SafeError, OSError, http.client.HTTPException, UnicodeError) as exc:
            item.update(status='failed', detail=report_error(exc, token) +
                        ' Inspect final and partial files before retrying.')
        except KeyboardInterrupt:
            item.update(status='interrupted', detail='Inspect final and partial files before retrying.')
            raise
        except Exception:
            item.update(status='failed', detail='Unexpected error; inspect final and partial files before retrying.')
            raise
    return 1 if any(item['status'] == 'failed' for item in queue) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download selected Civitai model files safely.')
    parser.add_argument('--models-dir', help='Existing model root (otherwise check common ComfyUI locations)')
    parser.add_argument('--comfy-dir', help='ComfyUI installation directory, for its default paths and configuration')
    parser.add_argument('--extra-model-paths-config', action='append', default=[],
                        help='Additional ComfyUI YAML configuration file; can be repeated')
    parser.add_argument('--ignore-extra-paths', action='store_true',
                        help='Do not read extra model-path configurations')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--nsfw', dest='nsfw', action='store_const', const=True, default=None,
                       help='Enable NSFW mode for this run without changing the saved preference')
    modes.add_argument('--no-nsfw', dest='nsfw', action='store_const', const=False,
                       help='Disable NSFW mode for this run without changing the saved preference')
    args = parser.parse_args(argv)
    if args.ignore_extra_paths and args.extra_model_paths_config:
        parser.error('--ignore-extra-paths cannot be combined with --extra-model-paths-config')
    if tqdm is None:
        print('Error: tqdm is not installed; see the README for setup.', file=sys.stderr)
        return 1
    if comfy_extra_paths.yaml is None:
        print('Error: PyYAML is not installed; see the README for setup.', file=sys.stderr)
        return 1
    queue = []
    token = ''
    storage_cookie = _storage_session.set({})
    try:
        token = obtain_token()
        nsfw = select_nsfw_mode(args.nsfw)
        try:
            text = input('Model page URL or numeric MODEL VERSION ID (comma-separated for a queue): ')
        except EOFError:
            raise InputCancelled('Input ended; cancelled.') from None
        entries = parse_queue_input(text)
        client = SecureClient(token, nsfw=nsfw)
        if args.ignore_extra_paths:
            print('Ignoring extra model paths at your request; verify the destination.')
        prepare_queue(entries, client, args, token, queue)
        print_queue_review(queue, client, token)
        if not any(item['status'] == 'ready' for item in queue):
            return 1 if any(item['status'] == 'failed' for item in queue) else 0
        if not ask_yes_no('Download the ready items now?', default=False):
            print('Cancelled; no model file downloaded.')
            return 1
        return run_queue(queue, client, args, token)
    except KeyboardInterrupt:
        print('\nInterrupted. Safe partial files, if any, were retained.', file=sys.stderr)
        return 130
    except SafeError as exc:
        print('Error: %s' % report_error(exc, token), file=sys.stderr)
        return 1
    except Exception:
        print('Error: operation failed; check access, network, disk space, and local state. Partial files were retained if created.', file=sys.stderr)
        return 1
    finally:
        _storage_session.reset(storage_cookie)
        try:
            if queue:
                print_queue_results(queue, token)
        finally:
            cleanup_failed = False
            for item in queue:
                if 'fd' in item:
                    try:
                        os.close(item['fd'])
                    except OSError:
                        cleanup_failed = True
            if cleanup_failed:
                print('Error: could not close a destination descriptor; inspect local files.', file=sys.stderr)
                return 1


if __name__ == '__main__':
    sys.exit(main())
