"""Read ComfyUI extra model paths as untrusted, read-only suggestions.

Resolution follows ComfyUI's utils/extra_config.py: base_path is expanded and
made relative to the config file, and category values are newline-separated.
Reference: https://github.com/comfyanonymous/ComfyUI/blob/master/utils/extra_config.py
Unusual YAML constructs are rejected instead of interpreted.
"""
import os
import re
import stat
import unicodedata

try:
    import yaml
except ModuleNotFoundError as exc:
    if exc.name != 'yaml':
        raise
    yaml = None

from comfy_discovery import MODEL_CATEGORIES

MAX_CONFIG_BYTES = 256 * 1024
MAX_NODES = 4096
MAX_DEPTH = 24
MAX_PATHS = 512
ALIASES = {'clip': 'text_encoders', 'unet': 'diffusion_models'}


class ConfigError(ValueError):
    """A safe, fixed diagnostic for an unusable configuration file."""


if yaml is not None:
    class StrictLoader(yaml.SafeLoader):
        """SafeLoader with bounded structure, no aliases and no duplicate keys."""
        def __init__(self, stream):
            super().__init__(stream)
            self.depth = 0
            self.nodes = 0

        def compose_node(self, parent, index):
            event = self.peek_event()
            if isinstance(event, yaml.AliasEvent) or getattr(event, 'anchor', None):
                raise ConfigError('YAML anchors and aliases are not supported.')
            if getattr(event, 'tag', None) is not None:
                raise ConfigError('Explicit YAML tags are not supported.')
            self.nodes += 1
            self.depth += 1
            try:
                if self.nodes > MAX_NODES or self.depth > MAX_DEPTH:
                    raise ConfigError('The YAML structure is too large or deeply nested.')
                return super().compose_node(parent, index)
            finally:
                self.depth -= 1

        def construct_mapping(self, node, deep=False):
            seen = set()
            for key_node, _ in node.value:
                if key_node.tag == 'tag:yaml.org,2002:merge':
                    raise ConfigError('YAML merge keys are not supported.')
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str) or key in seen:
                    raise ConfigError('The YAML contains duplicate or invalid keys.')
                seen.add(key)
            return super().construct_mapping(node, deep=deep)


def read_config_file(path):
    """Read one small regular file without following symlink components."""
    path = os.path.expanduser(os.fspath(path))
    if '..' in path.split('/'):
        raise ConfigError('Configuration file paths cannot contain .. segments.')
    path = os.path.abspath(path)
    parts = [part for part in path.split('/') if part]
    if not parts:
        raise ConfigError('A configuration file path is required.')
    dirfd = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    filefd = None
    try:
        for part in parts[:-1]:
            nextfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dirfd)
            os.close(dirfd)
            dirfd = nextfd
        filefd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dirfd)
        info = os.fstat(filefd)
        if not stat.S_ISREG(info.st_mode):
            raise ConfigError('The configuration must be a regular file.')
        if info.st_size > MAX_CONFIG_BYTES:
            raise ConfigError('The configuration file is too large.')
        chunks, remaining = [], MAX_CONFIG_BYTES + 1
        while remaining:
            block = os.read(filefd, min(65536, remaining))
            if not block:
                break
            chunks.append(block)
            remaining -= len(block)
        data = b''.join(chunks)
        if len(data) > MAX_CONFIG_BYTES:
            raise ConfigError('The configuration file is too large.')
        return data.decode('utf-8')
    except UnicodeDecodeError:
        raise ConfigError('The configuration must be UTF-8 text.') from None
    finally:
        if filefd is not None:
            os.close(filefd)
        os.close(dirfd)


def _path_text(value):
    if (not isinstance(value, str) or len(value) > 4096 or
            any(unicodedata.category(c).startswith('C') for c in value)):
        raise ConfigError('A configured path is invalid.')
    return value


def load_extra_model_paths(path):
    """Return canonical categories mapped to (absolute path, is_default)."""
    if yaml is None:
        raise ConfigError('PyYAML is not installed; see the README for setup.')
    data = read_config_file(path)
    try:
        loader = StrictLoader(data)
        try:
            config = loader.get_single_data()
        finally:
            loader.dispose()
    except ConfigError:
        raise
    except (yaml.YAMLError, RecursionError):
        raise ConfigError('The configuration contains invalid or unsafe YAML.') from None
    if config is None:
        return {}
    if not isinstance(config, dict) or len(config) > 128:
        raise ConfigError('The configuration must contain named sections.')
    yaml_dir = os.path.dirname(os.path.abspath(os.path.expanduser(os.fspath(path))))
    result, count = {}, 0
    supported = {ALIASES.get(category, category) for category in MODEL_CATEGORIES}
    for section in config.values():
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ConfigError('A configuration section is not a mapping.')
        base = section.get('base_path')
        if base is not None:
            base = os.path.expanduser(_path_text(base))
            # Arbitrary environment variables may contain API keys or other
            # credentials. Do not turn them into displayed filesystem paths.
            variables = re.findall(r'\$(\w+|\{[^}]*\})', base)
            if any(name not in ('HOME', '{HOME}') for name in variables):
                raise ConfigError('Only $HOME environment expansion is supported in base_path.')
            base = os.path.expandvars(base)
            _path_text(base)
            if not os.path.isabs(base):
                base = os.path.abspath(os.path.join(yaml_dir, base))
        preferred = section.get('is_default', False)
        if not isinstance(preferred, bool):
            raise ConfigError('is_default must be true or false.')
        for category, value in section.items():
            if category in ('base_path', 'is_default'):
                continue
            canonical = ALIASES.get(category, category)
            if canonical not in supported:
                continue
            if not isinstance(value, str):
                raise ConfigError('A model-path entry must be text.')
            for entry in value.split('\n'):
                if not entry:
                    continue
                _path_text(entry)
                count += 1
                if count > MAX_PATHS:
                    raise ConfigError('Too many model paths are configured.')
                if base:
                    full_path = os.path.join(base, entry)
                elif os.path.isabs(entry):
                    full_path = entry
                else:
                    full_path = os.path.abspath(os.path.join(yaml_dir, entry))
                full_path = os.path.normpath(full_path)
                _path_text(full_path)
                result.setdefault(canonical, []).append((full_path, preferred))
    return result
