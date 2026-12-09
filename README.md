# Civitai Downloader Interactive

A work-in-progress, ComfyUI-first command-line downloader for Linux. This fork
is based on [ashleykleynhans/civitai-downloader](https://github.com/ashleykleynhans/civitai-downloader),
including upstream commit `a95f91dc4de050696e0ec2405e3ae5c57e5faacf`. It is
licensed under GPL-3.0; see [LICENSE](LICENSE).

This development baseline is not a finished release. `civitai_download.py` is
the newer interactive downloader; the original `download.py` remains for
reference and does not include its safety checks. Do not use old installation
instructions that download the upstream script.

## Current baseline

Python 3.10 or newer on Linux is required. For example, create a separate
environment and install the pinned dependencies with `uv`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

To experiment, start the script and choose a model folder:

```bash
.venv/bin/python civitai_download.py
```

The script checks a small set of common ComfyUI locations and suggests model
roots that have the expected installation files. It does not scan the whole
computer. Select a suggested root or enter an existing root manually. You can
also specify a root directly:

```bash
.venv/bin/python civitai_download.py --models-dir /path/to/comfyui/models
```

It suggests a category only when the selected Civitai file and model metadata
give a known hint. You can select a different category or enter an existing
destination directory. Enter accepts a displayed suggestion; an unknown type
requires an explicit choice. For a model link without a version, the first
listed version is suggested and can be changed.

When the chosen root is the standard `models` folder of a detected ComfyUI
installation, the script also reads its `extra_model_paths.yaml` if present.
To identify an installation in another location, or supply another config:

```bash
.venv/bin/python civitai_download.py --comfy-dir /path/to/ComfyUI
.venv/bin/python civitai_download.py --models-dir /path/to/models --extra-model-paths-config /path/to/extra.yaml
```

The `--extra-model-paths-config` option can be repeated. Configured paths are
read-only suggestions; when alternatives exist, choose the destination. Only
existing configured directories that pass the ownership, permissions and
no-symlink checks are selectable. Configuration files must also be reached
without symlinks. YAML aliases, anchors and explicit tags are not supported;
malformed or unsafe configs are refused. Only `$HOME` and `~` are expanded in
`base_path` to avoid exposing other environment variables. That value comes
from the downloader's environment, which may differ from ComfyUI's service.
User-entered paths cannot contain `..` segments.

If a configuration is unsupported, use `--ignore-extra-paths` and verify the
destination yourself. This deliberately skips all configured extra paths.

The script cannot discover ComfyUI's runtime flags or custom-node configuration
automatically. Provide any additional config explicitly, or choose an existing
destination manually. Locations are not remembered yet. A discovered folder is
a suggestion, not proof of the running setup.

Before saving to a chosen category, the script skips an exact filename already
present in another accessible known directory for that category. It cannot
check paths it cannot read, paths it was not told about, or later changes.
An exact manually entered directory without a category is not compared with
other ComfyUI paths. Check the running ComfyUI configuration when in doubt.

A hidden token prompt defaults to memory-only storage. Optional local token
storage is plaintext in a user-only configuration directory. Never put tokens
in the repository. Check the version, file and destination before confirming.
The script refuses to overwrite a final file, checks transfers and verifies a
published SHA-256 when available. A matching hash does not prove a model is
safe. Archive downloads are refused and nothing is extracted or loaded.
Partial downloads and their safety state can remain in the destination, along
with a lock file. The destination must be user-owned, not group/world-writable,
and its path cannot contain symlinks.

The terminal progress bar shows the filename, transferred bytes, speed and
elapsed time. It shows a percentage and estimated remaining time when the
server provides a total size. A complete bar means transfer is complete;
the file is checked before it is saved. Non-terminal output uses plain updates.

## Planned, not yet implemented

Saved preferences, multiple-link queues, `--nsfw` and interactive NSFW mode,
trigger words and license display, and keeping completed-download state outside
model folders. Until implemented and tested, none of these is available in the
new script. Use the existing working installation if you depend on it.
