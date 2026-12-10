# Civitai Downloader Interactive

A work-in-progress, ComfyUI-first command-line downloader for Linux. It supports
an interactive queue, destination suggestions, safe-resume checks, and terminal
progress. It shows available trigger words and usage settings without creating
model metadata files.

This fork is based on [ashleykleynhans/civitai-downloader](https://github.com/ashleykleynhans/civitai-downloader),
including upstream commit `a95f91dc4de050696e0ec2405e3ae5c57e5faacf`. The fork
was modified in December 2026. It is distributed under GPL-3.0 without warranty;
see [LICENSE](LICENSE).

Acknowledgment (2026): Thanks to Ashley Kleynhans for the original project.

This development baseline is not a finished release. `civitai_download.py` is
the newer interactive downloader; the original `download.py` remains for
reference and does not include its safety checks. Do not use old installation
instructions that download the upstream script.

## Setup

Use a local checkout with Python 3.10 or newer on Linux. Keep
`civitai_download.py`, `comfy_discovery.py`, `comfy_extra_paths.py` and
`nsfw_preferences.py` together. A separate environment keeps the pinned
dependencies apart from ComfyUI. From the project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Alternatively, with `uv` already installed:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run the downloader

You need a Civitai API token and an interactive terminal for the hidden token
prompt. Create a token in your [Civitai account](https://civitai.com/user/account).
Start the script from the checkout:

```bash
.venv/bin/python civitai_download.py
```

Enter the token, select the NSFW mode, then provide your model input. Choose a
version when the link does not specify one, then select a file and destination.
Review the queue before confirming.
Use `--nsfw` or `--no-nsfw` to select the mode without the interactive question.
For all options, run `.venv/bin/python civitai_download.py --help`.

## Queue and review

Enter one model page URL or numeric model-version ID, or a comma-separated list
of up to 32 entries. For example: `12345, 67890` represents two version IDs,
not model IDs. Select a file and destination for each item, then review the
whole queue and confirm once. The default confirmation is no. Downloads run
sequentially; failures and existing
files are reported per item, and other independent items can continue. If all
items already exist, no download confirmation is needed. Existing files are
skipped, not verified. Exit status is 0 for downloads and skips without errors,
1 for failures or cancellation, 2 for argument errors, and 130 for interruption.
If a file appears during a transfer, it is not overwritten; that item fails
and its partial is retained for inspection.

URLs can themselves contain commas. Put such URLs in double quotes. Also quote
any URL followed by another entry if they could be interpreted as a single
URL: `"https://civitai.com/models/1/example", 12345`. Empty queue entries and
ambiguous unquoted input are rejected. The queue is not saved.

Metadata lookups and destination selection happen before confirmation. The
script may create a selected category directory during preparation, and your
token or mode preference may be saved earlier if requested. No model file bytes
are downloaded before the final confirmation. Cancellation leaves any created
directories or preferences in place.

The review notes existing partial state. Confirming the queue permits a matching
partial to resume if its safety checks pass; otherwise that item fails without
resetting or deleting its partial. An unexpected error or interruption stops the
queue. Check the reported final and partial files before retrying a failed item.

## ComfyUI destinations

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

The review shows trigger words for the selected version and the model's
Civitai-reported usage settings when provided. Commercial-use values are shown
using the API's labels, with explanations for recognized array entries. Older
string values are shown without guessing their meaning. These settings are not
the complete license: check the model page, the creator's terms and the
underlying model's license before use. See
[Civitai's licensing guide](https://education.civitai.com/guide-to-licensing-options-on-civitai/).
Long values or lists are marked when truncated; URL-like strings and the active
token are redacted from these fields, including percent-encoded forms.
No trigger-word or license metadata files are created.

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
malformed or unsafe configs are refused. In `base_path`, `~` and `~username`
are expanded, but only `$HOME` and `${HOME}` environment variables are allowed.
The downloader's environment may differ from ComfyUI's service. User-entered
paths cannot contain `..` segments.

If a configuration is unsupported, use `--ignore-extra-paths` and verify the
destination yourself. This deliberately skips all configured extra paths and
cannot be combined with `--extra-model-paths-config`.

The script cannot discover ComfyUI's runtime flags or custom-node configuration
automatically. Provide any additional config explicitly, or choose an existing
destination manually. Locations are not remembered yet. A discovered folder is
a suggestion, not proof of the running setup.

Before saving to a chosen category, the script skips an exact filename already
present in another accessible known directory for that category. It cannot
check paths it cannot read or paths it was not told about. It rechecks known
paths and the selected directory before each queued transfer, but changes after
the checks can still race with the transfer.
An exact manually entered directory without a category is not compared with
other ComfyUI paths. Check the running ComfyUI configuration when in doubt.

## Token and local settings

A hidden token prompt defaults to memory-only storage. Optional local token
storage is plaintext in a user-only configuration directory. Normally this is
`~/.config/civitai-safe`, provided the home and `.config` directories are
user-owned and not group- or world-writable. If the user-owned `.config` is
group- or world-writable, the script instead uses the private `~/.civitai-safe`
directory directly under the safe home directory. It does not read, migrate,
change permissions on, or delete data in the unsafe `.config`. Once the fallback
directory exists, the script keeps using it even if `.config` is later secured;
it reports the fallback at startup. A fallback directory must be user-owned and
private, and symlink components are refused. Never put tokens in the repository.
An unsafe home, a foreign-owned `.config`, or a symlinked `.config` without an
existing fallback is refused. If a token is already stored, a different token
entered for a run is memory-only and does not replace it. The interactive script
does not use the original `download.py` token file or token environment variable.

## Download safety and resume

Check the version, file and destination before confirming.
The script refuses to overwrite a final file, checks transfers and verifies a
published SHA-256 when available. A matching hash does not prove a model is
safe. Recognized archive extensions, metadata and signatures are rejected, but
this is not a complete archive detector. Nothing is extracted or loaded.
Partial downloads and their `.part.meta` safety state can remain in the
destination after an interruption or failure. New downloads do not create a
separate lock file. The destination must be user-owned, not group/world-writable,
and its path cannot contain symlinks.

Resume requires matching partial data and state. An incomplete, nonempty partial
also needs a strong server ETag and a matching validated range response. The
script keeps a 256 MiB free-space reserve and requires Linux `/proc/self/fd`
and filesystem hard-link support for secure final-file promotion. Connections
do not use HTTP proxies and reject resolved non-public addresses.

The script locks the destination directory during a transfer, so cooperating
copies of this version allow only one download at a time into that directory.
Locks are advisory: unrelated programs do not necessarily honor them. Linux
filesystem and mount locking behavior varies, especially over network storage;
do not assume coordination across machines or containers without testing the
shared filesystem. If a directory lock cannot be acquired, the download fails
without writing a partial file.

Earlier interactive versions used a different per-file `.part.lock` protocol;
the original `download.py` does not use either protocol. Stop all older
downloader processes and do not use them on the same destination while using
this version; the protocols cannot coordinate. Old `.part.lock` files are left
untouched. Remove an old lock file manually only after verifying no older
process is using that destination and verifying the file is really an old lock,
not a model. Do not remove `.part` or `.part.meta` files if you may need to
resume them.

## NSFW mode

After the token prompt, choose whether to enable NSFW mode. The first default is
off; the answer is remembered for the next interactive run. Press Enter to use
the displayed default, or answer yes or no to change it. The preference contains
only the mode setting and is stored as `preferences.json` in the private local
settings directory, separately from the optional token. It is not stored in the
repository or model folders. Copies run with the same home directory share that
preference. If it cannot be read or saved safely, the script reports this and
uses the current choice for this run. A failed save may already have changed
the file; check the displayed default next time.

For a one-run override without changing the saved preference, use either:

```bash
.venv/bin/python civitai_download.py --nsfw
.venv/bin/python civitai_download.py --no-nsfw
```

NSFW mode uses `civitai.red` for API metadata and the initial file request;
otherwise the script uses `civitai.com`. Links from either domain are accepted
as model input, but a pasted link does not change the selected mode. The chosen
file's path and query are preserved. If NSFW metadata returns a canonical
`civitai.com` file link, only its validated hostname is changed to
`civitai.red`. The authorization header is never forwarded after a redirect
leaves the selected origin. Metadata redirects cannot leave that origin.

The model review line shows `NSFW MODE` in red on supported terminals, or as
plain text otherwise; set `NO_COLOR` to disable color. This label identifies the
mode, not the model's content rating. Civitai account permissions and regional
restrictions still apply; neither mode is a guaranteed content filter. Changing
modes can prevent a partial download from resuming because its request URL no
longer matches the saved identity.

The terminal progress bar shows the filename, transferred bytes, speed and
elapsed time. It shows a percentage and estimated remaining time when the
server provides a total size. A complete bar means transfer is complete;
the file is checked before it is saved. Non-terminal output uses plain updates.

## Tests

Run the offline tests from the project directory:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The suite uses mocked services and local sockets. One TLS test is skipped when
the `openssl` command is unavailable; the tests also expect a usable trust store.

## Planned, not yet implemented

Remembering other preferences is not implemented yet. Use the existing working
installation if you depend on it.
