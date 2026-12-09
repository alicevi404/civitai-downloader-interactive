"""Conservative, offline hints for common ComfyUI layouts.

These helpers do not execute ComfyUI or change the filesystem.  They cannot
infer runtime CLI overrides or configured extra model paths.
"""
import os
from pathlib import Path


# These are core ComfyUI folder names; custom-node destinations can be entered
# manually. Keep the first three in the same order as the earlier CLI.
MODEL_CATEGORIES = (
    'checkpoints', 'loras', 'vae', 'embeddings', 'controlnet',
    'upscale_models', 'text_encoders', 'clip', 'clip_vision',
    'diffusion_models', 'unet', 'hypernetworks', 'style_models',
    'model_patches', 'audio_encoders', 'vae_approx', 'latent_upscale_models',
    'gligen', 'photomaker', 'classifiers', 'background_removal',
    'frame_interpolation', 'geometry_estimation', 'optical_flow', 'detection',
    'configs',
)

MODEL_TYPE_HINTS = {
    'checkpoint': 'checkpoints',
    'lora': 'loras',
    'locon': 'loras',
    'dora': 'loras',
    'vae': 'vae',
    'textualinversion': 'embeddings',
    'controlnet': 'controlnet',
    'upscaler': 'upscale_models',
    'hypernetwork': 'hypernetworks',
}

FILE_ROLE_HINTS = {
    'vae': 'vae',
    'textencoder': 'text_encoders',
    'clipvision': 'clip_vision',
    'diffusionmodel': 'diffusion_models',
    'unet': 'diffusion_models',
}


def normalize_type(value):
    """Normalize known labels only, not arbitrary filenames or descriptions."""
    if (not isinstance(value, str) or not value.isascii() or
            any(not (c.isalnum() or c in ' -_') for c in value)):
        return ''
    return ''.join(c for c in value.lower() if c.isalnum())


def suggest_category(model, file):
    """Return a folder hint, or None if metadata does not establish a role."""
    if not isinstance(model, dict) or not isinstance(file, dict):
        return None
    file_role = normalize_type(file.get('type'))
    if file_role in FILE_ROLE_HINTS:
        return FILE_ROLE_HINTS[file_role]
    if file_role not in ('model', 'prunedmodel'):
        return None
    return MODEL_TYPE_HINTS.get(normalize_type(model.get('type')))


def discover_model_roots(home=None, cwd=None):
    """Inspect a fixed set of common locations; do not recursively scan.

    These are *suggestions*, not proof of ComfyUI's runtime configuration.
    A caller must validate and ask the user before using any destination.
    """
    home = Path(os.path.abspath(os.path.expanduser(str(home if home is not None else Path.home()))))
    cwd = Path(os.path.abspath(os.path.expanduser(str(cwd if cwd is not None else Path.cwd()))))
    candidates = (
        cwd, cwd / 'ComfyUI', cwd / 'comfyui',
        cwd.parent / 'ComfyUI', cwd.parent / 'comfyui',
        home / 'ComfyUI', home / 'comfyui',
        home / 'apps' / 'ComfyUI', home / 'apps' / 'comfyui',
        home / 'projects' / 'ComfyUI', home / 'projects' / 'comfyui',
    )
    results, seen = [], set()
    for install in candidates:
        root = install / 'models'
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        try:
            if ((install / 'main.py').is_file() and
                    (install / 'folder_paths.py').is_file() and root.is_dir()):
                results.append(root)
        except OSError:
            continue
    return results
