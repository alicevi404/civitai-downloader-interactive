"""Offline checks for ComfyUI location and destination suggestions."""
import contextlib
import io
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

import test_cli as fixtures
import civitai_download as cli
from comfy_discovery import MODEL_CATEGORIES, discover_model_roots, suggest_category


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def installation(self, path):
        path.mkdir(mode=0o700, parents=True)
        (path / 'main.py').touch()
        (path / 'folder_paths.py').touch()
        (path / 'models').mkdir(mode=0o700)
        return path / 'models'

    def test_finds_common_roots_and_deduplicates(self):
        current = self.installation(self.home / 'ComfyUI')
        other = self.installation(self.home / 'apps' / 'comfyui')
        found = discover_model_roots(self.home, self.home / 'ComfyUI')
        self.assertEqual(found, [current, other])

    def test_rejects_incomplete_install_and_does_not_recursively_scan(self):
        incomplete = self.home / 'ComfyUI'
        incomplete.mkdir()
        (incomplete / 'models').mkdir()
        self.installation(self.home / 'unrelated' / 'nested' / 'ComfyUI')
        self.assertEqual(discover_model_roots(self.home, self.home), [])

    def test_hints_require_a_known_file_role(self):
        cases = [
            ('Checkpoint', 'Model', 'checkpoints'),
            ('LORA', 'Model', 'loras'),
            ('LoCon', 'Pruned Model', 'loras'),
            ('DoRA', 'Model', 'loras'),
            ('VAE', 'Model', 'vae'),
            ('TextualInversion', 'Model', 'embeddings'),
            ('Controlnet', 'Model', 'controlnet'),
            ('Upscaler', 'Model', 'upscale_models'),
            ('Hypernetwork', 'Model', 'hypernetworks'),
            ('Checkpoint', 'VAE', 'vae'),
            ('Checkpoint', 'Text Encoder', 'text_encoders'),
            ('Checkpoint', 'Diffusion Model', 'diffusion_models'),
            ('Checkpoint', 'UNet', 'diffusion_models'),
            ('Other', 'CLIP Vision', 'clip_vision'),
            ('Checkpoint', 'Config', None),
            ('LORA', None, None),
            ('Other', 'Model', None),
            ('LORA\x1b', 'Model', None),
            ('LORA', 'Model\x1b', None),
            (None, 'Model', None),
        ]
        for model_type, file_type, expected in cases:
            with self.subTest(model=model_type, file=file_type):
                self.assertEqual(suggest_category({'type': model_type}, {'type': file_type}), expected)
        self.assertIsNone(suggest_category(None, None))

    def test_no_discovery_result_requires_manual_root(self):
        with mock.patch.object(cli, 'discover_model_roots', return_value=[]), \
                mock.patch('builtins.input', return_value=str(self.home)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.select_models_root(fixtures.TOKEN), str(self.home))

    def test_one_discovered_root_is_shown_and_can_be_defaulted_or_overridden(self):
        root = self.installation(self.home / 'ComfyUI')
        for answer, expected in (('', str(root)), ('2', str(self.home))):
            answers = [answer] if not answer else [answer, str(self.home)]
            output = io.StringIO()
            with self.subTest(answer=answer), \
                    mock.patch.object(cli, 'discover_model_roots', return_value=[root]), \
                    mock.patch('builtins.input', side_effect=answers), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(cli.select_models_root(fixtures.TOKEN), expected)
                self.assertIn('(suggested)', output.getvalue())
                self.assertIn(str(root), output.getvalue())
                self.assertIn('runtime overrides may differ', output.getvalue())

    def test_multiple_roots_have_no_silent_default(self):
        roots = [self.home / 'first/models', self.home / 'second/models']
        with mock.patch.object(cli, 'discover_model_roots', return_value=roots), \
                mock.patch('builtins.input', return_value=''), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(cli.SafeError, 'Invalid selection'):
                cli.select_models_root(fixtures.TOKEN)

    def test_manual_root_blank_or_eof_cancels(self):
        for response in ('', EOFError()):
            with self.subTest(response=response), \
                    mock.patch.object(cli, 'discover_model_roots', return_value=[]), \
                    mock.patch('builtins.input', side_effect=[response]), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(cli.SafeError):
                    cli.select_models_root(fixtures.TOKEN)

    def test_category_creation_is_private_and_uses_the_selected_root(self):
        fd, path = cli.open_destination(str(self.home), 'text_encoders', fixtures.TOKEN)
        try:
            self.assertEqual(path, str(self.home / 'text_encoders'))
            self.assertEqual(stat.S_IMODE(os.fstat(fd).st_mode), 0o700)
        finally:
            os.close(fd)

    def test_rejects_unknown_category_and_symlink_destination(self):
        with self.assertRaisesRegex(cli.SafeError, 'Unknown'):
            cli.open_destination(str(self.home), '../escape', fixtures.TOKEN)
        outside = self.home / 'elsewhere'
        outside.mkdir(mode=0o700)
        (self.home / 'loras').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(OSError):
            cli.open_destination(str(self.home), 'loras', fixtures.TOKEN)
        self.assertEqual(list(outside.iterdir()), [])

    def test_category_replaced_with_symlink_before_open_is_refused(self):
        outside = self.home / 'elsewhere'
        outside.mkdir(mode=0o700)
        original_open = os.open

        def swap_before_open(name, flags, *args, **kwargs):
            if name == 'loras' and kwargs.get('dir_fd') is not None:
                (self.home / 'loras').rmdir()
                (self.home / 'loras').symlink_to(outside, target_is_directory=True)
            return original_open(name, flags, *args, **kwargs)

        with mock.patch.object(cli.os, 'open', side_effect=swap_before_open):
            with self.assertRaises(OSError):
                cli.open_destination(str(self.home), 'loras', fixtures.TOKEN)
        self.assertEqual(list(outside.iterdir()), [])

    def test_manual_existing_directory_and_symlink_rejection(self):
        target = self.home / 'custom'
        target.mkdir(mode=0o700)
        link = self.home / 'link'
        link.symlink_to(target, target_is_directory=True)
        with mock.patch('builtins.input', return_value=str(target)):
            fd, selected = cli.open_destination(None, None, fixtures.TOKEN)
            try:
                self.assertEqual(selected, str(target))
            finally:
                os.close(fd)
        with mock.patch('builtins.input', return_value=str(link)):
            with self.assertRaises(OSError):
                cli.open_destination(None, None, fixtures.TOKEN)

    def test_manual_missing_or_group_writable_directory_refused(self):
        writable = self.home / 'writable'
        writable.mkdir(mode=0o700)
        writable.chmod(0o770)
        for target in (self.home / 'missing', writable):
            with self.subTest(target=target), mock.patch('builtins.input', return_value=str(target)):
                with self.assertRaises(cli.SafeError):
                    cli.open_destination(None, None, fixtures.TOKEN)

    def test_explicit_root_bypasses_discovery_and_default_category_works(self):
        model = {'id': 2, 'name': 'Example', 'type': 'LORA'}
        version = {'id': 9}
        file = {**fixtures.model_file(), 'type': 'Model', 'metadata': {'format': 'SafeTensor'}}
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=fixtures.TOKEN), \
                mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                mock.patch.object(cli, 'resolve_selection', return_value=(model, version, file)), \
                mock.patch.object(cli, 'discover_model_roots') as discover, \
                mock.patch('builtins.input', side_effect=['9', '', 'no']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(['--models-dir', str(self.home)]), 1)
        discover.assert_not_called()
        self.assertTrue((self.home / 'loras').is_dir())
        self.assertIn('loras (suggested)', output.getvalue())
        self.assertIn('Cancelled', output.getvalue())
        self.assertFalse((self.home / 'loras' / file['name']).exists())

    def test_unclear_type_has_no_default(self):
        model = {'id': 2, 'name': 'Example', 'type': 'Other'}
        file = {**fixtures.model_file(), 'type': 'Model'}
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=fixtures.TOKEN), \
                mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                mock.patch.object(cli, 'resolve_selection', return_value=(model, {'id': 9}, file)), \
                mock.patch('builtins.input', side_effect=['9', '']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(['--models-dir', str(self.home)]), 1)
        self.assertIn('choose a destination explicitly', output.getvalue())
        self.assertFalse(any((self.home / category).exists() for category in MODEL_CATEGORIES))

    def test_default_version_can_be_selected_with_enter(self):
        file = fixtures.model_file()
        version = {'id': 9, 'modelId': 2, 'name': 'First', 'files': [file]}
        model = {'id': 2, 'name': 'Example', 'type': 'LORA', 'modelVersions': [version]}
        def fake_api(client, path):
            return model if path == 'models/2' else version
        output = io.StringIO()
        with mock.patch.object(cli, 'api_json', side_effect=fake_api), \
                mock.patch('builtins.input', side_effect=['', '1']), \
                contextlib.redirect_stdout(output):
            _, chosen, _ = cli.resolve_selection(fixtures.FakeClient(), 2, None, fixtures.TOKEN)
        self.assertEqual(chosen['id'], 9)
        self.assertIn('(suggested)', output.getvalue())


if __name__ == '__main__':
    unittest.main()
