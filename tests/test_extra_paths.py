"""Offline checks for ComfyUI extra model-path configuration."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import test_cli as fixtures
import civitai_download as cli
import comfy_extra_paths as extra


class ExtraPathsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.config = self.home / 'extra_model_paths.yaml'

    def tearDown(self):
        self.tmp.cleanup()

    def parse(self, content):
        self.config.write_text(content, encoding='utf-8')
        return extra.load_extra_model_paths(self.config)

    def test_sections_base_path_relative_paths_multiline_and_aliases(self):
        result = self.parse('''
local:
  base_path: ./central
  is_default: true
  checkpoints: checkpoints
  loras: |
    one
    two
  clip: encoders
  unet: diffusers
other:
  controlnet: shared/controlnets
  custom_nodes: ignored
''')
        central = self.home / 'central'
        self.assertEqual(result['checkpoints'], [(str(central / 'checkpoints'), True)])
        self.assertEqual(result['loras'], [(str(central / 'one'), True), (str(central / 'two'), True)])
        self.assertEqual(result['text_encoders'], [(str(central / 'encoders'), True)])
        self.assertEqual(result['diffusion_models'], [(str(central / 'diffusers'), True)])
        self.assertEqual(result['controlnet'], [(str(self.home / 'shared/controlnets'), False)])
        self.assertNotIn('custom_nodes', result)

    def test_absolute_entry_overrides_base_and_parent_segments_are_normalized(self):
        absolute = self.home / 'elsewhere'
        result = self.parse('''section:
  base_path: ./central
  vae: %s
  loras: ../shared/loras
''' % absolute)
        self.assertEqual(result['vae'], [(str(absolute), False)])
        self.assertEqual(result['loras'], [(str(self.home / 'shared/loras'), False)])

    def test_base_path_expands_tilde_and_home(self):
        with mock.patch.dict(os.environ, {'HOME': str(self.home)}):
            result = self.parse('''
home_section:
  base_path: ~/my-models
  vae: vae
variable_section:
  base_path: ${HOME}/weights
  loras: loras
''')
        self.assertEqual(result['vae'], [(str(self.home / 'my-models/vae'), False)])
        self.assertEqual(result['loras'], [(str(self.home / 'weights/loras'), False)])

    def test_empty_or_missing_default_file(self):
        self.assertEqual(self.parse('# empty\n'), {})
        self.config.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            fd, path = cli.open_configured_destination(str(self.home), 'vae', [(str(self.config), False)], fixtures.TOKEN)
        try:
            self.assertEqual(path, str(self.home / 'vae'))
        finally:
            os.close(fd)
        with self.assertRaisesRegex(cli.SafeError, 'not found'):
            cli.open_configured_destination(str(self.home), 'vae', [(str(self.config), True)], fixtures.TOKEN)

    def test_bad_yaml_does_not_execute_or_fall_back(self):
        cases = [
            'top: [unterminated',
            'top: !!python/object/apply:os.system [echo BAD]',
            'top: &anchor {loras: data}\nother: *anchor\n',
            'top:\n  loras: one\n  loras: two\n',
            'top:\n  loras: [one, two]\n',
            'top:\n  is_default: maybe\n  vae: vae\n',
            'top: 42\n',
            '- not\n- a mapping\n',
            'a: ' + '[' * 30 + 'x' + ']' * 30,
        ]
        for content in cases:
            with self.subTest(content=content[:80]):
                with self.assertRaises(extra.ConfigError):
                    self.parse(content)
                with self.assertRaisesRegex(cli.SafeError, 'Cannot read extra model paths'):
                    cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        self.assertFalse((self.home / 'loras').exists())

    def test_oversized_yaml_and_excessive_paths_are_rejected(self):
        with self.assertRaisesRegex(extra.ConfigError, 'too large'):
            self.parse('#' * (extra.MAX_CONFIG_BYTES + 1))
        content = 's:\n  loras: |\n' + ''.join('    item%d\n' % i for i in range(extra.MAX_PATHS + 1))
        with self.assertRaisesRegex(extra.ConfigError, 'Too many'):
            self.parse(content)

    def test_control_characters_in_paths_are_rejected(self):
        with self.assertRaises(extra.ConfigError):
            self.parse('top:\n  loras: "bad\\u001bpath"\n')

    def test_config_symlinks_and_non_regular_files_are_rejected(self):
        self.parse('top:\n  loras: /tmp/example\n')
        link = self.home / 'link.yaml'
        link.symlink_to(self.config)
        with self.assertRaises(OSError):
            extra.load_extra_model_paths(link)
        subdir = self.home / 'dir'
        subdir.mkdir()
        (subdir / 'config.yaml').write_text('top: null\n')
        (self.home / 'dirlink').symlink_to(subdir, target_is_directory=True)
        with self.assertRaises(OSError):
            extra.load_extra_model_paths(self.home / 'dirlink/config.yaml')
        fifo = self.home / 'pipe.yaml'
        os.mkfifo(fifo)
        with self.assertRaisesRegex(extra.ConfigError, 'regular file'):
            extra.load_extra_model_paths(fifo)

    def test_parent_segments_in_config_paths_are_rejected_before_normalization(self):
        external = self.home / 'external' / 'nested'
        external.mkdir(parents=True)
        link = self.home / 'link'
        link.symlink_to(external, target_is_directory=True)
        ambiguous = str(link) + '/../extra.yaml'
        with self.assertRaisesRegex(extra.ConfigError, 'cannot contain'):
            extra.load_extra_model_paths(ambiguous)
        with self.assertRaisesRegex(cli.SafeError, 'cannot contain'):
            cli.configured_path_sources(str(self.home), None, [ambiguous])

    def test_additional_core_categories_are_available(self):
        result = self.parse('section:\n  photomaker: /tmp/photo\n  gligen: /tmp/gligen\n  latent_upscale_models: /tmp/upscale\n')
        self.assertEqual(result['photomaker'], [('/tmp/photo', False)])
        self.assertEqual(result['gligen'], [('/tmp/gligen', False)])
        self.assertEqual(result['latent_upscale_models'], [('/tmp/upscale', False)])

    def test_automatic_and_explicit_sources_are_deduplicated(self):
        install = self.home / 'ComfyUI'
        root = install / 'models'
        root.mkdir(parents=True)
        (install / 'main.py').touch()
        (install / 'folder_paths.py').touch()
        automatic = str(install / 'extra_model_paths.yaml')
        other = str(self.home / 'other.yaml')
        sources = cli.configured_path_sources(str(root), None, [automatic, other])
        self.assertEqual(sources, [(automatic, True), (other, True)])
        self.assertEqual(cli.configured_path_sources(str(self.home), None, []), [])
        with self.assertRaisesRegex(cli.SafeError, 'expected installation files'):
            cli.configured_path_sources(str(root), str(self.home), [])

    def configured_folder(self, path, preferred=False):
        path.mkdir(mode=0o700, parents=True)
        self.parse('external:\n  is_default: %s\n  loras: %s\n' %
                   ('true' if preferred else 'false', path))

    def test_configured_path_is_offered_but_never_selected_silently(self):
        target = self.home / 'shared' / 'loras'
        self.configured_folder(target, preferred=True)
        output = io.StringIO()
        with mock.patch('builtins.input', return_value=''), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(cli.SafeError, 'Invalid selection'):
                cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        self.assertIn(str(target), output.getvalue())
        self.assertIn('configured, marked default', output.getvalue())
        self.assertFalse((self.home / 'loras').exists())
        with mock.patch('builtins.input', return_value='2'), contextlib.redirect_stdout(io.StringIO()):
            fd, selected = cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        try:
            self.assertEqual(selected, str(target))
            self.assertEqual(os.fstat(fd).st_ino, target.stat().st_ino)
        finally:
            os.close(fd)
        self.assertEqual(list(target.iterdir()), [])

    def test_duplicate_and_unavailable_configured_paths(self):
        target = self.home / 'shared-loras'
        target.mkdir(mode=0o700)
        missing = self.home / 'not-created'
        self.parse('''a:
  loras: |
    %s
    %s
    %s
''' % (target, target, missing))
        output = io.StringIO()
        with mock.patch('builtins.input', return_value='2'), contextlib.redirect_stdout(output):
            fd, selected = cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        os.close(fd)
        self.assertEqual(selected, str(target))
        self.assertEqual(output.getvalue().count(str(target)), 1)
        self.assertIn('Unavailable', output.getvalue())
        self.assertFalse(missing.exists())

    def test_duplicate_path_marked_default_in_later_section(self):
        first = self.home / 'first'
        second = self.home / 'second'
        first.mkdir(mode=0o700)
        second.mkdir(mode=0o700)
        self.parse('''a:
  loras: %s
b:
  is_default: true
  loras: %s
c:
  is_default: true
  loras: %s
''' % (first, second, first))
        output = io.StringIO()
        with mock.patch('builtins.input', return_value=''), contextlib.redirect_stdout(output):
            with self.assertRaises(cli.SafeError):
                cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        self.assertIn('%s (configured, marked default)' % first, output.getvalue())
        self.assertIn('%s (configured, marked default)' % second, output.getvalue())

    def test_same_filename_in_another_known_path_is_skipped(self):
        root = self.home / 'models'
        standard = root / 'loras'
        standard.mkdir(mode=0o700, parents=True)
        root.chmod(0o700)
        existing = standard / 'test.safetensors'
        existing.write_bytes(b'original')
        target = self.home / 'extra-loras'
        self.configured_folder(target)
        with mock.patch('builtins.input', return_value='2'), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(cli.SafeError, 'already exists.*skipped'):
                cli.open_configured_destination(str(root), 'loras', [(str(self.config), True)],
                                                fixtures.TOKEN, 'test.safetensors')
        self.assertEqual(existing.read_bytes(), b'original')
        self.assertFalse((target / 'test.safetensors').exists())

    def test_same_filename_in_legacy_clip_path_is_skipped(self):
        root = self.home / 'models'
        old = root / 'clip'
        old.mkdir(mode=0o700, parents=True)
        root.chmod(0o700)
        (old / 'test.safetensors').write_bytes(b'original')
        with self.assertRaisesRegex(cli.SafeError, 'already exists.*skipped'):
            cli.open_configured_destination(str(root), 'text_encoders', [], fixtures.TOKEN, 'test.safetensors')
        self.assertFalse((root / 'text_encoders').exists())

    def test_unsafe_extra_path_is_not_offered_as_selectable(self):
        unsafe = self.home / 'unsafe'
        unsafe.mkdir(mode=0o700)
        unsafe.chmod(0o770)
        self.parse('section:\n  loras: %s\n' % unsafe)
        output = io.StringIO()
        with mock.patch('builtins.input', return_value=''), contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(cli.SafeError, 'Invalid selection'):
                cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        self.assertIn('Unavailable', output.getvalue())
        self.assertNotIn('%s (configured)' % unsafe, output.getvalue())
        self.assertFalse((self.home / 'loras').exists())

    def test_configured_path_rechecked_after_choice(self):
        target = self.home / 'extra-loras'
        outside = self.home / 'outside'
        outside.mkdir(mode=0o700)
        self.configured_folder(target)
        def swap(_prompt):
            target.rmdir()
            target.symlink_to(outside, target_is_directory=True)
            return '2'
        with mock.patch('builtins.input', side_effect=swap), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(OSError):
                cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
        self.assertEqual(list(outside.iterdir()), [])

    def test_other_environment_variables_are_not_expanded_or_displayed(self):
        with mock.patch.dict(os.environ, {'EXAMPLE_SECRET': fixtures.TOKEN}):
            self.config.write_text('section:\n  base_path: $EXAMPLE_SECRET\n  loras: loras\n')
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                with self.assertRaisesRegex(cli.SafeError, r'Only \$HOME'):
                    cli.open_configured_destination(str(self.home), 'loras', [(str(self.config), True)], fixtures.TOKEN)
            self.assertNotIn(fixtures.TOKEN, output.getvalue())

    def test_main_reads_standard_config_and_requires_final_confirmation(self):
        install = self.home / 'ComfyUI'
        root = install / 'models'
        root.mkdir(mode=0o700, parents=True)
        (install / 'main.py').touch()
        (install / 'folder_paths.py').touch()
        target = self.home / 'shared-loras'
        target.mkdir(mode=0o700)
        (install / 'extra_model_paths.yaml').write_text('external:\n  loras: %s\n' % target)
        model = {'id': 2, 'name': 'Example', 'type': 'LORA'}
        version = {'id': 9}
        file = {**fixtures.model_file(), 'type': 'Model', 'metadata': {'format': 'SafeTensor'}}
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=fixtures.TOKEN), \
                mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                mock.patch.object(cli, 'resolve_selection', return_value=(model, version, file)), \
                mock.patch.object(cli, 'download') as download, \
                mock.patch('builtins.input', side_effect=['9', '', '2', 'no']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(['--comfy-dir', str(install)]), 1)
        download.assert_not_called()
        self.assertIn(str(target), output.getvalue())
        self.assertIn('Cancelled', output.getvalue())
        self.assertFalse((target / file['name']).exists())

    def test_main_reads_an_explicit_extra_config_without_comfyui_install(self):
        target = self.home / 'shared-loras'
        self.configured_folder(target)
        model = {'id': 2, 'name': 'Example', 'type': 'LORA'}
        file = {**fixtures.model_file(), 'type': 'Model', 'metadata': {'format': 'SafeTensor'}}
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=fixtures.TOKEN), \
                mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                mock.patch.object(cli, 'resolve_selection', return_value=(model, {'id': 9}, file)), \
                mock.patch.object(cli, 'download') as download, \
                mock.patch('builtins.input', side_effect=['9', '', '2', 'no']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = cli.main(['--models-dir', str(self.home), '--extra-model-paths-config', str(self.config)])
        self.assertEqual(result, 1)
        self.assertIn(str(target), output.getvalue())
        download.assert_not_called()
        self.assertEqual(list(target.iterdir()), [])

    def test_missing_yaml_dependency_is_reported_before_asking_for_token(self):
        output = io.StringIO()
        with mock.patch.object(extra, 'yaml', None), \
                mock.patch.object(cli, 'obtain_token') as token, \
                contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(['--models-dir', str(self.home)]), 1)
        token.assert_not_called()
        self.assertIn('PyYAML is not installed', output.getvalue())

    def test_user_can_explicitly_ignore_an_unsupported_config(self):
        install = self.home / 'ComfyUI'
        root = install / 'models'
        root.mkdir(mode=0o700, parents=True)
        (install / 'main.py').touch()
        (install / 'folder_paths.py').touch()
        (install / 'extra_model_paths.yaml').write_text('s: &anchor {loras: /tmp}\nt: *anchor\n')
        model = {'id': 2, 'name': 'Example', 'type': 'LORA'}
        file = {**fixtures.model_file(), 'type': 'Model', 'metadata': {'format': 'SafeTensor'}}
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=fixtures.TOKEN), \
                mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
                mock.patch.object(cli, 'resolve_selection', return_value=(model, {'id': 9}, file)), \
                mock.patch.object(cli, 'download') as download, \
                mock.patch('builtins.input', side_effect=['9', '', 'no']), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = cli.main(['--comfy-dir', str(install), '--ignore-extra-paths'])
        self.assertEqual(result, 1)
        self.assertIn('Ignoring extra model paths', output.getvalue())
        self.assertTrue((root / 'loras').is_dir())
        download.assert_not_called()


if __name__ == '__main__':
    unittest.main()
