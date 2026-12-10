"""Offline selection checks with synthetic metadata.

No test sends a network request or downloads a model.
"""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli

TOKEN = 'example-token-not-a-user-secret'
URL = 'https://civitai.com/models/4384/example-model?modelVersionId=6202'


def file_entry(file_id, name, file_type, size_kb, fmt, size, fp):
    return {
        'id': file_id,
        'name': name,
        'type': file_type,
        'sizeKB': size_kb,
        'metadata': {'format': fmt, 'size': size, 'fp': fp},
        'downloadUrl': 'https://civitai.com/api/download/models/6202?fileId=%d' % file_id,
    }


FILES = [
    file_entry(6461, 'ExampleModel_3.3_baked_vae_clipfix.ckpt', 'Model', 5844346.779296875, 'PickleTensor', 'full', 'fp16'),
    file_entry(6460, 'ExampleModel_3.3_baked_vae_clipfix_pruned-half.ckpt', 'Pruned Model', 3761850.560546875, 'PickleTensor', 'pruned', 'fp16'),
    file_entry(6459, 'ExampleModel_3.3_baked_vae_clipfix_pruned-half.safetensors', 'Pruned Model', 3761486.485351562, 'SafeTensor', 'pruned', 'fp16'),
    file_entry(6456, 'ExampleModel_3.3_baked_vae_clipfix.safetensors', 'Model', 5843977.801757812, 'SafeTensor', 'full', 'fp16'),
]
VERSION = {'id': 6202, 'modelId': 4384, 'name': '3.32 baked vae (clip fix)',
           'baseModel': 'SD 1.5', 'files': FILES}
MODEL = {'id': 4384, 'name': 'ExampleModel', 'type': 'Checkpoint',
         'modelVersions': [{'id': 128713, 'name': '8', 'baseModel': 'SD 1.5'}, VERSION]}


class Response:
    status = 200

    def __init__(self, obj):
        self.body = io.BytesIO(json.dumps(obj).encode('utf-8'))

    def getheader(self, name):
        return None

    def read(self, size=-1):
        return self.body.read(size)

    def close(self):
        self.body.close()


class MetadataClient:
    token = TOKEN

    def __init__(self):
        self.requests = []

    def open_metadata(self, url):
        return self.open(url)

    def open(self, url, headers=None):
        self.requests.append((url, headers))
        if url == cli.API_BASE + 'models/4384':
            return Response(MODEL)
        if url == cli.API_BASE + 'model-versions/6202':
            return Response(VERSION)
        raise AssertionError('Unexpected network request: ' + url)


class SelectionAdversarialTests(unittest.TestCase):
    def resolve(self, model_id, version_id, choices):
        client = MetadataClient()
        output = io.StringIO()
        with mock.patch('builtins.input', side_effect=choices), contextlib.redirect_stdout(output):
            model, version, file = cli.resolve_selection(client, model_id, version_id, TOKEN)
        return client, output.getvalue(), model, version, file

    def test_page_with_version_selects_exact_multi_file_entry(self):
        self.assertEqual(cli.parse_model_input(URL), (4384, 6202))
        client, output, model, version, file = self.resolve(4384, 6202, ['3'])
        self.assertEqual((model['id'], version['id'], file['id']), (4384, 6202, 6459))
        self.assertIn('Type: Checkpoint', output)
        self.assertIn('Base: SD 1.5', output)
        self.assertEqual(file['downloadUrl'], 'https://civitai.com/api/download/models/6202?fileId=6459')
        self.assertEqual([url for url, _ in client.requests], [
            cli.API_BASE + 'model-versions/6202', cli.API_BASE + 'models/4384'])

    def test_page_without_version_uses_chosen_version_and_chosen_file(self):
        self.assertEqual(cli.parse_model_input('https://civitai.com/models/4384/example-model'), (4384, None))
        client, output, _, version, file = self.resolve(4384, None, ['2', '4'])
        self.assertIn('Available versions:', output)
        self.assertEqual((version['id'], file['id']), (6202, 6456))
        self.assertEqual(file['downloadUrl'], 'https://civitai.com/api/download/models/6202?fileId=6456')
        self.assertEqual([url for url, _ in client.requests], [
            cli.API_BASE + 'models/4384', cli.API_BASE + 'model-versions/6202'])

    def test_download_uses_specific_selected_file_url_without_requesting_bytes(self):
        _, _, _, version, file = self.resolve(None, 6202, ['3'])
        class Stopped(Exception):
            pass
        class Intercept:
            token = TOKEN
            requested = None
            def open(self, url, headers=None):
                self.requested = (url, headers)
                raise Stopped()
        client = Intercept()
        with tempfile.TemporaryDirectory() as directory:
            dfd = cli.safe_dir(directory)
            try:
                with self.assertRaises(Stopped):
                    cli.download(client, dfd, version['id'], file)
            finally:
                os.close(dfd)
        self.assertEqual(client.requested, (file['downloadUrl'], {}))

    def test_version_must_belong_to_page(self):
        with self.assertRaisesRegex(cli.SafeError, 'does not belong'):
            cli.resolve_selection(MetadataClient(), 9999, 6202, TOKEN)


    def test_file_menu_includes_civitai_file_type_and_precision(self):
        _, output, _, _, _ = self.resolve(4384, 6202, ['3'])
        self.assertIn('Pruned Model', output)
        self.assertIn('fp16', output)


class FirstRunTests(unittest.TestCase):
    def main_with_mocked_selection(self, models_dir, choices):
        output = io.StringIO()
        with mock.patch.object(cli, 'obtain_token', return_value=TOKEN), \
             mock.patch.object(cli, 'select_nsfw_mode', return_value=False), \
             mock.patch.object(cli, 'resolve_selection', return_value=(MODEL, VERSION, FILES[2])), \
             mock.patch('builtins.input', side_effect=choices), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = cli.main(['--models-dir', str(models_dir)])
        return result, output.getvalue()


    def test_confirmation_shows_expanded_tilde_destination(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home) / 'example-comfyui' / 'models'
            root.mkdir(mode=0o700, parents=True)
            with mock.patch.dict(os.environ, {'HOME': home}):
                result, output = self.main_with_mocked_selection('~/example-comfyui/models', ['6202', '1', 'no'])
            self.assertEqual(result, 1)
            self.assertTrue((root / 'checkpoints').is_dir())
            self.assertIn(str(root), output)


    def test_missing_model_root_has_specific_diagnostic(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home) / 'example-comfyui' / 'models'
            result, output = self.main_with_mocked_selection(root, ['6202', '1'])
            self.assertEqual(result, 1)
            self.assertIn(str(root), output)
            self.assertIn('does not exist', output)

    def test_help_works_without_token_and_explains_models_dir(self):
        script = Path(cli.__file__).resolve()
        result = subprocess.run([sys.executable, '-B', str(script), '--help'],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--models-dir', result.stdout)
        self.assertIn('Existing model root', result.stdout)
        self.assertNotIn('token', result.stdout.lower())

    def test_source_parses_with_python_310_grammar(self):
        source = Path(cli.__file__).read_text(encoding='utf-8')
        ast.parse(source, filename=cli.__file__, feature_version=(3, 10))


if __name__ == '__main__':
    unittest.main()
