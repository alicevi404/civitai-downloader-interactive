"""Offline, CLI-level tests for preparing and running a model download queue."""
import contextlib
import io
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli


TOKEN = 'synthetic-private-token-queue-8675309'
ENCODED_TOKEN = ''.join('%%%02X' % ord(c) for c in TOKEN)
NESTED_TOKEN = ENCODED_TOKEN.replace('%', '%25')


def selection(number, kind='LORA'):
    model = {'id': number + 10000, 'name': 'Model-%d' % number, 'type': kind,
             'allowNoCredit': True, 'allowCommercialUse': ['Image'],
             'allowDerivatives': False, 'allowDifferentLicense': False}
    version = {'id': number, 'modelId': model['id'], 'name': 'Version-%d' % number,
               'baseModel': 'SDXL', 'trainedWords': ['trigger-%d' % number]}
    file = {'id': number + 20000, 'name': 'file-%d.safetensors' % number,
            'type': 'Model', 'metadata': {'format': 'SafeTensor'},
            'downloadUrl': 'https://civitai.com/api/download/models/%d' % number}
    version['files'] = [file]
    return model, version, file


def directory_fds(directory):
    """Return open descriptors pointing inside this test's private directory."""
    result = set()
    for name in os.listdir('/proc/self/fd'):
        try:
            target = os.readlink('/proc/self/fd/' + name)
        except FileNotFoundError:
            continue  # listdir's own descriptor has already been closed
        if target == str(directory) or target.startswith(str(directory) + '/'):
            result.add((name, target))
    return result


class QueueCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.root = self.home / 'models'
        self.root.mkdir(mode=0o700)
        self.out = io.StringIO()
        self.prompts = []
        self.resolved = []
        self.transfers = []
        self.network = []
        self.unexpected = []
        self.confirmed = False
        self.kind = {}
        self.resolve_override = None
        self.download_override = None
        self.on_confirmation = None
        self.nsfw = False

        patches = [
            mock.patch.dict(os.environ, {'HOME': str(self.home)}),
            mock.patch.object(cli.Path, 'home', return_value=self.home),
            # Parsing YAML and performing real transfers are covered elsewhere.
            mock.patch.object(cli.comfy_extra_paths, 'yaml', cli.comfy_extra_paths.yaml or object()),
            mock.patch.object(cli, 'tqdm', cli.tqdm or object()),
            mock.patch.object(cli, 'obtain_token', return_value=TOKEN),
            mock.patch.object(cli, 'select_nsfw_mode', side_effect=lambda _explicit: self.nsfw),
            mock.patch.object(cli, 'discover_model_roots', return_value=[]),
            mock.patch.object(socket, 'getaddrinfo', side_effect=AssertionError('network forbidden')),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def resolver(self, client, model_id, version_id, token, **_kwargs):
        self.resolved.append((model_id, version_id))
        if self.resolve_override is not None:
            overridden = self.resolve_override(client, model_id, version_id, token)
            if overridden is not None:
                return overridden
        number = version_id if version_id is not None else model_id + 1000
        return selection(number, self.kind.get(number, 'LORA'))

    def transfer(self, client, dirfd, version_id, file):
        self.transfers.append((version_id, file['name'], self.confirmed))
        if self.download_override is not None:
            return self.download_override(client, dirfd, version_id, file)
        # Never overwrite: the queue must skip an already-present filename.
        fd = os.open(file['name'], os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                     0o600, dir_fd=dirfd)
        try:
            os.write(fd, ('bytes-%d' % version_id).encode())
        finally:
            os.close(fd)

    def run_cli(self, answers, args=None, *, real_resolver=False):
        remaining = list(answers)
        owner = self

        class DummyClient:
            def __init__(self, token, *, nsfw=False):
                self.token, self.nsfw = token, nsfw
            def open(self, *args, **kwargs):
                owner.network.append(('file', args, kwargs))
                raise AssertionError('unexpected file transfer')
            def open_metadata(self, *args, **kwargs):
                owner.network.append(('metadata', args, kwargs))
                raise AssertionError('unexpected metadata request')

        def reply(prompt=''):
            self.prompts.append((prompt, len(self.out.getvalue())))
            # Match real input(), which writes its prompt to standard output.
            print(prompt, end='', flush=True)
            if not remaining:
                self.unexpected.append(prompt)
                raise EOFError('unscripted prompt')
            answer = remaining.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            if callable(answer):
                answer = answer()
            if self.is_confirmation(prompt):
                if self.on_confirmation is not None:
                    self.on_confirmation()
                self.confirmed = answer.strip().lower() in ('y', 'yes')
            return answer

        argv = args if args is not None else ['--models-dir', str(self.root), '--ignore-extra-paths']
        initial_fds = directory_fds(self.home)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, 'SecureClient', DummyClient))
            if not real_resolver:
                stack.enter_context(mock.patch.object(cli, 'resolve_selection', side_effect=self.resolver))
            stack.enter_context(mock.patch.object(cli, 'download', side_effect=self.transfer))
            stack.enter_context(mock.patch('builtins.input', side_effect=reply))
            stack.enter_context(contextlib.redirect_stdout(self.out))
            stack.enter_context(contextlib.redirect_stderr(self.out))
            result = cli.main(argv)
        self.assertEqual(remaining, [], 'unused scripted answers; output: ' + self.out.getvalue())
        self.assertEqual(self.unexpected, [], 'unexpected prompt; output: ' + self.out.getvalue())
        self.assertEqual(self.network, [], 'test attempted a network request')
        self.assertEqual(directory_fds(self.home), initial_fds, 'directory file descriptors leaked')
        return result, self.out.getvalue()

    @staticmethod
    def is_confirmation(prompt):
        return ('download' in prompt.lower() and bool(re.search(r'\[[yYnN]/[yYnN]\]', prompt)))

    def confirmations(self):
        return [(p, pos) for p, pos in self.prompts if self.is_confirmation(p)]

    def assert_item_diagnostic(self, text, number):
        # Accept different labels and separators without relying on internal helpers.
        pattern = (r'(?im)(?:\b(?:item|entry)\s*(?:#|number\s*)?%d\b|'
                   r'^\s*(?:\[\s*%d\s*\]|#?%d[.):]))' % (number, number, number))
        self.assertRegex(text, pattern)

    def test_mixed_input_forms_have_one_aggregate_review_before_any_download(self):
        self.nsfw = True
        result, output = self.run_cli([
            ' https://civitai.com/models/1/example , https://civitai.red/models/2?modelVersionId=202 , 303 ',
            '', '', '', 'yes'])
        self.assertEqual(result, 0, output)
        self.assertEqual(self.resolved, [(1, None), (2, 202), (None, 303)])
        self.assertEqual([t[0] for t in self.transfers], [1001, 202, 303])
        self.assertTrue(all(t[2] for t in self.transfers))
        confirmations = self.confirmations()
        self.assertEqual(len(confirmations), 1, output)
        self.assertIn('[y/N]', confirmations[0][0])
        # The review must follow the last destination selection, not merely the
        # earlier per-item menus, and must be complete before confirmation.
        last_choice = self.prompts[-2]
        review = output[last_choice[1] + len(last_choice[0]):confirmations[0][1]]
        for number in (1001, 202, 303):
            for text in ('Model-%d' % number, 'Version-%d' % number,
                         'file-%d.safetensors' % number, 'trigger-%d' % number):
                self.assertIn(text, review)
        self.assertIn(str(self.root / 'loras'), review)
        self.assertGreaterEqual(review.count('Usage permissions'), 3)
        self.assertEqual(review.count('NSFW MODE'), 3)
        self.assertNotIn('\x1b', review)  # redirected output is plain
        self.assertNotIn(TOKEN, output)

        # Quote a URL when a comma and the next ID could be part of its query.
        case = QueueCLITests(methodName='runTest')
        case.setUp()
        try:
            result, text = case.run_cli(['"https://civitai.com/models/1?utm_source=gallery",102',
                                         '', '', 'yes'])
            self.assertEqual(result, 0, text)
            self.assertEqual(case.resolved, [(1, None), (None, 102)])
            self.assertEqual([t[0] for t in case.transfers], [1001, 102])
        finally:
            case.doCleanups()

    def test_actual_version_and_file_menus_run_for_each_applicable_entry(self):
        model1, version1, file1 = selection(112)
        model1['id'] = 12
        version1['modelId'] = 12
        model1['modelVersions'] = [{'id': 111, 'name': 'Earlier'}, version1]
        other_file = dict(file1, id=21111, name='unchosen.safetensors')
        version1['files'] = [other_file, file1]
        model2, version2, file2 = selection(202)
        model2['id'] = 13
        version2['modelId'] = 13
        model3, version3, file3 = selection(303)
        metadata = {'models/12': model1, 'model-versions/112': version1,
                    'models/13': model2, 'model-versions/202': version2,
                    'models/%d' % model3['id']: model3, 'model-versions/303': version3}
        def api(_client, path, **_kwargs):
            return metadata[path]
        with mock.patch.object(cli, 'api_json', side_effect=api):
            result, output = self.run_cli([
                'https://civitai.com/models/12,https://civitai.red/models/13?versionId=202,303',
                '2', '2', '', '1', '', '1', '', 'no'], real_resolver=True)
        self.assertNotEqual(result, 0, output)
        self.assertEqual(len(self.confirmations()), 1, output)
        self.assertEqual(self.transfers, [])
        self.assertIn('Available versions', output)
        self.assertGreaterEqual(output.count('Available files'), 3)
        final_review_start = self.prompts[-2][1] + len(self.prompts[-2][0])
        review = output[final_review_start:self.confirmations()[0][1]]
        for value in (model1['name'], version1['name'], file1['name'],
                      model2['name'], version2['name'], file2['name'],
                      model3['name'], version3['name'], file3['name']):
            self.assertIn(value, review)
        self.assertNotIn('unchosen.safetensors', review)

    def test_single_input_enter_or_no_cancels_without_transfer(self):
        for answer in ('', 'no'):
            with self.subTest(answer=answer):
                # A fresh instance prevents state from one run affecting another.
                case = QueueCLITests(methodName='runTest')
                case.setUp()
                try:
                    result, output = case.run_cli(['101', '', answer])
                    self.assertNotEqual(result, 0, output)
                    self.assertEqual(case.transfers, [])
                    self.assertEqual(len(case.confirmations()), 1)
                    self.assertIn('[y/N]', case.confirmations()[0][0])
                    self.assertNotIn(TOKEN, output)
                finally:
                    case.doCleanups()

    def test_invalid_middle_item_is_reported_and_other_items_continue(self):
        result, output = self.run_cli(['101, definitely-not-a-url, 102', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [(None, 101), (None, 102)])
        self.assertEqual([t[0] for t in self.transfers], [101, 102])
        self.assert_item_diagnostic(output, 2)
        self.assertEqual(len(self.confirmations()), 1)

    def test_empty_elements_are_rejected_not_silently_ignored(self):
        for payload in (',101,102', '101,  ,102', '101,102,'):
            with self.subTest(payload=payload):
                case = QueueCLITests(methodName='runTest')
                case.setUp()
                try:
                    result, output = case.run_cli([payload])
                    self.assertNotEqual(result, 0, output)
                    self.assertEqual(case.resolved, [])
                    self.assertEqual(case.transfers, [])
                    self.assertEqual(case.confirmations(), [])
                    self.assertRegex(output.lower(), r'empty|invalid|required|enter')
                finally:
                    case.doCleanups()

    def test_wholly_empty_input_is_invalid_and_does_not_download(self):
        result, output = self.run_cli(['   '])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [])
        self.assertEqual(self.transfers, [])
        self.assertEqual(self.confirmations(), [])

    def test_queue_limit_accepts_maximum_and_rejects_one_more(self):
        limit = getattr(cli, 'MAX_QUEUE_ITEMS', 32)
        self.assertIsInstance(limit, int)
        self.assertGreater(limit, 0)
        inputs = ','.join(str(i) for i in range(1001, 1001 + limit))
        result, output = self.run_cli([inputs] + [''] * limit + ['no'])
        self.assertNotEqual(result, 0, output)  # final default-no cancellation
        self.assertEqual(len(self.resolved), limit)
        self.assertEqual(self.transfers, [])
        self.assertEqual(len(self.confirmations()), 1)

        case = QueueCLITests(methodName='runTest')
        case.setUp()
        try:
            too_many = ','.join(str(i) for i in range(1001, 1002 + limit))
            result, output = case.run_cli([too_many])
            self.assertNotEqual(result, 0, output)
            self.assertEqual(case.resolved, [])
            self.assertEqual(case.transfers, [])
            self.assertEqual(case.confirmations(), [])
            self.assertRegex(output.lower(), r'limit|too many|maximum|at most')
        finally:
            case.doCleanups()

    def test_preparation_error_is_numbered_and_does_not_stop_later_items(self):
        def fail_middle(_client, _model_id, version_id, _token):
            if version_id == 102:
                raise cli.SafeError('synthetic metadata problem')
        self.resolve_override = fail_middle
        result, output = self.run_cli(['101,102,103', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [(None, 101), (None, 102), (None, 103)])
        self.assertEqual([t[0] for t in self.transfers], [101, 103])
        self.assert_item_diagnostic(output, 2)
        self.assertEqual(len(self.confirmations()), 1)

    def test_first_download_failure_is_reported_then_next_item_runs(self):
        for exception_type in (OSError, cli.SafeError):
            with self.subTest(exception_type=exception_type):
                case = QueueCLITests(methodName='runTest')
                case.setUp()
                try:
                    def fail_first(_client, dirfd, version_id, file):
                        if version_id == 101:
                            raise exception_type('synthetic failure')
                        fd = os.open(file['name'], os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                                     0o600, dir_fd=dirfd)
                        os.close(fd)
                    case.download_override = fail_first
                    result, output = case.run_cli(['101,102', '', '', 'yes'])
                    self.assertNotEqual(result, 0, output)
                    self.assertEqual([t[0] for t in case.transfers], [101, 102])
                    case.assert_item_diagnostic(output, 1)
                    self.assertTrue((case.root / 'loras/file-102.safetensors').is_file())
                    self.assertTrue(all(t[2] for t in case.transfers))
                finally:
                    case.doCleanups()

    def test_unexpected_download_error_stops_remaining_items(self):
        self.download_override = lambda *_args: (_ for _ in ()).throw(RuntimeError('unexpected'))
        result, output = self.run_cli(['101,102', '', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual([t[0] for t in self.transfers], [101])
        self.assertIn('not attempted', output.lower())

    def test_existing_file_is_skipped_without_overwriting_or_causing_failure(self):
        target = self.root / 'loras'
        target.mkdir(mode=0o700)
        existing = target / 'file-101.safetensors'
        existing.write_bytes(b'original')
        result, output = self.run_cli(['101,102', '', '', 'yes'])
        self.assertEqual(result, 0, output)
        self.assertEqual(existing.read_bytes(), b'original')
        self.assertEqual([t[0] for t in self.transfers], [102])
        self.assertIn('skip', output.lower())
        self.assertEqual(len(self.confirmations()), 1)

    def test_all_existing_items_skip_without_confirmation(self):
        target = self.root / 'loras'
        target.mkdir(mode=0o700)
        for number in (101, 102):
            (target / ('file-%d.safetensors' % number)).write_bytes(b'unchanged')
        result, output = self.run_cli(['101,102', '', ''])
        self.assertEqual(result, 0, output)
        self.assertEqual(self.transfers, [])
        self.assertEqual(self.confirmations(), [])
        self.assertIn('skip', output.lower())
        self.assertEqual((target / 'file-101.safetensors').read_bytes(), b'unchanged')
        self.assertEqual((target / 'file-102.safetensors').read_bytes(), b'unchanged')

    def test_duplicate_queue_entries_do_not_overwrite_or_count_as_failure(self):
        result, output = self.run_cli(['101,101,102', '', '', '', 'yes'])
        self.assertEqual(result, 0, output)
        self.assertEqual([t[0] for t in self.transfers], [101, 102])
        self.assertEqual((self.root / 'loras/file-101.safetensors').read_bytes(), b'bytes-101')
        self.assertEqual(len(self.confirmations()), 1)
        self.assertIn('skip', output.lower())

    def test_eof_during_preparation_stops_instead_of_trying_later_items(self):
        result, output = self.run_cli(['101,102', EOFError()])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [(None, 101)])
        self.assertEqual(self.transfers, [])
        self.assertEqual(self.confirmations(), [])
        self.assertRegex(output.lower(), r'cancel|ended|interrupt')

    def test_empty_manual_destination_cancels_instead_of_continuing_queue(self):
        manual_choice = str(len(cli.MODEL_CATEGORIES) + 1)
        result, output = self.run_cli(['101,102', manual_choice, ''])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [(None, 101)])
        self.assertEqual(self.transfers, [])
        self.assertEqual(self.confirmations(), [])
        self.assertRegex(output.lower(), r'cancel|ended|interrupt')

    def test_eof_at_final_confirmation_does_not_transfer(self):
        result, output = self.run_cli(['101,102', '', '', EOFError()])
        self.assertNotEqual(result, 0, output)
        self.assertEqual(self.resolved, [(None, 101), (None, 102)])
        self.assertEqual(len(self.confirmations()), 1)
        self.assertEqual(self.transfers, [])

    def test_interrupt_during_download_stops_queue_and_closes_descriptors(self):
        def interrupt(*_args):
            raise KeyboardInterrupt()
        self.download_override = interrupt
        result, output = self.run_cli(['101,102', '', '', 'yes'])
        self.assertEqual(result, 130, output)
        self.assertEqual([t[0] for t in self.transfers], [101])
        self.assertRegex(output.lower(), r'interrupt|cancel')

    def test_root_chosen_once_across_categories_and_manual_destination_remains_available(self):
        manual = self.home / 'manual'
        manual.mkdir(mode=0o700)
        self.kind[102] = 'Checkpoint'
        manual_choice = str(len(cli.MODEL_CATEGORIES) + 1)
        result, output = self.run_cli(['101,102,103', '', str(self.root), '',
                                       manual_choice, str(manual), 'yes'], args=['--ignore-extra-paths'])
        self.assertEqual(result, 0, output)
        self.assertEqual([t[0] for t in self.transfers], [101, 102, 103])
        self.assertTrue((self.root / 'loras/file-101.safetensors').is_file())
        self.assertTrue((self.root / 'checkpoints/file-102.safetensors').is_file())
        self.assertTrue((manual / 'file-103.safetensors').is_file())
        root_prompts = [p for p, _ in self.prompts if 'model root' in p.lower()]
        self.assertEqual(len(root_prompts), 1, output)
        review = output[self.prompts[-2][1] + len(self.prompts[-2][0]):self.confirmations()[0][1]]
        for path in (self.root / 'loras', self.root / 'checkpoints', manual):
            self.assertIn(str(path), review)

    def test_destination_swapped_or_permissions_changed_after_review_is_refused(self):
        for change in ('symlink', 'replacement', 'permissions'):
            with self.subTest(change=change):
                case = QueueCLITests(methodName='runTest')
                case.setUp()
                try:
                    case.kind[102] = 'Checkpoint'
                    destination = case.root / 'loras'
                    outside = case.home / 'outside'
                    outside.mkdir(mode=0o700)
                    def swap():
                        if change == 'permissions':
                            destination.chmod(0o777)
                        else:
                            destination.rename(case.home / 'old-loras')
                            if change == 'symlink':
                                destination.symlink_to(outside, target_is_directory=True)
                            else:
                                destination.mkdir(mode=0o700)
                    case.on_confirmation = swap
                    result, output = case.run_cli(['101,102', '', '', 'yes'])
                    self.assertNotEqual(result, 0, output)
                    self.assertEqual([t[0] for t in case.transfers], [102])
                    self.assert_item_diagnostic(output, 1)
                    self.assertEqual(list(outside.iterdir()), [])
                    self.assertFalse((case.home / 'old-loras/file-101.safetensors').exists())
                    self.assertFalse((destination / 'file-101.safetensors').exists())
                    self.assertTrue((case.root / 'checkpoints/file-102.safetensors').is_file())
                finally:
                    case.doCleanups()

    def test_known_duplicate_created_after_review_is_skipped_before_transfer(self):
        self.kind[102] = 'Checkpoint'
        extra = self.home / 'extra-loras'
        extra.mkdir(mode=0o700)
        config = self.home / 'paths.yaml'
        config.write_text('extra:\n  loras: %s\n' % extra, encoding='utf-8')
        duplicate = extra / 'file-101.safetensors'
        self.on_confirmation = lambda: duplicate.write_bytes(b'other location')
        args = ['--models-dir', str(self.root), '--extra-model-paths-config', str(config)]
        configured = {'loras': [(str(extra), False)]}
        with mock.patch.object(cli.comfy_extra_paths, 'load_extra_model_paths', return_value=configured):
            result, output = self.run_cli(['101,102', '', '1', '', 'yes'], args=args)
        self.assertEqual(result, 0, output)
        self.assertEqual([t[0] for t in self.transfers], [102])
        self.assertEqual(duplicate.read_bytes(), b'other location')
        self.assertFalse((self.root / 'loras/file-101.safetensors').exists())
        self.assertIn('skip', output.lower())

    def test_token_and_encoded_token_are_not_leaked_in_metadata_or_errors(self):
        def sensitive(client, model_id, version_id, token):
            if version_id == 101:
                raise cli.SafeError('raw ' + TOKEN + ' nested ' + NESTED_TOKEN)
            model, version, file = selection(version_id)
            version['trainedWords'] = [ENCODED_TOKEN, NESTED_TOKEN, TOKEN]
            model['allowCommercialUse'] = [ENCODED_TOKEN]
            return model, version, file
        self.resolve_override = sensitive
        def fail_transfer(*_args):
            raise OSError('exception ' + TOKEN + ' ' + ENCODED_TOKEN + ' https://example.invalid/private')
        self.download_override = fail_transfer
        result, output = self.run_cli(['101,102', '', 'yes'])
        self.assertNotEqual(result, 0, output)
        self.assertEqual([t[0] for t in self.transfers], [102])
        self.assert_item_diagnostic(output, 1)
        self.assert_item_diagnostic(output, 2)
        for secret in (TOKEN, ENCODED_TOKEN, NESTED_TOKEN, 'example.invalid/private'):
            self.assertNotIn(secret, output)


if __name__ == '__main__':
    unittest.main()
