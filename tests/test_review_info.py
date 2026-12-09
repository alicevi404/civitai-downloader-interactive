"""Offline tests for the selected version's review information."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli


TOKEN = 'test-token-987654321'
WORDS = 'Trigger words (selected version):'
PERMISSIONS = 'Usage permissions (Civitai API; check model page and base-model terms):'
NO_CREDIT = '  Use without credit:'
COMMERCIAL = '  Commercial use (API values):'
DERIVATIVES = '  Share merges (API setting):'
DIFFERENT_LICENSE = '  Different merge permissions (raw API setting; only if merges can be shared):'
LABELS = (WORDS, PERMISSIONS, NO_CREDIT, COMMERCIAL, DERIVATIVES, DIFFERENT_LICENSE)


def render(model=None, version=None, token=TOKEN):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        cli.print_review_information(model if model is not None else {},
                                     version if version is not None else {}, token)
    return output.getvalue()


def words_section(output):
    return output.split(WORDS, 1)[1].split(PERMISSIONS, 1)[0].strip()


def line_value(output, label):
    lines = [line[len(label):].strip() for line in output.splitlines()
             if line.startswith(label)]
    if len(lines) != 1:
        raise AssertionError('Expected exactly one line for %r: %r' % (label, output))
    return lines[0]


def json_strings(text):
    # Decode complete JSON string literals so either ASCII-escaped or native
    # Unicode output is accepted, while broken quoting is not.
    return [json.loads(match.group()) for match in
            re.finditer(r'"(?:\\.|[^"\\])*"', text)]


class ReviewInformationTests(unittest.TestCase):
    def test_populated_labels_order_and_strict_booleans(self):
        model = {'allowNoCredit': True, 'allowCommercialUse': ['Image', 'Rent'],
                 'allowDerivatives': False, 'allowDifferentLicense': True}
        output = render(model, {'trainedWords': ['trigger-one', 'trigger two']})
        for label in LABELS:
            self.assertEqual(output.count(label), 1, output)
        self.assertEqual(sorted(output.index(label) for label in LABELS),
                         [output.index(label) for label in LABELS])
        self.assertEqual(json_strings(words_section(output)), ['trigger-one', 'trigger two'])
        self.assertEqual(line_value(output, NO_CREDIT), 'yes')
        self.assertEqual(line_value(output, DERIVATIVES), 'no')
        self.assertEqual(line_value(output, DIFFERENT_LICENSE), 'yes')
        commercial = line_value(output, COMMERCIAL)
        self.assertIn('Image', commercial)
        self.assertIn('Rent', commercial)

    def test_missing_and_none_are_not_provided(self):
        all_none = {'allowNoCredit': None, 'allowCommercialUse': None,
                    'allowDerivatives': None, 'allowDifferentLicense': None}
        for model, version in [({}, {}), (all_none, {'trainedWords': None})]:
            with self.subTest(model=model, version=version):
                output = render(model, version)
                self.assertEqual(words_section(output), 'not provided')
                for label in (NO_CREDIT, COMMERCIAL, DERIVATIVES, DIFFERENT_LICENSE):
                    self.assertEqual(line_value(output, label), 'not provided')

    def test_empty_and_false_are_not_missing(self):
        output = render({'allowNoCredit': False, 'allowCommercialUse': [],
                         'allowDerivatives': False, 'allowDifferentLicense': False},
                        {'trainedWords': []})
        self.assertEqual(words_section(output), 'none listed')
        self.assertEqual(line_value(output, COMMERCIAL), '[]')
        for label in (NO_CREDIT, DERIVATIVES, DIFFERENT_LICENSE):
            self.assertEqual(line_value(output, label), 'no')

    def test_malformed_types_are_unavailable_not_coerced(self):
        for value in ('one word', 0, True, {}, ['valid', 1], ['valid', None]):
            with self.subTest(field='trainedWords', value=value):
                self.assertEqual(words_section(render({}, {'trainedWords': value})),
                                 'unavailable (unexpected format)')
        for value in (False, True, 0, 1, {}, ['Image', 3], ['Image', None]):
            with self.subTest(field='allowCommercialUse', value=value):
                output = render({'allowCommercialUse': value})
                self.assertEqual(line_value(output, COMMERCIAL),
                                 'unavailable (unexpected format)')
        fields = (('allowNoCredit', NO_CREDIT), ('allowDerivatives', DERIVATIVES),
                  ('allowDifferentLicense', DIFFERENT_LICENSE))
        for field, label in fields:
            for value in (0, 1, 'true', 'false', [], {}):
                with self.subTest(field=field, value=value):
                    self.assertEqual(line_value(render({field: value}), label),
                                     'unavailable (unexpected format)')

    def test_commercial_string_and_array_are_reported_without_inference(self):
        for value, expected in [('UnfamiliarLicenseValue', ['UnfamiliarLicenseValue']),
                                (['Image', 'Rent', 'Future-API-Value'],
                                 ['Image', 'Rent', 'Future-API-Value'])]:
            with self.subTest(value=value):
                reported = line_value(render({'allowCommercialUse': value}), COMMERCIAL)
                for item in expected:
                    self.assertIn(item, reported)
                self.assertNotIn(reported.lower(), ('yes', 'no', 'allowed', 'prohibited'))

    def test_array_commercial_labels_are_explained_but_unknowns_and_scalars_are_not_inferred(self):
        output = render({'allowCommercialUse': ['Image', 'RentCivit', 'Rent', 'Sell', 'SellMerge', 'Future']})
        self.assertIn('Image = sell generated images', output)
        self.assertIn('RentCivit = use on Civitai generation service', output)
        self.assertIn('Rent = use on other generation services', output)
        self.assertIn('Sell = sell this model', output)
        self.assertIn('SellMerge = sell merges using this model', output)
        self.assertNotIn('Future =', output)
        for value in ('Sell', '{Image,RentCivit}', 'None', [], ['None']):
            with self.subTest(value=value):
                self.assertNotIn('Listed commercial labels:', render({'allowCommercialUse': value}))

    def test_raw_different_merge_flag_does_not_override_disabled_merge_sharing(self):
        output = render({'allowDerivatives': False, 'allowDifferentLicense': True})
        self.assertEqual(line_value(output, DERIVATIVES), 'no')
        self.assertEqual(line_value(output, DIFFERENT_LICENSE), 'yes')
        self.assertIn('only if merges can be shared', output)

    def test_words_are_limited_to_30_with_exact_overflow_disclosure(self):
        words = ['word-%03d' % i for i in range(43)]
        section = words_section(render({}, {'trainedWords': words}))
        self.assertEqual(json_strings(section), words[:30])
        self.assertIn('[... 13 more; see model page]', section)
        self.assertNotIn('word-030', section)
        at_limit = words_section(render({}, {'trainedWords': words[:30]}))
        self.assertEqual(json_strings(at_limit), words[:30])
        self.assertNotIn('more; see model page', at_limit)

    def test_long_sanitized_values_disclose_truncation(self):
        section = words_section(render({}, {'trainedWords': ['x' * 2000]}))
        self.assertIn('x' * 160, section)
        self.assertNotIn('x' * 161, section)
        self.assertIn('[truncated; see model page]', section)
        commercial = line_value(render({'allowCommercialUse': 'y' * 2000}), COMMERCIAL)
        self.assertNotIn('y' * 161, commercial)
        self.assertIn('[truncated; see model page]', commercial)
        at_limit = words_section(render({}, {'trainedWords': ['x' * 160]}))
        self.assertEqual(json_strings(at_limit), ['x' * 160])
        self.assertNotIn('[truncated; see model page]', at_limit)

    def test_escaped_and_multilingual_words_use_valid_json_quoting(self):
        words = ['portrait "画" \\ pose', 'café 日本語 🐈', 'line break? no']
        section = words_section(render({}, {'trainedWords': words}))
        self.assertEqual(json_strings(section), words)

    def test_hostile_controls_and_urls_are_neutralized_in_both_fields(self):
        hostile = 'start\x1b[31m\rINJECT\nNEXT\tend\u202e'
        url = 'https://example.invalid/private?x=1'
        output = render({'allowCommercialUse': [hostile, url]},
                        {'trainedWords': [hostile, url, 'HTTP://another.invalid/path']})
        self.assertNotIn('example.invalid', output)
        self.assertNotIn('another.invalid', output)
        self.assertNotIn('https://', output.lower())
        self.assertNotIn('http://', output.lower())
        self.assertTrue(any('redacted' in value for value in json_strings(words_section(output))))
        for char in output:
            if char != '\n':
                self.assertFalse(unicodedata.category(char).startswith('C'), repr(output))

    def test_percent_encoded_urls_are_redacted_in_words_and_commercial_values(self):
        url = 'https://encoded-example.invalid/private?key=example'
        encoded = ''.join('%%%02X' % ord(char) for char in url)
        # Cover encoded separators as well as fully encoded URLs and nested encoding.
        variants = ['https%3A%2F%2Fencoded-example.invalid%2Fprivate',
                    encoded, encoded.replace('%', '%25'),
                    encoded.replace('%', '%2525')]
        for variant in variants:
            for commercial in (variant, ['safe', variant]):
                with self.subTest(variant=variant, commercial=commercial):
                    output = render({'allowCommercialUse': commercial},
                                    {'trainedWords': [variant]})
                    self.assertNotIn(variant, output)
                    self.assertNotIn('encoded-example.invalid', output)
                    self.assertIn('redacted', words_section(output).lower())
                    self.assertIn('redacted', line_value(output, COMMERCIAL).lower())

    def test_literal_and_repeatedly_percent_encoded_tokens_are_redacted(self):
        encoded = ''.join('%%%02X' % ord(c) for c in TOKEN)
        variants = [TOKEN, encoded, encoded.replace('%', '%25'),
                    encoded.replace('%', '%2525'), encoded.replace('%', '%' + '25' * 20)]
        for index, variant in enumerate(variants):
            with self.subTest(encoding=index):
                sensitive = 'beforeSECRET' + variant + 'afterSECRET'
                output = render({'allowCommercialUse': sensitive}, {'trainedWords': [sensitive]})
                self.assertNotIn(TOKEN, output)
                self.assertNotIn(variant, output)
                self.assertNotIn('beforeSECRET', output)
                self.assertNotIn('afterSECRET', output)
                self.assertEqual(json_strings(words_section(output)), ['[redacted]'])
                self.assertIn('[redacted]', line_value(output, COMMERCIAL))
        # A secret after the visible length limit must not be partially printed.
        sensitive = 'z' * 200 + TOKEN
        self.assertEqual(json_strings(words_section(render({}, {'trainedWords': [sensitive]}))),
                         ['[redacted]'])
        output = render({'allowCommercialUse': ['safe', 'beforeSECRET' + encoded + 'afterSECRET']})
        self.assertIn('[redacted]', line_value(output, COMMERCIAL))
        self.assertNotIn('beforeSECRET', output)
        self.assertNotIn(encoded, output)

    def test_large_inputs_have_bounded_output(self):
        many_long_values = ['x' * 1000 for _ in range(2000)]
        output = render({'allowCommercialUse': many_long_values},
                        {'trainedWords': many_long_values})
        self.assertLess(len(output), 50000)
        self.assertIn('[... 1970 more; see model page]', words_section(output))

    def test_helper_does_not_write_files_or_modify_metadata(self):
        model = {'allowNoCredit': True, 'allowCommercialUse': ['Image']}
        version = {'trainedWords': ['one', 'two']}
        original_model, original_version = copy.deepcopy(model), copy.deepcopy(version)
        with mock.patch('builtins.open', side_effect=AssertionError('unexpected file open')), \
             mock.patch.object(os, 'open', side_effect=AssertionError('unexpected file open')):
            render(model, version)
        self.assertEqual(model, original_model)
        self.assertEqual(version, original_version)


class SelectionReviewTests(unittest.TestCase):
    def test_numeric_version_uses_its_words_and_parent_permissions(self):
        version = {'id': 22, 'modelId': 12, 'name': 'Second',
                   'trainedWords': ['version-specific'],
                   'files': [{'id': 30, 'name': 'example.safetensors',
                              'downloadUrl': 'https://civitai.com/api/download/models/22'}]}
        model = {'id': 12, 'name': 'Example', 'type': 'LORA', 'allowNoCredit': False}
        client = mock.Mock(nsfw=False)
        output = io.StringIO()
        with mock.patch.object(cli, 'api_json', side_effect=[version, model]) as api, \
             mock.patch('builtins.input', return_value='1'), contextlib.redirect_stdout(output):
            result = cli.resolve_selection(client, None, 22, TOKEN)
        self.assertEqual(result, (model, version, version['files'][0]))
        self.assertEqual([call.args[1] for call in api.call_args_list],
                         ['model-versions/22', 'models/12'])
        self.assertEqual(json_strings(words_section(output.getvalue())), ['version-specific'])
        self.assertEqual(line_value(output.getvalue(), NO_CREDIT), 'no')

    def test_mismatched_model_version_prints_no_review(self):
        output = io.StringIO()
        with mock.patch.object(cli, 'api_json', return_value={'id': 22, 'modelId': 13}), \
             contextlib.redirect_stdout(output), self.assertRaises(cli.SafeError):
            cli.resolve_selection(mock.Mock(nsfw=False), 12, 22, TOKEN)
        self.assertNotIn(WORDS, output.getvalue())
        self.assertNotIn(PERMISSIONS, output.getvalue())

    def test_selected_version_words_and_existing_nsfw_marker_once(self):
        model = {'id': 12, 'name': 'Example', 'type': 'Checkpoint',
                 'allowNoCredit': True,
                 'modelVersions': [
                     {'id': 21, 'name': 'First', 'baseModel': 'SD',
                      'trainedWords': ['first-version-only']},
                     {'id': 22, 'name': 'Second', 'baseModel': 'SD',
                      'trainedWords': ['stale-list-entry']}]}
        version = {'id': 22, 'modelId': 12, 'name': 'Second', 'baseModel': 'SD',
                   'trainedWords': ['chosen-version-word'],
                   'files': [{'id': 30, 'name': 'example.safetensors',
                              'downloadUrl': 'https://civitai.red/api/download/models/22'}]}
        client = mock.Mock(nsfw=True)
        output = io.StringIO()
        with mock.patch.object(cli, 'api_json', side_effect=[model, version]) as api, \
             mock.patch('builtins.input', side_effect=['2', '1']), \
             contextlib.redirect_stdout(output):
            selected_model, selected_version, selected_file = cli.resolve_selection(client, 12, None, TOKEN)
        text = output.getvalue()
        self.assertIs(selected_model, model)
        self.assertIs(selected_version, version)
        self.assertEqual(selected_file['id'], 30)
        self.assertEqual([call.args[1] for call in api.call_args_list],
                         ['models/12', 'model-versions/22'])
        self.assertEqual(json_strings(words_section(text)), ['chosen-version-word'])
        self.assertNotIn('first-version-only', text)
        self.assertNotIn('stale-list-entry', text)
        self.assertEqual(text.count('NSFW MODE'), 1)
        lines = text.splitlines()
        review_index = next(i for i, line in enumerate(lines) if line.startswith('Model:'))
        self.assertIn('NSFW MODE', lines[review_index])
        self.assertTrue(lines[review_index + 1].startswith(WORDS))
        self.assertEqual(line_value(text, NO_CREDIT), 'yes')


if __name__ == '__main__':
    unittest.main()
