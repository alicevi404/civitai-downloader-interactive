"""Offline tests for yes/no prompts and their default answers."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import civitai_download as cli


class PromptTests(unittest.TestCase):
    def ask(self, answer, default=False):
        output = io.StringIO()
        with mock.patch('builtins.input', return_value=answer) as prompt, \
                contextlib.redirect_stdout(output):
            result = cli.ask_yes_no('Continue?', default=default)
        return result, prompt.call_args.args[0], output.getvalue()

    def test_yes_and_no_are_case_insensitive(self):
        for text, expected in (('y', True), ('Y', True), ('yes', True),
                               ('YeS', True), ('n', False), ('NO', False),
                               ('  no  ', False)):
            with self.subTest(text=text):
                self.assertEqual(self.ask(text)[0], expected)

    def test_enter_uses_displayed_default(self):
        self.assertEqual(self.ask('', False)[:2], (False, 'Continue? [y/N]: '))
        self.assertEqual(self.ask('', True)[:2], (True, 'Continue? [Y/n]: '))
        self.assertFalse(self.ask('   ', False)[0])

    def test_invalid_answer_is_reprompted(self):
        with mock.patch('builtins.input', side_effect=['maybe', 'yes']) as prompt, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertTrue(cli.ask_yes_no('Continue?'))
        self.assertEqual(prompt.call_count, 2)
        self.assertIn('Please enter yes or no.', output.getvalue())

    def test_eof_cancels_instead_of_selecting_a_default(self):
        for default in (False, True):
            with self.subTest(default=default), \
                    mock.patch('builtins.input', side_effect=EOFError):
                with self.assertRaisesRegex(cli.SafeError, 'cancelled'):
                    cli.ask_yes_no('Continue?', default=default)

    def test_confirmation_accepts_lowercase_yes_and_enter_cancels(self):
        # End-to-end mocked transfer coverage lives in test_cli.py; the prompt
        # itself is tested above for both default and accepted spellings.
        self.assertTrue(self.ask('yes', False)[0])
        self.assertFalse(self.ask('', False)[0])


if __name__ == '__main__':
    unittest.main()
