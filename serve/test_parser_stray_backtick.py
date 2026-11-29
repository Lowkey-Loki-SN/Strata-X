"""Upstream #4923 (05e60735e): one unpaired backtick in a sentence must not hide the tool calls that follow it in the same
paragraph; upstream #4702 (209dcadb3): a fence is closed only by a line of at least as many fence characters as opened it.

The inline-code bookkeeping counted backticks across the paragraph.  A model that wrote a tool name as inline code and
never closed it ("Let me use `run_commands to check.") left the count odd for the rest of the paragraph, so every later
`<tool_call>` at the start of a line was read as quoted inline code and stayed reasoning text.  An opener with prose after
it on its line is now a stray mark and is not carried into the next line; a backtick at the end of its line still opens a
span that goes on (`Use ` followed by the example on the next line), and a call written in one line of inline code or in a
fence is still text.  A ``` line inside a ```` fence no longer closes it, so a call quoted there stays text too.
serve/family_parsers.py tracks the same way (moex/tests/test_family_parsers.py's StrayBacktickAndTypes and
QwenEquivalence).

    python -m unittest serve.test_parser_stray_backtick
"""
import unittest

from serve.frontend import OutputParser

TOOLS = [{"name": "run_commands", "parameters": {"type": "object", "properties": {
    "commands": {"type": "array", "items": {"type": "string"}}}, "required": ["commands"]}}]

CALL = ('<tool_call>\n<function=run_commands>\n<parameter=commands>\n["ls"]\n</parameter>\n'
        '</function>\n</tool_call>')


def delivered(text, chunk=None, recover=False, thinking=True):
    """How many tool calls the parser delivers for `text`, whole (`chunk=None`) or streamed in `chunk`-sized pieces."""
    parser = OutputParser(thinking, list(TOOLS), stream_tools=True, recover=recover)
    events = []
    if chunk:
        for i in range(0, len(text), chunk):
            events += parser.feed(text[i:i + chunk])
    else:
        events = parser.feed(text)
    return [e.kind for e in events + parser.finish("stop")].count("tool_call")


class StrayBacktick(unittest.TestCase):
    def test_a_call_at_the_start_of_a_line_after_an_unpaired_backtick_is_a_call(self):
        heads = {
            "paired inline code": "Let me use `run_commands` to check.\n",
            "stray backtick": "Let me use `run_commands to check.\n",
            "stray backtick on an earlier line": "I should check the ls` output first.\nthen run it.\n",
        }
        for thinking in (True, False):
            for label, head in heads.items():
                text = head + CALL + "\n"
                with self.subTest(label, thinking=thinking):
                    for chunk in (None, 1, 7):
                        self.assertEqual(delivered(text, chunk=chunk, thinking=thinking), 1, f"pieces of {chunk}")
                    self.assertEqual(delivered(text, recover=True, thinking=thinking), 1, "tool_call_recovery on")

    def test_a_backtick_at_the_end_of_a_line_still_opens_inline_code(self):
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                self.assertEqual(delivered("Use `\n" + CALL + "\n", thinking=thinking), 0)
                # a backtick followed by a tag opens a span that goes on too
                self.assertEqual(delivered("say `<b>\n" + CALL + "\n</b>`\n", thinking=thinking), 0)

    def test_a_call_quoted_in_one_line_of_inline_code_stays_text(self):
        text = "The format is `" + CALL + "` and nothing else.\n"
        for chunk in (None, 1, 7):
            with self.subTest(chunk=chunk):
                self.assertEqual(delivered(text, chunk=chunk), 0)

    def test_a_call_inside_a_fence_stays_text(self):
        text = "Example:\n```\n" + CALL + "\n```\n"
        for chunk in (None, 1, 7):
            with self.subTest(chunk=chunk):
                self.assertEqual(delivered(text, chunk=chunk), 0)


class FenceLength(unittest.TestCase):
    def test_a_three_backtick_line_inside_a_four_backtick_fence_does_not_close_it(self):
        # the quoted call sits after an inner ``` line; only the call after the closing ```` is an act
        text = "Example:\n````\n```\n" + CALL + "\n```\n````\n" + CALL + "\n"
        for thinking in (True, False):
            for chunk in (None, 1, 7):
                with self.subTest(thinking=thinking, chunk=chunk):
                    self.assertEqual(delivered(text, chunk=chunk, thinking=thinking), 1)


if __name__ == "__main__":
    unittest.main()
