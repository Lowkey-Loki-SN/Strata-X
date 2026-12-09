"""serve/test_ling3.py - unit tests for Ling-3.1-flash (bailingmoe3) family spec,
Jinja chat template, streaming Ling3Syntax parser, bailingmoe2 pre-tokenizer,
and quant_check support."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import families, family_parsers, quant_check  # noqa: E402
import strata_tokenizer_families as stf  # noqa: E402


def _collect(events):
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
    starts = [e.call.name for e in events if e.kind == "tool_start"]
    args = [e.text for e in events if e.kind == "tool_args"]
    return reasoning, content, calls, starts, args


class Ling3FamilyTests(unittest.TestCase):
    def test_family_spec_registered(self):
        spec = families.get("ling3")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.arch, "bailingmoe3")
        self.assertEqual(spec.pre, "bailingmoe2")
        self.assertEqual(spec.n_vocab, 157184)
        self.assertEqual(spec.bos_id, 156891)
        self.assertEqual(spec.eos_ids, (156895, 156892))
        self.assertEqual(spec.turn_token_ids, (157151,))
        self.assertTrue(spec.full_vocab)
        self.assertTrue(spec.thinking_default)
        self.assertEqual(spec.default_sampling, {"temperature": 1.0, "top_p": 0.95, "top_k": 0})
        self.assertEqual(spec.parser_name, "ling3")

    def test_thinking_kwargs(self):
        spec = families.get("ling3")
        self.assertTrue(spec.thinking_on({}))
        self.assertEqual(spec.thinking_kwargs({}), {"enable_thinking": True})
        self.assertFalse(spec.thinking_on({"enable_thinking": False}))
        self.assertEqual(spec.thinking_kwargs({"enable_thinking": False}), {"enable_thinking": False})
        self.assertFalse(spec.thinking_on({"reasoning_effort": "none"}))
        self.assertFalse(spec.thinking_on({"reasoning_effort": "off"}))
        self.assertFalse(spec.thinking_on({"reasoning_effort": "disabled"}))

    def test_template_rendering(self):
        spec = families.get("ling3")
        tmpl = spec.load_template()
        self.assertTrue(tmpl.caps["supports_tools"])
        self.assertTrue(tmpl.caps["supports_tool_calls"])
        self.assertTrue(tmpl.caps["supports_system_role"])

        prompt_on = tmpl.render([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
        ], enable_thinking=True)
        self.assertIn("<role>SYSTEM</role>Be concise.\ndetailed thinking on<|role_end|>", prompt_on)
        self.assertIn("<role>HUMAN</role>What is 2+2?<|role_end|>", prompt_on)
        self.assertTrue(prompt_on.endswith("<role>ASSISTANT</role>\n<think>"))

        prompt_off = tmpl.render([{"role": "user", "content": "Hi"}], enable_thinking=False)
        self.assertIn("<role>SYSTEM</role>detailed thinking off<|role_end|>", prompt_off)
        self.assertTrue(prompt_off.endswith("<role>ASSISTANT</role>\n<think></think>"))

    def test_template_tools_and_history(self):
        spec = families.get("ling3")
        tmpl = spec.load_template()
        tools = [{
            "name": "get_weather",
            "description": "Look up weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }]
        msgs = [
            {"role": "user", "content": "Weather in Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny 22C"},
        ]
        rendered = tmpl.render(msgs, tools=tools, enable_thinking=True)
        self.assertIn("<tools>", rendered)
        self.assertIn("get_weather", rendered)
        self.assertIn("<role>ASSISTANT</role>\n<think>Need weather tool.</think>", rendered)
        self.assertIn("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>", rendered)
        self.assertIn("<role>OBSERVATION</role>\n<tool_response>\nSunny 22C\n</tool_response><|role_end|>", rendered)


class Ling32FamilyTests(unittest.TestCase):
    def test_family_spec_registered(self):
        spec = families.get("ling32")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.arch, "bailingmoe3")
        self.assertEqual(spec.pre, "bailingmoe2")
        self.assertEqual(spec.tokenizer_dir, "ling32")
        self.assertEqual(spec.template_file, "ling32.jinja")
        self.assertEqual(spec.n_vocab, 157184)
        self.assertEqual(spec.bos_id, 156891)
        self.assertEqual(spec.eos_ids, (156895, 156892))
        self.assertEqual(spec.turn_token_ids, (157151,))
        self.assertTrue(spec.full_vocab)
        self.assertTrue(spec.thinking_default)
        self.assertEqual(spec.default_sampling, {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(spec.parser_name, "ling3")

    def test_template_rendering_and_32_differences(self):
        spec = families.get("ling32")
        tmpl = spec.load_template()
        self.assertTrue(tmpl.caps["supports_tools"])
        self.assertTrue(tmpl.caps["supports_tool_calls"])
        self.assertTrue(tmpl.caps["supports_system_role"])

        # Conditional system newline: trailing '\n' is not doubled
        p_nl = tmpl.render([
            {"role": "system", "content": "Be concise.\n"},
            {"role": "user", "content": "Hi"},
        ], enable_thinking=True)
        self.assertIn("<role>SYSTEM</role>Be concise.\ndetailed thinking on<|role_end|>", p_nl)
        self.assertNotIn("Be concise.\n\ndetailed thinking on", p_nl)

        # Past multi-arg tool call: '\n<arg_key>' before every key, content.rstrip('\n'), JSON-string args
        tools = [{
            "name": "add",
            "description": "Add two numbers",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        }]
        msgs = [
            {"role": "user", "content": "Add 2 and 3"},
            {
                "role": "assistant",
                "content": "Calling add.\n",
                "reasoning_content": "Use add tool.",
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "5"},
            {"role": "developer", "content": "Check units."},
        ]
        rendered = tmpl.render(msgs, tools=tools, enable_thinking=True)
        self.assertIn("Calling add.\n<tool_call>add\n<arg_key>a</arg_key>\n<arg_value>2</arg_value>\n<arg_key>b</arg_key>\n<arg_value>3</arg_value>\n</tool_call>", rendered)
        # Unknown roles are preserved verbatim as <role>ROLE</role>
        self.assertIn("<role>developer</role>Check units.<|role_end|>", rendered)
        self.assertTrue(rendered.endswith("<role>ASSISTANT</role>\n<think>"))


class Ling3ParserTests(unittest.TestCase):
    def _run_whole_and_char(self, text, thinking=True, tools=None, stream_tools=True, reason=None):
        p_whole = family_parsers.make_parser("ling3", thinking=thinking, tools=tools, stream_tools=stream_tools)
        ev_whole = p_whole.feed(text) + p_whole.finish(reason)

        p_char = family_parsers.make_parser("ling3", thinking=thinking, tools=tools, stream_tools=stream_tools)
        ev_char = []
        for ch in text:
            ev_char += p_char.feed(ch)
        ev_char += p_char.finish(reason)

        self.assertEqual(_collect(ev_whole), _collect(ev_char))
        return _collect(ev_char)

    def test_thinking_and_content(self):
        # Generation prompt already opened <think> when thinking=True
        raw = "Step 1: 17 * 23 = 391.</think>The answer is 391."
        r, c, calls, starts, args = self._run_whole_and_char(raw, thinking=True)
        self.assertEqual(r, "Step 1: 17 * 23 = 391.")
        self.assertEqual(c, "The answer is 391.")
        self.assertEqual(calls, [])
        self.assertEqual(starts, [])
        self.assertEqual(args, [])

    def test_thinking_off_content_only(self):
        raw = "The answer is 4."
        r, c, calls, _, _ = self._run_whole_and_char(raw, thinking=False)
        self.assertEqual(r, "")
        self.assertEqual(c, "The answer is 4.")
        self.assertEqual(calls, [])

    def test_parallel_tool_calls(self):
        tools = [{"name": "add"}, {"name": "mul"}]
        raw = (
            "Call both tools.</think>"
            "<tool_call>add\n<arg_key>a</arg_key>\n<arg_value>2</arg_value>\n"
            "<arg_key>b</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n"
            "<tool_call>mul\n<arg_key>x</arg_key>\n<arg_value>4</arg_value>\n"
            "<arg_key>y</arg_key>\n<arg_value>5</arg_value>\n</tool_call>"
        )
        r, c, calls, starts, args = self._run_whole_and_char(raw, thinking=True, tools=tools)
        self.assertEqual(r, "Call both tools.")
        self.assertEqual(c.strip(), "")
        self.assertEqual(calls, [("add", {"a": 2, "b": 3}), ("mul", {"x": 4, "y": 5})])
        self.assertEqual(starts, ["add", "mul"])
        # Reassemble streamed JSON argument deltas per tool call
        by_call = []
        p = family_parsers.make_parser("ling3", thinking=True, tools=tools, stream_tools=True)
        for ev in p.feed(raw) + p.finish(None):
            if ev.kind == "tool_start":
                by_call.append("")
            elif ev.kind == "tool_args":
                by_call[-1] += ev.text
        self.assertEqual([json.loads(s) for s in by_call], [{"a": 2, "b": 3}, {"x": 4, "y": 5}])

    def test_no_tools_leaves_tool_call_literal(self):
        raw = "Example:</think><tool_call>calc\n<arg_key>x</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"
        r, c, calls, starts, _ = self._run_whole_and_char(raw, thinking=True, tools=None)
        self.assertEqual(r, "Example:")
        self.assertEqual(calls, [])
        self.assertEqual(starts, [])
        self.assertIn("<tool_call>calc", c)


class Ling3TokenizerAndQuantCheckTests(unittest.TestCase):
    def test_pretokenizer_registered(self):
        self.assertIn("bailingmoe2", stf.FAMILY_PRE)
        self.assertIn("bailingmoe", stf.FAMILY_PRE)
        spec = stf.FAMILY_PRE["bailingmoe2"]
        self.assertFalse(spec["ignore_merges"])

    def test_quant_check_mixed_gate_up(self):
        meta = {"general.architecture": "bailingmoe3", "bailingmoe3.block_count": 72}
        tensors = [
            ("blk.0.attn_q.weight", [4096, 8192], 8),             # Q8_0
            ("blk.7.attn_k_b.weight", [128, 512, 64], 20),        # IQ4_NL
            ("blk.7.attn_gate.weight", [4096, 64], 0),            # F32
            ("blk.7.ffn_gate_inp.weight", [4096, 512], 0),        # F32 router
            ("blk.7.ffn_gate_exps.weight", [4096, 1280, 512], 22),  # IQ2_S (mixed with IQ4_XS up)
            ("blk.7.ffn_up_exps.weight", [4096, 1280, 512], 23),    # IQ4_XS
            ("blk.7.ffn_down_exps.weight", [1280, 4096, 512], 21),  # IQ3_S
            ("blk.72.ffn_gate_exps.weight", [4096, 1280, 512], 2),  # Q4_0 NextN
            ("blk.72.ffn_up_exps.weight", [4096, 1280, 512], 2),
            ("blk.72.ffn_down_exps.weight", [1280, 4096, 512], 2),
            ("output.weight", [4096, 157184], 8),                 # Q8_0
        ]
        rep = quant_check.check([(meta, tensors)])
        self.assertEqual(rep.arch, "bailingmoe3")
        self.assertEqual(rep.errors, [])
        self.assertEqual(rep.notes, [])
        self.assertIn(22, rep.experts)
        self.assertIn(23, rep.experts)
        self.assertIn(21, rep.experts)

        # Incompatible activation formats between gate (Q8_K) and up (BF16), or Q4_1 (Q8_1) vs Q8_0 (Q8_0), must be rejected
        bad_mix = [
            ("blk.7.ffn_gate_exps.weight", [4096, 1280, 512], 22),  # IQ2_S (Q8_K)
            ("blk.7.ffn_up_exps.weight", [4096, 1280, 512], 30),    # BF16 (non-Q8_K)
            ("blk.7.ffn_down_exps.weight", [1280, 4096, 512], 21),
        ]
        rep_bad = quant_check.check([(meta, bad_mix)])
        self.assertTrue(rep_bad.errors)

        bad_q81 = [
            ("blk.7.ffn_gate_exps.weight", [4096, 1280, 512], 3),   # Q4_1 (Q8_1)
            ("blk.7.ffn_up_exps.weight", [4096, 1280, 512], 8),     # Q8_0 (Q8_0)
            ("blk.7.ffn_down_exps.weight", [1280, 4096, 512], 21),
        ]
        self.assertTrue(quant_check.check([(meta, bad_q81)]).errors)

        # Router must be F32 or BF16 (matching bind_layers_bailingmoe3)
        bad_router = [
            ("blk.7.ffn_gate_inp.weight", [4096, 512], 8),          # Q8_0 router
            ("blk.7.ffn_gate_exps.weight", [4096, 1280, 512], 22),
            ("blk.7.ffn_up_exps.weight", [4096, 1280, 512], 22),
            ("blk.7.ffn_down_exps.weight", [1280, 4096, 512], 21),
        ]
        self.assertTrue(quant_check.check([(meta, bad_router)]).errors)


class Ling32VisionTests(unittest.TestCase):
    def test_vision_spec_only_on_ling32(self):
        s31 = families.get("ling3")
        s32 = families.get("ling32")
        self.assertFalse(s31.vision_ready)
        self.assertFalse(s31.vision_engine)
        self.assertIsNone(s31.image_tokens)
        self.assertIsNone(s31.image_rows((640, 480), {}))

        self.assertTrue(s32.vision_ready)
        self.assertTrue(s32.vision_engine)
        self.assertEqual(s32.image_tokens, ("<|vision_start|>", "<|image_pad|>", 157157))
        self.assertEqual(s32.image_marker_ids["vision_start"], 157158)
        self.assertEqual(s32.image_marker_ids["image_pad"], 157157)
        self.assertEqual(s32.image_marker_ids["vision_end"], 157159)
        self.assertEqual(s32.image_rows((640, 480), {}), (480 // 32) * (640 // 32))
        self.assertEqual(s32.image_rows(None, {}), 4096)
        self.assertEqual(s32.image_rows(None, {"max_tokens": 512}), 512)

    def test_vision_plan_and_svl1_patches(self):
        import io
        import struct
        import tempfile
        from PIL import Image
        from serve import vision_ling32_plan as lp

        self.assertEqual(lp.smart_resize(480, 640), (480, 640))
        self.assertEqual(lp.smart_resize(32, 32), (64, 64))
        rh, rw = lp.plan(4000, 3000)
        self.assertEqual(rh % 32, 0)
        self.assertEqual(rw % 32, 0)
        self.assertLessEqual(rh * rw, lp.MAX_PIXELS)

        buf = io.BytesIO()
        Image.new("RGB", (64, 96), (120, 80, 40)).save(buf, format="PNG")
        patches, gh, gw = lp.patches_of(buf.getvalue())
        self.assertEqual((gh, gw), (6, 4))
        self.assertEqual(patches.shape, (24, 1536))
        with tempfile.TemporaryDirectory(prefix="l32-svl-") as td:
            p = Path(td) / "test.svl"
            lp.write_patches(p, patches, gh, gw)
            raw = p.read_bytes()
            magic, rgh, rgw, pin = struct.unpack("<4i", raw[:16])
            self.assertEqual((magic, rgh, rgw, pin), (lp.SVL_MAGIC, 6, 4, 1536))
            self.assertEqual(len(raw), 16 + 24 * 1536 * 4)

    def test_template_and_prepare_image_expansion(self):
        import base64
        import io
        import tempfile
        from PIL import Image
        from serve import server as S
        from serve.frontend import openai_to_messages

        spec = families.get("ling32")
        tmpl = spec.load_template()
        rendered = tmpl.render([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "input_text", "text": "What is shown?"},
            {"type": "input_image", "image_url": "data:image/png;base64,BBBB"},
        ]}], enable_thinking=True)
        self.assertEqual(rendered.count("<|vision_start|><|image_pad|><|vision_end|>"), 2)
        self.assertIn("What is shown?", rendered)

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
        png_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        class FakeTok:
            SPECIAL = {"<|vision_start|>": 157158, "<|image_pad|>": 157157, "<|vision_end|>": 157159}
            def encode(self, text, parse_special=False, plain=None):
                if not parse_special:
                    return [100 + (ord(c) % 50) for c in text] or [1]
                plain_set = set(plain or ())
                out, i = [], 0
                while i < len(text):
                    hit = None
                    for tok, tid in self.SPECIAL.items():
                        if tok not in plain_set and text.startswith(tok, i):
                            hit = (tok, tid)
                            break
                    if hit:
                        out.append(hit[1])
                        i += len(hit[0])
                    else:
                        out.append(100 + (ord(text[i]) % 50))
                        i += 1
                return out

        class FakeVision:
            def __init__(self, d, rows):
                self.dir = Path(d)
                self.rows = list(rows)
                self.i = 0
            def encode(self, source):
                n = self.rows[self.i]
                self.i += 1
                p = self.dir / f"img{self.i}.sve"
                p.write_bytes(b"\0" * 20)
                return p, n

        class FakeEngine:
            max_context = 32768

        with tempfile.TemporaryDirectory(prefix="l32-vis-") as td:
            svc = S.Service(FakeEngine(), FakeTok(), spec.load_template(), model_name=spec.model_name,
                            vision=FakeVision(td, [6, 4]), family=spec)
            req = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "text", "text": "literal <|image_pad|> text"},
                {"type": "image_url", "image_url": {"url": png_url}},
            ]}]}
            msgs, tools, kw = openai_to_messages(req, svc.dialect)
            ids, _, _ = svc.prepare(msgs, tools, kw, max_new=16)
            svc.drop_embeddings()
        runs, i = [], 0
        while i < len(ids):
            if ids[i] == 157157:
                j = i
                while j < len(ids) and ids[j] == 157157:
                    j += 1
                self.assertEqual(ids[i - 1], 157158)
                self.assertEqual(ids[j], 157159)
                runs.append(j - i)
                i = j
            else:
                i += 1
        self.assertEqual(runs, [6, 4])

    def test_vision_max_rows_and_resize_bounds(self):
        import io
        from PIL import Image
        from serve import vision_ling32_plan as vp

        # Tiny max_tokens clamps up to min_pixels (4 tokens), and image_rows never exceeds max_rows
        for mt in (0, 1, 2, 4, 16, 200):
            bound = vp.max_rows(mt)
            if mt > 0:
                self.assertGreaterEqual(bound, 4)
            for w, h in ((32, 32), (100, 1), (1, 100), (640, 480), (1000, 700), (333, 555), (3000, 2000)):
                rows = vp.image_rows(w, h, max_tokens=mt)
                self.assertGreaterEqual(rows, 1)
                self.assertLessEqual(rows, bound, f"mt={mt} {w}x{h} rows={rows} > bound={bound}")

        # Resized image patch shapes match smart_resize (1000x700 -> 704x992 -> 44x62; 333x555 -> 544x320 -> 34x20)
        for (w, h), exp_grid in (((1000, 700), (44, 62)), ((333, 555), (34, 20))):
            buf = io.BytesIO()
            Image.new("RGB", (w, h), (120, 80, 40)).save(buf, format="PNG")
            patches, gh, gw = vp.patches_of(buf.getvalue())
            self.assertEqual((gh, gw), exp_grid)
            self.assertEqual(patches.shape, (gh * gw, 1536))


if __name__ == "__main__":
    unittest.main()
