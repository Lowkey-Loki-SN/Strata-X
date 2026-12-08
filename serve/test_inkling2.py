"""serve/test_inkling2.py - unit tests for Inkling 2 family spec, Jinja chat template,
streaming Inkling2Parser, tokenizer pre-tokenizer, and quant_check support."""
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


class Inkling2FamilyTests(unittest.TestCase):
    def test_family_spec_registered(self):
        spec = families.get("inkling2")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.arch, "inkling2")
        self.assertEqual(spec.n_vocab, 200058)
        self.assertIsNone(spec.bos_id)
        self.assertFalse(spec.add_bos)
        self.assertEqual(spec.eos_ids, (200006, 199999))
        self.assertTrue(spec.full_vocab)
        self.assertEqual(spec.default_sampling, {"temperature": 1.0, "top_p": 1.0, "top_k": 0})
        self.assertEqual(spec.parser_name, "inkling2")

    def test_thinking_kwargs(self):
        spec = families.get("inkling2")
        self.assertTrue(spec.thinking_on({}))
        self.assertEqual(spec.thinking_kwargs({}), {})
        self.assertFalse(spec.thinking_on({"enable_thinking": False}))
        self.assertEqual(spec.thinking_kwargs({"enable_thinking": False}), {"reasoning_effort": "none"})
        self.assertFalse(spec.thinking_on({"reasoning_effort": "none"}))
        self.assertEqual(spec.thinking_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        self.assertEqual(spec.thinking_kwargs({"reasoning_effort": "xhigh"}), {"reasoning_effort": "max"})
        self.assertEqual(spec.thinking_kwargs({"reasoning_effort": 0.5}), {"reasoning_effort": 0.5})
        with self.assertRaises(ValueError):
            spec.thinking_kwargs({"reasoning_effort": 1.5})

    def test_template_rendering(self):
        spec = families.get("inkling2")
        tmpl = spec.load_template()
        self.assertTrue(tmpl.caps["supports_tools"])
        self.assertTrue(tmpl.caps["supports_tool_calls"])
        self.assertTrue(tmpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(tmpl.caps["supports_system_role"])
        self.assertTrue(tmpl.caps["supports_preserve_reasoning"])

        prompt = tmpl.render([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
        ])
        self.assertEqual(
            prompt,
            "<|message_system|><|content_text|>Be concise.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>What is 2+2?<|end_message|>",
        )

        prompt_nothink = tmpl.render([{"role": "user", "content": "Hi"}], enable_thinking=False)
        self.assertIn("Thinking effort level: 0<|end_message|>", prompt_nothink)

    def test_template_tools_and_history(self):
        spec = families.get("inkling2")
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
        rendered = tmpl.render(msgs, tools=tools)
        self.assertIn("<|message_system|>tool_declare<|content_xml|>", rendered)
        self.assertIn("<|message_model|><|content_thinking|>Need weather tool.<|end_message|>", rendered)
        self.assertIn(
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tokyo"}}<|end_message|>',
            rendered,
        )
        self.assertIn("<|content_model_end_sampling|>", rendered)
        self.assertIn("<|message_tool|>get_weather<|content_text|>Sunny 22C<|end_message|>", rendered)


class Inkling2ParserTests(unittest.TestCase):
    def _run_whole_and_char(self, text, tools=None, stream_tools=True, reason=None):
        p_whole = family_parsers.make_parser("inkling2", thinking=True, tools=tools, stream_tools=stream_tools)
        ev_whole = p_whole.feed(text) + p_whole.finish(reason)

        p_char = family_parsers.make_parser("inkling2", thinking=True, tools=tools, stream_tools=stream_tools)
        ev_char = []
        for ch in text:
            ev_char += p_char.feed(ch)
        ev_char += p_char.finish(reason)

        self.assertEqual(_collect(ev_whole), _collect(ev_char))
        return _collect(ev_char)

    def test_thinking_and_content(self):
        raw = (
            "<|message_model|><|content_thinking|>Step 1: 17 * 23 = 391.<|end_message|>"
            "<|message_model|><|content_text|>The answer is 391.<|end_message|>"
            "<|content_model_end_sampling|>"
        )
        r, c, calls, starts, args = self._run_whole_and_char(raw)
        self.assertEqual(r, "Step 1: 17 * 23 = 391.")
        self.assertEqual(c, "The answer is 391.")
        self.assertEqual(calls, [])
        self.assertEqual(starts, [])
        self.assertEqual(args, [])

    def test_parallel_tool_calls(self):
        tools = [{"name": "add"}, {"name": "mul"}]
        raw = (
            "<|message_model|><|content_thinking|>Call both tools.<|end_message|>"
            '<|message_model|>add<|content_invoke_tool_json|>{"name":"add","args":{"a":2,"b":3}}<|end_message|>'
            '<|message_model|>mul<|content_invoke_tool_json|>{"name":"mul","args":{"x":4,"y":5}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        r, c, calls, starts, args = self._run_whole_and_char(raw, tools=tools)
        self.assertEqual(r, "Call both tools.")
        self.assertEqual(c, "")
        self.assertEqual(calls, [("add", {"a": 2, "b": 3}), ("mul", {"x": 4, "y": 5})])
        self.assertEqual(starts, ["add", "mul"])
        self.assertEqual([json.loads(a) for a in args], [{"a": 2, "b": 3}, {"x": 4, "y": 5}])

    def test_tool_text_fallback(self):
        raw = "<|message_model|>bash<|content_invoke_tool_text|>ls -la<|end_message|>"
        r, c, calls, _, _ = self._run_whole_and_char(raw, tools=[{"name": "bash"}])
        self.assertEqual(r, "")
        self.assertEqual(c, "")
        self.assertEqual(calls, [("bash", {"input": "ls -la"})])

    def test_truncated_length_drops_unclosed_call(self):
        raw = (
            "<|message_model|><|content_thinking|>Thinking...<|end_message|>"
            '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"half'
        )
        r, c, calls, starts, _ = self._run_whole_and_char(raw, tools=[{"name": "search"}], reason="length")
        self.assertEqual(r, "Thinking...")
        self.assertEqual(c, "")
        self.assertEqual(calls, [])
        self.assertEqual(starts, ["search"])

    def test_forced_call(self):
        tools = [{"name": "calc"}, {"name": "search"}]
        self.assertEqual(
            family_parsers.forced_call("inkling2", {"type": "function", "function": {"name": "calc"}}, tools),
            '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":',
        )
        self.assertEqual(family_parsers.forced_call("inkling2", "required", tools), "<|message_model|>")

    def test_forced_call_state_and_wrap_up(self):
        tools = [{"name": "calc"}]
        force = family_parsers.forced_call("inkling2", {"type": "function", "function": {"name": "calc"}}, tools)
        spec = families.get("inkling2")

        # 1. With thinking=True, <|message_model|> must stay state="open" and can_open_call=False so server.py
        # does not inject force mid-header.
        p = family_parsers.make_parser("inkling2", thinking=True, tools=tools)
        self.assertEqual(p.state, "open")
        self.assertTrue(p.can_open_call)
        p.feed("<|message_model|>")
        self.assertEqual(p.state, "open")
        self.assertFalse(p.can_open_call)
        p.feed("<|content_thinking|>Compute 2+2.")
        self.assertEqual(p.state, "reasoning")
        self.assertFalse(p.can_open_call)
        p.feed("<|end_message|>")
        self.assertEqual(p.state, "content")
        self.assertTrue(p.can_open_call)

        # 2. Text block keeps can_open_call=False until closed by <|end_message|>.
        p2 = family_parsers.make_parser("inkling2", thinking=True, tools=tools)
        p2.feed("<|message_model|><|content_text|>Hello")
        self.assertEqual(p2.state, "content")
        self.assertFalse(p2.can_open_call)
        p2.feed("<|end_message|>")
        self.assertEqual(p2.state, "content")
        self.assertTrue(p2.can_open_call)

        # 3. reasoning_wrap_up + force closes thinking and opens a valid forced tool call cleanly.
        p3 = family_parsers.make_parser("inkling2", thinking=True, tools=tools)
        evs = []
        evs += p3.feed("<|message_model|><|content_thinking|>Long thought")
        evs += p3.feed(spec.reasoning_wrap_up + force)
        evs += p3.feed('{"expr":"2+2"}}<|end_message|><|content_model_end_sampling|>')
        evs += p3.finish("stop")
        r, c, calls, starts, _ = _collect(evs)
        self.assertIn("Long thought", r)
        self.assertEqual(c, "")
        self.assertEqual(starts, ["calc"])
        self.assertEqual(calls, [("calc", {"expr": "2+2"})])

    def test_no_tools_never_emits_tool_call(self):
        raw = (
            '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"x":1}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        r, c, calls, starts, args = self._run_whole_and_char(raw, tools=None)
        self.assertEqual(r, "")
        self.assertEqual(calls, [])
        self.assertEqual(starts, [])
        self.assertEqual(args, [])
        self.assertIn("calc", c)

    def test_malformed_header_terminates_on_end_and_eos(self):
        p = family_parsers.make_parser("inkling2", thinking=True, tools=[{"name": "calc"}])
        evs = p.feed("<|message_model|>stray_text<|end_message|>")
        self.assertEqual(p.state, "content")
        self.assertTrue(p.can_open_call)
        self.assertEqual(_collect(evs)[1], "stray_text")
        evs2 = p.feed("<|message_model|>tail_eos<|content_model_end_sampling|>")
        self.assertEqual(p.state, "content")
        self.assertTrue(p.can_open_call)
        self.assertEqual(_collect(evs2)[1], "tail_eos")


class Inkling2TokenizerAndQuantCheckTests(unittest.TestCase):
    def test_pretokenizer_splits(self):
        spec = stf.FAMILY_PRE["gpt-4o"]
        self.assertTrue(spec["ignore_merges"])
        pt = stf.HfSplitPreTokenizer(spec["hf_splits"], digits=spec.get("hf_digits", True))
        self.assertEqual(pt.split("CamelCase12345"), ["Camel", "Case", "123", "45"])
        self.assertEqual(pt.split("don't stop"), ["don't", " stop"])

    def test_quant_check_fused_gate_up(self):
        meta = {"general.architecture": "inkling2", "inkling2.block_count": 48}
        tensors = [
            ("blk.0.attn_q.weight", [4608, 6144], 14),             # Q6_K
            ("blk.0.attn_sink_proj.weight", [4608, 48], 30),       # BF16
            ("blk.0.ffn_gate_up_exps.weight", [4608, 1280, 256], 17),   # IQ2_XS
            ("blk.0.ffn_down_exps.weight", [640, 4608, 256], 18),       # IQ3_XXS
            ("output.weight", [4608, 200058], 14),                 # Q6_K
        ]
        rep = quant_check.check([(meta, tensors)])
        self.assertEqual(rep.arch, "inkling2")
        self.assertEqual(rep.errors, [])
        self.assertEqual(rep.notes, [])
        self.assertIn(17, rep.experts)
        self.assertIn(18, rep.experts)

        bad_tensors = tensors + [("blk.0.ffn_gate_inp.weight", [4608, 384], 8)]  # Q8_0 router unsupported
        rep_bad = quant_check.check([(meta, bad_tensors)])
        self.assertTrue(rep_bad.errors)
        self.assertIn("ffn_gate_inp", rep_bad.errors[0])


class Inkling2VisionPlanTests(unittest.TestCase):
    def test_family_vision_spec_and_rows(self):
        spec = families.get("inkling2")
        self.assertTrue(spec.vision_ready)
        self.assertTrue(spec.vision_engine)
        self.assertTrue(spec.vision_optional)
        self.assertEqual(spec.image_lead_pads, 0)
        self.assertEqual(spec.image_tokens, ("<|content_image|>", "<|unused_200054|>", 200054))
        self.assertEqual(spec.image_marker_ids, {"content_image": 200005, "image_pad": 200054})
        self.assertEqual(spec.image_rows((100, 70), {}), 6)       # pad -> 120x80 -> 3x2 = 6 merged tokens
        self.assertEqual(spec.image_rows((640, 640), {}), 256)    # 16x16 = 256
        self.assertEqual(spec.image_rows(None, {}), 4096)
        self.assertEqual(spec.image_rows(None, {"max_tokens": 1024}), 1024)

    def test_template_image_part(self):
        spec = families.get("inkling2")
        tmpl = spec.load_template()
        rendered = tmpl.render([
            {"role": "user", "content": [{"type": "image", "source": "x.png"}, {"type": "text", "text": "Describe."}]},
        ])
        self.assertIn("<|message_user|><|content_image|><|unused_200054|><|end_message|>", rendered)
        self.assertIn("<|message_user|><|content_text|>Describe.<|end_message|>", rendered)

    def test_plan_padding_and_downscale(self):
        import io
        import struct
        import tempfile
        import numpy as np
        from PIL import Image
        from serve import vision_inkling2_plan as vplan

        # Native non-multiple-of-40 image: right/bottom padded with -1.0f BEFORE (x - 127.5)/127.5
        arr = np.full((70, 100, 3), 255, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        patches, gh, gw = vplan.patches_of(buf.getvalue())
        self.assertEqual((gh, gw), (4, 6))
        self.assertEqual(patches.shape, (24, 1200))
        # Top-left patch (0,0) is all real pixels (255 -> +1.0)
        self.assertTrue(np.allclose(patches[0], 1.0, atol=1e-6))
        # Bottom-right patch (gh-1, gw-1) is purely padded (rows 60..79, cols 100..119 -> -1.0f -> -128.5/127.5)
        expected_pad = (-1.0 - 127.5) / 127.5
        self.assertTrue(np.allclose(patches[-1], expected_pad, atol=1e-6))

        # SVI1 write format check
        with tempfile.TemporaryDirectory() as td:
            svi = Path(td) / "test.svi"
            vplan.write_patches(svi, patches, gh, gw)
            raw = svi.read_bytes()
            magic, h_gh, h_gw, h_in = struct.unpack("<4i", raw[:16])
            self.assertEqual((magic, h_gh, h_gw, h_in), (vplan.SVI_MAGIC, 4, 6, 1200))
            self.assertEqual(len(raw), 16 + 24 * 1200 * 4)

        # Oversized image downscales cleanly within max_tokens
        rh, rw, ph, pw = vplan.plan(4000, 3000, max_tokens=1024)
        self.assertEqual((rh, rw), (ph, pw))
        self.assertEqual(ph % 40, 0)
        self.assertEqual(pw % 40, 0)
        self.assertLessEqual((ph // 40) * (pw // 40), 1024)

    def test_engine_vision_wiring(self):
        import io
        import tempfile
        import numpy as np
        from PIL import Image
        from serve import server

        spec = families.get("inkling2")
        with tempfile.TemporaryDirectory() as td:
            mmproj = Path(td) / "mmproj-BF16.gguf"
            mmproj.write_bytes(b"GGUF" + b"\x00" * 16)
            pcfg = Path(td) / "processor_config.json"
            pcfg.write_text(json.dumps({"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 1.0 / 255.0}}))

            # gpu: false without exe gracefully degrades because vision_optional is True
            v_off, err_off = server.start_vision({"mmproj": str(mmproj), "model": str(pcfg), "gpu": False}, family=spec)
            self.assertIsNone(v_off)
            self.assertIn("gpu", err_off)

            # gpu: true creates EngineVision pointing at mmproj GGUF
            ev, err_on = server.start_vision({"mmproj": str(mmproj), "model": str(pcfg), "gpu": True}, family=spec)
            self.assertIsNone(err_on)
            self.assertIsInstance(ev, server.EngineVision)
            self.assertTrue(ev.ik)
            self.assertEqual(ev.engine_args(), ["--vision-weights", str(mmproj)])

            seen = []

            class FakeEngine:
                def vision_encode(self, pairs, timeout):
                    for inp, out in pairs:
                        seen.append((Path(inp).read_bytes()[:16], out))
                        Path(out).write_bytes(b"SVE1")
                    return [6 for _ in pairs], 12.0, "free=gpu1"

            ev.attach(FakeEngine())
            buf = io.BytesIO()
            Image.fromarray(np.zeros((70, 100, 3), dtype=np.uint8)).save(buf, format="PNG")
            try:
                res = ev.encode_all([buf.getvalue()])
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0][1], 6)
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][0][:4], b"SVI1")
            finally:
                ev.shutdown()

    def test_gradient_patch_order_and_padding(self):
        import io
        import numpy as np
        from PIL import Image
        from serve import vision_inkling2_plan as vplan

        # Non-square gradient image (35x55 -> padded bottom/right to 40x80 -> gh=2, gw=4 patches of 20x20)
        h, w = 35, 55
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.stack([
            (yy * 5 + xx * 3) % 256,
            (yy * 7 + xx * 2 + 41) % 256,
            (yy * 3 + xx * 11 + 97) % 256,
        ], axis=-1).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        patches, gh, gw = vplan.patches_of(buf.getvalue())
        self.assertEqual((gh, gw), (2, 4))
        self.assertEqual(patches.shape, (8, 1200))

        pad_val = (-1.0 - 127.5) / 127.5
        for py in range(gh):
            for px in range(gw):
                patch = patches[py * gw + px].reshape(3, 20, 20)
                for c in range(3):
                    for dy in range(20):
                        for dx in range(20):
                            y, x = py * 20 + dy, px * 20 + dx
                            expected = (float(rgb[y, x, c]) - 127.5) / 127.5 if (y < h and x < w) else pad_val
                            self.assertAlmostEqual(float(patch[c, dy, dx]), expected, places=5)

    def test_service_prepare_image_expansion(self):
        import tempfile
        from serve import server as S
        from serve.frontend import openai_to_messages

        png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        spec = families.get("inkling2")
        special_ids = {
            "<|message_system|>": 200001,
            "<|message_user|>": 200002,
            "<|message_model|>": 200003,
            "<|content_text|>": 200004,
            "<|content_image|>": 200005,
            "<|end_message|>": 200006,
            "<|unused_200054|>": 200054,
        }

        class FakeTok:
            eos_id = 200007
            def token_id(self, s):
                return special_ids.get(s)
            def encode(self, text, add_bos=False, parse_special=False):
                out = []
                i = 0
                keys = sorted(special_ids, key=len, reverse=True)
                while i < len(text):
                    if parse_special:
                        hit = next((k for k in keys if text.startswith(k, i)), None)
                        if hit is not None:
                            out.append(special_ids[hit])
                            i += len(hit)
                            continue
                    out.append(100 + (ord(text[i]) % 900))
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

        with tempfile.TemporaryDirectory(prefix="ik2-vis-") as td:
            svc = S.Service(FakeEngine(), FakeTok(), spec.load_template(), model_name=spec.model_name,
                            vision=FakeVision(td, [5, 3]), family=spec)
            req = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "text", "text": "literal <|unused_200054|> text"},
                {"type": "image_url", "image_url": {"url": png_url}},
            ]}]}
            msgs, tools, kw = openai_to_messages(req, svc.dialect)
            ids, _, _ = svc.prepare(msgs, tools, kw, max_new=16)
            svc.drop_embeddings()
        # Extract contiguous runs of pad token 200054 and check start/end markers around each
        runs = []
        i = 0
        while i < len(ids):
            if ids[i] == 200054:
                j = i
                while j < len(ids) and ids[j] == 200054:
                    j += 1
                self.assertEqual(ids[i - 1], 200005)
                self.assertEqual(ids[j], 200006)
                runs.append(j - i)
                i = j
            else:
                i += 1
        self.assertEqual(runs, [5, 3])


if __name__ == "__main__":
    unittest.main()
