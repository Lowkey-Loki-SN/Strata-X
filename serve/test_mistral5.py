"""serve/test_mistral5.py - unit tests for Mistral 5 (NemoChonk) family spec, Tekken v15 tokenizer,
Jinja chat template, Mistral5Parser, Pixtral image plan/expansion, and quant_check."""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import families, family_parsers, quant_check, vision_mistral5_plan as m5v
import strata_tokenizer_families as stf


def _make_mini_tekken() -> dict:
    """Minimal valid Tekken v15 JSON with all 256 byte tokens + a few merged tokens + named specials."""
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": False},
        {"rank": 35, "token_str": "[/THINK]", "is_control": False},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    by_rank = {s["rank"]: s for s in specials}
    full_specials = [by_rank.get(i, {"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True}) for i in range(64)]
    vocab = [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode(), "token_str": None} for b in range(256)]
    extra = [b"he", b"ll", b"lo", b"hel", b"hello", b"aa", b"aaaa", b"aaaaaaaa"]
    for i, bs in enumerate(extra, start=256):
        vocab.append({"rank": i, "token_bytes": base64.b64encode(bs).decode(), "token_str": bs.decode("utf-8")})
    return {
        "config": {
            # (llama.cpp's GPT-4o / tiktoken o200k pattern, already in tools/strata_tokenizer_families.py: the fixture
            # holds no part of a release's tekken.json)
            "pattern": stf.INKLING2_REGEX,
            "num_vocab_tokens": 64 + len(vocab),
            "default_vocab_size": 64 + len(vocab),
            "default_num_special_tokens": 64,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": full_specials,
    }


class TestMistral5(unittest.TestCase):
    def test_family_spec(self):
        spec = families.get("mistral5")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.arch, "mistral5")
        self.assertEqual(spec.n_vocab, 262144)
        self.assertEqual(spec.bos_id, 1)
        self.assertEqual(spec.eos_ids, (2,))
        self.assertEqual(spec.turn_token_ids, (3, 4, 7, 8))
        self.assertTrue(spec.vision_ready)
        self.assertTrue(spec.vision_engine)
        self.assertEqual(spec.image_tokens, (None, "[IMG]", 10))
        self.assertEqual(spec.default_sampling["min_p"], 0.005)
        self.assertEqual(spec.thinking_kwargs({}), {"reasoning_effort": "high"})
        self.assertEqual(spec.thinking_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        self.assertEqual(spec.thinking_kwargs({"reasoning_effort": "xhigh"}), {"reasoning_effort": "max"})
        self.assertEqual(spec.thinking_kwargs({"enable_thinking": False}), {"reasoning_effort": "low"})
        self.assertEqual(spec.generation_tail({}), "")
        self.assertEqual(spec.generation_tail({"enable_thinking": False}), "[THINK][/THINK]")

    def test_tekken_tokenizer_and_heap_equivalence(self):
        data = _make_mini_tekken()
        tk = stf.TekkenTokenizer(data)
        s = "<s>[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hello[/INST]"
        ids = tk.encode(s, parse_special=True)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[1], 17)
        self.assertIn(36, ids)
        self.assertIn(37, ids)
        self.assertEqual(tk.decode(ids), s)
        # parse_special=False must NOT emit special token IDs
        plain_ids = tk.encode("[INST][THINK]", parse_special=False)
        self.assertNotIn(3, plain_ids)
        self.assertNotIn(34, plain_ids)
        self.assertEqual(tk.decode(plain_ids), "[INST][THINK]")
        # plain span protects user text containing [INST] even with parse_special=True
        text_with_lit = "[INST]say [INST] hi[/INST]"
        p_ids = tk.encode(text_with_lit, parse_special=True, plain=[(6, 19)])
        self.assertEqual(p_ids[0], 3)
        self.assertEqual(p_ids[-1], 4)
        self.assertEqual(p_ids.count(3), 1)
        self.assertEqual(tk.decode(p_ids), text_with_lit)
        # Heap BPE path (> 64 bytes unbroken) matches exact round-trip & optimal merges
        long_a = "a" * 130
        long_ids = tk.encode(long_a, parse_special=False)
        self.assertEqual(tk.decode(long_ids), long_a)
        # 130 = 16 * 8 + 2 -> 16 x "aaaaaaaa" + 1 x "aa" = 17 tokens
        self.assertEqual(len(long_ids), 17)
        # Export & reload from dir
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "src.json").write_text(json.dumps(data), encoding="utf-8")
            stf.extract_tekken(p / "src.json", p / "exported")
            tk2 = stf.FamilyTokenizer.from_dir(p / "exported")
            self.assertIsInstance(tk2, stf.TekkenTokenizer)
            self.assertEqual(tk2.encode(s, parse_special=True), ids)

    def test_chat_template_v15(self):
        spec = families.get("mistral5")
        tpl = spec.load_template()
        tools = [{"name": "get_weather", "description": "Get weather.",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                  "strict": True}]
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "reasoning_content": "Need tool.", "content": "",
             "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 22C"},
            {"role": "user", "content": "Thanks!"},
        ]
        rendered = tpl.render(msgs, tools=tools, reasoning_effort="max")
        self.assertTrue(rendered.startswith("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST]', rendered)
        self.assertNotIn('"strict"', rendered)
        # Tools and settings appear ONLY before the first user message
        self.assertEqual(rendered.count("[AVAILABLE_TOOLS]"), 1)
        self.assertEqual(rendered.count("[MODEL_SETTINGS]"), 1)
        self.assertIn('[THINK]Need tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>', rendered)
        self.assertIn("[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS][INST]Thanks![/INST]", rendered)
        # A text + picture pair: the picture first (mistral-common's force_img_first), through the server's conversion
        from serve import frontend
        dialect = frontend.Dialect(**families.get("mistral5").dialect)
        mm_msgs, _, _ = frontend.openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]}]}, dialect)
        self.assertIn("[INST][IMG]Describe.[/INST]", tpl.render(mm_msgs))

    def test_parser_streaming_and_tools(self):
        tools = [{"name": "get_weather"}, {"name": "add"}]
        sample = (
            '[THINK]Checking weather...[/THINK]Let me check.'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": [1, 2]}'
            '[TOOL_CALLS]add[CALL_ID]id42[ARGS]{"x": "}{", "y": 2}'
        )

        def run(chunk: int | None):
            p = family_parsers.make_parser("mistral5", thinking=True, tools=tools, stream_tools=True)
            evs = []
            if chunk is None:
                evs += p.feed(sample)
            else:
                for i in range(0, len(sample), chunk):
                    evs += p.feed(sample[i:i + chunk])
            evs += p.finish("stop")
            return (
                "".join(e.text for e in evs if e.kind == "reasoning"),
                "".join(e.text for e in evs if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            )

        whole = run(None)
        self.assertEqual(whole[0], "Checking weather...")
        self.assertEqual(whole[1], "Let me check.")
        self.assertEqual(whole[2], [("get_weather", {"city": "Paris", "days": [1, 2]}), ("add", {"x": "}{", "y": 2})])
        for sz in (1, 2, 3, 7):
            self.assertEqual(run(sz), whole, f"chunk={sz}")

        # Without tools declared, [TOOL_CALLS] stays plain content
        p_notools = family_parsers.make_parser("mistral5", thinking=True, tools=None)
        evs = p_notools.feed("[THINK]ok[/THINK][TOOL_CALLS]foo[ARGS]{}") + p_notools.finish("stop")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "[TOOL_CALLS]foo[ARGS]{}")
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])

        # Forced call helper
        self.assertEqual(family_parsers.forced_call("mistral5", "required", tools), "[TOOL_CALLS]")
        self.assertEqual(
            family_parsers.forced_call("mistral5", {"type": "function", "function": {"name": "add"}}, tools),
            "[TOOL_CALLS]add[ARGS]",
        )

    def test_vision_plan_and_patches(self):
        self.assertEqual(m5v.plan_grid(28, 28), (1, 1))
        self.assertEqual(m5v.plan_grid(1540, 1540), (55, 55))
        self.assertEqual(m5v.image_rows(28, 28), 2)          # [IMG], [IMG_END]
        self.assertEqual(m5v.image_rows(56, 56), 6)          # ([IMG],[IMG],[IMG_BREAK]) + ([IMG],[IMG],[IMG_END])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed")
    def test_vision_patches_file(self):
        im = Image.new("RGBA", (112, 84), (10, 20, 30, 128))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        patches, gh, gw = m5v.patches_of(buf.getvalue())
        self.assertEqual((gh, gw), (6, 8))
        self.assertEqual(patches.shape, (48, 588))
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "test.svm"
            m5v.write_patches(sp, patches, gh, gw)
            hdr = struct.unpack("<4i", sp.read_bytes()[:16])
            self.assertEqual(hdr, (m5v.SV5_MAGIC, 6, 8, 588))

    @staticmethod
    def _odd_pictures():
        """PNG bytes of pictures mistral-common resizes: sides not multiples of 28 (up), past 1540 (down), and the
        modes it converts (RGBA over white, L)."""
        import numpy as np
        rng = np.random.default_rng(5)
        out = []
        for w, h, ch in ((113, 85, 4), (2000, 900, 3), (30, 1601, 0), (57, 29, 3)):
            shape = (h, w, ch) if ch else (h, w)
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(buf, format="PNG")
            out.append((w, h, buf.getvalue()))
        return out

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed")
    def test_vision_patches_resize_as_mistral_common(self):
        """The patches are mistral-common's transform_image (cv2 INTER_CUBIC on the float32 pixels, then normalize():
        / 255.0, then the mean and std tuples in float64), cut into 14x14 patches and rounded to float32 once."""
        import cv2
        import numpy as np
        for w, h, data in self._odd_pictures():
            patches, gh, gw = m5v.patches_of(data)
            wt, ht = m5v.plan_grid(w, h)
            self.assertEqual((gh, gw), (ht * 2, wt * 2))
            rgb = m5v.convert_to_rgb(Image.open(io.BytesIO(data)))
            ref = cv2.resize(np.array(rgb, dtype=np.float32), (wt * 28, ht * 28), interpolation=cv2.INTER_CUBIC)
            ref = ref / 255.0
            ref = (ref - m5v.DATASET_MEAN) / m5v.DATASET_STD
            ref = ref.transpose(2, 0, 1).reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 588)
            self.assertTrue(np.array_equal(patches, ref.astype(np.float32)), (w, h))

    @unittest.skipUnless(importlib.util.find_spec("mistral_common") and importlib.util.find_spec("cv2"),
                         "mistral-common (and OpenCV) not installed")
    def test_vision_patches_match_mistral_common(self):
        """The release's own encoder (mistral-common's ImageEncoder): the same token grid and the same pixels."""
        import numpy as np
        from mistral_common.protocol.instruct.chunk import ImageChunk
        from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
        enc = ImageEncoder(ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2),
                           SpecialImageIDs(img=10, img_break=12, img_end=13))
        for w, h, data in self._odd_pictures():
            ref = enc(ImageChunk(image=Image.open(io.BytesIO(data))))
            patches, gh, gw = m5v.patches_of(data)
            self.assertEqual(len(ref.tokens), m5v.image_rows(w, h), (w, h))
            self.assertEqual(ref.image.shape, (3, gh * 14, gw * 14), (w, h))
            refp = ref.image.reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 588)
            self.assertTrue(np.array_equal(patches, refp.astype(np.float32)), (w, h))

    def test_vision_patches_need_opencv(self):
        """Without OpenCV a picture is refused with how to install it - never resized some other way."""
        buf = io.BytesIO()
        Image.new("RGB", (113, 85), (1, 2, 3)).save(buf, format="PNG")
        with mock.patch.dict(sys.modules, {"cv2": None}):
            with self.assertRaises(ValueError) as cm:
                m5v.patches_of(buf.getvalue())
            self.assertIn("opencv-python-headless", str(cm.exception))

    def test_tools_json_as_mistral_common(self):
        """Tool.from_openai's fields in its order: description "" and parameters {} when missing, other keys dropped."""
        tools = [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "now", "x-extra": 1,
                                                   "strict": True}},
                 {"type": "function", "function": {"name": "noop", "description": None, "parameters": None}}]
        self.assertEqual(
            families._mistral_tools_json(tools),
            '[{"type": "function", "function": {"name": "now", "description": "", "parameters": {"type": "object"}}}, '
            '{"type": "function", "function": {"name": "noop", "description": "", "parameters": {}}}]')

    @unittest.skipUnless(importlib.util.find_spec("mistral_common"), "mistral-common is not installed")
    def test_tools_json_matches_mistral_common(self):
        """The release's own serialization (mistral-common's Tool.from_openai + model_dump), byte for byte."""
        from mistral_common.protocol.instruct.tool_calls import Tool
        tools = [
            {"type": "function", "function": {"name": "add", "description": "Adds.", "strict": True,
                                              "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                                                                                              "b": {"type": "integer"}},
                                                             "required": ["a", "b"]}}},
            {"type": "function", "function": {"parameters": {"type": "object"}, "name": "now", "x-extra": 1}},
            {"type": "function", "function": {"name": "noop", "description": None, "parameters": None}},
            {"type": "function", "function": {"name": "wörd", "description": "Ünïcode ✓", "parameters": {}}},
        ]
        ref = json.dumps([Tool.from_openai(t).model_dump(exclude={"function": {"strict": True}}) for t in tools],
                         ensure_ascii=False)
        self.assertEqual(families._mistral_tools_json(tools), ref)

    def test_tokenizer_present_tekken_only_for_tekken_families(self):
        """tekken.json alone is a tokenizer for Mistral 5 only: the Qwen default (no family) and the other families still
        need vocab.json - else the server would run on the byte tokenizer instead of stopping."""
        from serve import server
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "tekken.json").write_text("{}", encoding="utf-8")
            self.assertTrue(server.tokenizer_present(d, families.get("mistral5")))
            self.assertFalse(server.tokenizer_present(d, None))
            self.assertFalse(server.tokenizer_present(d, families.get("glm5")))
            (d / "vocab.json").write_text("{}", encoding="utf-8")
            self.assertTrue(server.tokenizer_present(d, None))
            self.assertTrue(server.tokenizer_present(d, families.get("glm5")))

    def test_v15_user_messages(self):
        """The user messages as mistral-common 1.11.7's V15 normalizer and encoder take them, on every route: a run of
        user messages is one, a message's text parts join with nothing and messages' with a blank line (empty texts
        dropped), then a last picture after text only goes first - two pictures keep their order.  Other families: as
        before."""
        from serve import frontend, responses
        tpl = families.get("mistral5").load_template()
        dialect = frontend.Dialect(**families.get("mistral5").dialect)
        img = lambda n: {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{n}"}}
        txt = lambda s: {"type": "text", "text": s}

        def conv(msgs, d=dialect):
            return frontend.openai_to_messages({"messages": msgs}, d)[0]

        def user(content, d=dialect):
            return conv([{"role": "user", "content": content}], d)

        self.assertIn("[INST][IMG]AB[/INST]", tpl.render(user([txt("A"), txt("B"), img("AA==")])))
        self.assertIn("[INST][IMG]A[/INST]", tpl.render(user([img("AA=="), txt("A")])))
        self.assertIn("[INST]A[IMG]B[/INST]", tpl.render(user([txt("A"), img("AA=="), txt("B")])))
        self.assertIn("[INST][IMG][/INST]", tpl.render(user([txt(""), img("AA==")])))
        self.assertEqual(frontend.images_of(user([img("QQ=="), img("Qg==")])),
                         ["data:image/png;base64,QQ==", "data:image/png;base64,Qg=="])
        self.assertEqual(frontend.images_of(user([txt(""), img("QQ=="), img("Qg==")])),
                         ["data:image/png;base64,QQ==", "data:image/png;base64,Qg=="])
        self.assertEqual(frontend.images_of(conv([{"role": "user", "content": [img("QQ==")]},
                                                  {"role": "user", "content": [img("Qg==")]}])),
                         ["data:image/png;base64,QQ==", "data:image/png;base64,Qg=="])
        two_users = conv([{"role": "user", "content": "Hi"}, {"role": "user", "content": [txt("Th"), txt("ere")]}])
        self.assertEqual(len(two_users), 1)
        self.assertIn("[INST]Hi\n\nThere[/INST]", tpl.render(two_users))
        text_then_picture = conv([{"role": "user", "content": "A"}, {"role": "user", "content": [img("AA==")]}])
        self.assertEqual([p["type"] for p in text_then_picture[0]["content"]], ["image", "text"])
        # Anthropic's Messages and the Responses API end in the same step
        a_msgs = frontend.anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}]},
            dialect=dialect)[0]
        self.assertEqual([p["type"] for p in a_msgs[-1]["content"]], ["image", "text"])
        r_msgs = responses.input_messages({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "Describe."},
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}]}, dialect)
        self.assertIn("[INST][IMG]Describe.[/INST]", tpl.render(r_msgs))
        # another family: its messages and parts as they were
        plain = conv([{"role": "user", "content": [txt("A"), img("AA==")]}, {"role": "user", "content": "B"}],
                     frontend.DEFAULT_DIALECT)
        self.assertEqual(len(plain), 2)
        self.assertEqual([p["type"] for p in plain[0]["content"]], ["text", "image"])

    @unittest.skipUnless(importlib.util.find_spec("mistral_common"), "mistral-common is not installed")
    def test_v15_user_messages_match_mistral_common(self):
        """mistral-common's own InstructRequestNormalizerV15 and _maybe_put_image_first (1.11.7 or later: its V15 rules)
        on the same runs, distinct pictures."""
        from mistral_common.protocol.instruct import normalize as mc_norm
        from mistral_common.protocol.instruct.chunk import ImageURLChunk, TextChunk
        from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
        from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV3
        if getattr(mc_norm.InstructRequestNormalizerV15, "_chunk_join_str", None) != "":
            self.skipTest("this mistral-common predates the V15 join rule (1.11.7)")
        # (1.11.7's encoder puts a picture first (_maybe_put_image_first, "will be removed" there): a later release that
        # moves the rule into its normalizer gives the order in the normalizer's output itself)
        put_first = getattr(InstructTokenizerV3, "_maybe_put_image_first", lambda content: content)
        from serve import frontend
        dialect = frontend.Dialect(**families.get("mistral5").dialect)
        url, url2 = "data:image/png;base64,AA==", "data:image/png;base64,Qg=="
        cases = [
            [[("t", "A"), ("t", "B"), ("i", url)]],
            [[("t", "A"), ("i", url), ("t", "B")]],
            [[("t", ""), ("i", url)]],
            ["Hi", [("t", "Th"), ("t", "ere")]],
            ["A", [("i", url)]],
            [[("t", "x")], "", [("t", "y"), ("i", url)]],
            [[("i", url), ("i", url2)]],
            [[("t", ""), ("i", url), ("i", url2)]],
            [[("i", url)], [("i", url2)]],
            [[("t", "A"), ("i", url), ("i", url2)]],
            [[("i", url), ("t", "A"), ("i", url2)]],
        ]
        for runs in cases:
            ours_in, ref_in = [], []
            for c in runs:
                if isinstance(c, str):
                    ours_in.append({"role": "user", "content": c})
                    ref_in.append(UserMessage(content=c))
                else:
                    ours_in.append({"role": "user", "content": [
                        {"type": "text", "text": v} if k == "t" else {"type": "image_url", "image_url": {"url": v}}
                        for k, v in c]})
                    ref_in.append(UserMessage(content=[TextChunk(text=v) if k == "t" else ImageURLChunk(image_url=v)
                                                       for k, v in c]))
            ours = frontend.openai_to_messages({"messages": ours_in + [{"role": "assistant", "content": "ok"}]},
                                               dialect)[0][0]["content"]
            normalizer = mc_norm.InstructRequestNormalizerV15.normalizer()
            ref = normalizer._aggregate_messages(ref_in + [AssistantMessage(content="ok")])[0].content
            if isinstance(ref, list):   # encode_user_content's force_img_first
                ref = put_first(ref)
            ref_view = ref if isinstance(ref, str) else [("t", ch.text) if isinstance(ch, TextChunk) else ("i", ch.image_url)
                                                         for ch in ref]
            ours_view = ours if isinstance(ours, str) else [("t", p["text"]) if p["type"] == "text" else ("i", p["source"])
                                                            for p in ours]
            self.assertEqual(ours_view, ref_view, runs)

    def test_quant_check_mistral5(self):
        meta = {
            "general.architecture": "mistral5",
            "mistral5.block_count": 41,
            "mistral5.nextn_predict_layers": 1,
        }
        tensors = [
            ("token_embd.weight", [3072, 262144], quant_check.BF16),
            ("output.weight", [3072, 262144], quant_check.BF16),
            ("blk.0.gdp_wq.weight", [3072, 3072], quant_check.BF16),
            ("blk.3.ffn_gate_inp.weight", [3072, 512], quant_check.BF16),
            ("blk.3.ffn_up_exps.weight", [768, 4096, 512], 39),     # MXFP4 (non-gated)
            ("blk.3.ffn_down_exps.weight", [4096, 768, 512], 39),   # MXFP4
            ("blk.40.ffn_up_exps.weight", [768, 4096, 512], 39),    # MTP layer
        ]
        rep = quant_check.check([(meta, tensors)])
        self.assertEqual(rep.arch, "mistral5")
        self.assertEqual(rep.errors, [])
        self.assertEqual(rep.notes, [])

    def test_parser_finish_unfinished_call(self):
        tools = [{"name": "get_weather"}]
        def run(text, reason, stream_tools):
            p = family_parsers.make_parser("mistral5", thinking=False, tools=tools, stream_tools=stream_tools)
            evs = p.feed(text) + p.finish(reason)
            return ("".join(e.text for e in evs if e.kind == "content"), [e for e in evs if e.kind == "tool_call"],
                    [e for e in evs if e.kind == "tool_start"])
        # the name still arriving: a natural stop keeps the markup as text, a cut turn sends none of it (FamilyParser's rule)
        self.assertEqual(run("Sure.[TOOL_CALLS]get_wea", "stop", True)[0], "Sure.[TOOL_CALLS]get_wea")
        self.assertEqual(run("Sure.[TOOL_CALLS]get_wea", "length", True)[0], "Sure.")
        self.assertEqual(run("[TOOL_CALLS]get_weather[CALL_ID]ab", None, True)[0], "[TOOL_CALLS]get_weather[CALL_ID]ab")
        # arguments held back (stream_tools off): the same rule, the call never reported
        c, calls, _ = run('[TOOL_CALLS]get_weather[ARGS]{"city": "Pa', "stop", False)
        self.assertEqual((c, calls), ('[TOOL_CALLS]get_weather[ARGS]{"city": "Pa', []))
        self.assertEqual(run('[TOOL_CALLS]get_weather[ARGS]{"city": "Pa', "length", False)[:2], ("", []))
        # an announced call (streamed) stays unfinished: its start went out, no tool_call follows (#211)
        c, calls, starts = run('[TOOL_CALLS]get_weather[ARGS]{"city": "Pa', "length", True)
        self.assertEqual((c, calls, len(starts)), ("", [], 1))

    def test_parser_non_object_args_no_stall(self):
        p = family_parsers.Mistral5Parser(stream_tools=True)
        # Non-object payload after [ARGS] must not stall subsequent content or tool calls
        ev = p.feed("[TOOL_CALLS]fn[ARGS][1,2] trailing text") + p.finish()
        texts = "".join(e.text for e in ev if e.kind == "content")
        self.assertIn("[1,2] trailing text", texts)

    def test_tekken_sparse_specials_and_no_shadowing(self):
        # Sparse special_tokens (omitting ranks 2..4, defining rank 5) + regular vocab token matching a special token string
        vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")} for i in range(256)]
        vocab.append({"rank": 256, "token_bytes": base64.b64encode(b"[THINK]").decode("ascii"), "token_str": "[THINK]"})
        data = {
            "config": {
                # (a shortened Tekken v3 pattern: mistral-common's data/tekken_240718.json, llama.cpp's `tekken`)
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s+",
                "default_vocab_size": 256 + 1 + 8,
                "default_num_special_tokens": 8,
                "version": "v15",
            },
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": True},
                {"rank": 1, "token_str": "<s>", "is_control": True},
                {"rank": 5, "token_str": "[THINK]", "is_control": True},
            ],
        }
        tok = stf.TekkenTokenizer(data)
        self.assertEqual(tok.tokens[5], "[THINK]")
        self.assertEqual(tok.tokens[2], "<SPECIAL_2>")
        self.assertEqual(tok.tokens[7], "<SPECIAL_7>")
        # Special token ID 5 must NOT be shadowed by regular vocab token 264 ("[THINK]")
        self.assertEqual(tok.ids["[THINK]"], 5)
        self.assertEqual(tok.encode("[THINK]a", parse_special=True)[0], 5)

    def test_tekken_dir_without_vocab_json(self):
        data = _make_mini_tekken()
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tekken.json"
            out = Path(td) / "tok"
            src.write_text(json.dumps(data), encoding="utf-8")
            stf.extract_tekken(src, out)
            self.assertTrue((out / "tekken.json").exists())
            self.assertFalse((out / "vocab.json").exists())
            fam = families.get("mistral5")
            tok = fam.load_tokenizer(out)
            self.assertIsInstance(tok, stf.TekkenTokenizer)
            self.assertEqual(tok.decode(tok.encode("hello")), "hello")


if __name__ == "__main__":
    unittest.main()
