# Third-party notices

Strata-X includes code, templates and text from the projects below. Each one's copyright notice and license are kept
here; the two long license texts are in `LICENSES/`. These files keep their own licenses: the MIT grant in `LICENSE`
does not replace them (`serve/family_templates/hy4.jinja` stays under the Tencent Hy License, its Section 10 included).
Vendored libraries keep their license files in place: `third_party/ggml/LICENSE` and `sycl/third_party/ggml/LICENSE`
(llama.cpp / ggml), `sycl/include/dpct/LICENSE.TXT` (Apache-2.0 with LLVM exception) and `serve/web/fonts/OFL.txt`.
Upstream Strata's own credits are in `docs/DETAILS.md` ("Credits and licenses"); its `tools/quantscope.py` comes
from https://github.com/1872183316/quantscope (MIT OR Apache-2.0; its MIT notice: Copyright (c) 2026 1872183316). The lists below name the
main files; others say at the code where they follow these projects.

## llama.cpp / ggml

https://github.com/ggml-org/llama.cpp - MIT License (full text in `third_party/ggml/LICENSE`):

    Copyright (c) 2023-2026 The ggml authors

Strata-X's kernels, quantization formats, tokenizer tables and model graphs follow llama.cpp in many places, some
operation for operation: for example `src/kernels/cpu/mx_avx2.cpp` and `src/kernels/cpu/mx_avx512.cpp` (ggml-cpu's
dot products), `src/kernels/cuda/iq_kernels.cu`, `tools/strata_unicode_tables.py` (generated from llama.cpp's
`unicode-data.cpp`), `tools/strata_tokenizer_families.py` (llama.cpp's pre-tokenizer patterns), `moex/ref/`,
`include/strata/x/dsv4_kernels.hpp`, `include/strata/x/inkling2_kernels.hpp`, `src/x/inkling2.cpp`,
`src/x/inkling2_kernels.cu`, `include/strata/x/inkling2_vision.hpp`, `src/x/inkling2_vision.cu`,
`serve/vision_inkling2_plan.py`, `moex/tools/inkling2/dspark_to_gguf.py`, `src/x/bailingmoe3.cpp`,
`include/strata/x/bailingmoe3_kernels.hpp`, `src/x/bailingmoe3_kernels.cu` (`inkling2` / `inkling2v` and
`bailingmoe3` GGUF layouts, image preprocessing, ggml quant helpers, and graph conventions), `serve/family_parsers.py`
(`Inkling2Syntax` block grammar docstring from `common/parsers/inkling.cpp`), and the drafters and MTP blocks in
`src/x/` that run as llama.cpp runs them.

## Project Maya

https://github.com/mw00/project-maya - MIT License:

    Copyright (c) 2026 Peasant Smith and the Project Maya contributors
    Copyright (c) 2026 Niko1221 and the Strata contributors

- `src/x/kernels.cu`: `scores_tiled_kernel`, adapted from Project Maya's `dsa_score_tiled_kernel`; its sums are
  rearranged to match `scores_w_kernel` bit for bit.
- `src/x/dsv41_kernels.cu`: `e2m1_code`; `src/x/dsv4_kernels.cu`: `ue8m0_val` - from Project Maya's DeepSeek kernels.

## DeepSeek

https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (`inference/`, `encoding/`) and
https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash - MIT License:

    Copyright (c) 2023 DeepSeek

- `serve/vision_dsv41.py`, `serve/vision_dsv41_plan.py`: ports of the V4.1 release's `inference/vision.py` and
  `inference/image_processor.py`; `src/x/dsv41_vision.cu` and `include/strata/x/dsv41_vision.hpp` follow that port.
- `serve/family_templates/deepseek41.jinja`: the V4.1 release's `encoding/encoding.py` as a chat template; the
  `deepseek41` parser in `serve/family_parsers.py` follows its grammar.
- `moex/tools/dsv41/engram_hash.hpp`: the V4.1 release's `NgramHashState` (`inference/engram.py`) in C++.
- `moex/tools/dsv41/ref/` and `moex/tools/dsv41/engram_tables.py`: lines that follow the V4.1 release's
  `inference/model.py`, `inference/kernel.py` and `inference/engram.py`.
- `serve/family_templates/deepseek4.jinja`: Unsloth's version of DeepSeek-V4-Flash's chat template (below).

## Unsloth

https://huggingface.co/unsloth - Apache License 2.0 (`LICENSES/Apache-2.0.txt`):

    Copyright 2026-present Unsloth

- `serve/family_templates/deepseek4.jinja`: the template from Unsloth's DeepSeek-V4-Flash GGUF ("Unsloth template
  fixes"), with its notice in the file.

## Z.AI (GLM)

https://huggingface.co/zai-org/GLM-5.3-Flash - MIT License:

    Copyright (c) 2026 Z.AI Co., Ltd

- `serve/family_templates/glm5.jinja`: the release's chat template.

## Xiaomi (MiMo)

https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD - MIT License (the release's model card; it names no copyright line)

- `serve/family_templates/mimo2.jinja`: the release's chat template.

## Tencent (Hy)

https://huggingface.co/tencent/Hy4-flash - Tencent Hy License, Version 1.0 (`LICENSES/Tencent-Hy-License-1.0.txt`)

- `serve/family_templates/hy4.jinja`: the release's chat template, changed as its first line says.

## Baidu (ERNIE)

https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-FP8 - Apache License 2.0 (`LICENSES/Apache-2.0.txt`):

    Copyright © 2026 Baidu. All Rights Reserved.

- `serve/family_templates/ernie55.jinja`: the release's `encoding_ernie.py` (`render_chat`) as a chat template.
- `serve/family_parsers.py`: the `ernie55` tool-call parser follows the release's `decoding_ernie.py` grammar.

## Thinking Machines Lab (Inkling 2)

https://huggingface.co/thinkingmachines/Inkling-2-Small - Apache License 2.0 (`LICENSES/Apache-2.0.txt`, as stated on the release's model card; it names no copyright line)

- `serve/family_templates/inkling2.jinja`: adapted from the release's `chat_template.jinja` (modified to omit
  training-only `{% generation %}` markers and parse JSON-string `tool_call` arguments via `from_json`, as noted at
  the top of the file).
- `serve/family_parsers.py`: the `inkling2` structured output and tool-call parser follows the release's token grammar.
- `src/x/inkling2.cpp`, `src/x/inkling2_dspark.cpp`, `include/strata/x/inkling2_kernels.hpp`,
  `src/x/inkling2_kernels.cu`, `include/strata/x/inkling2_vision.hpp`, `src/x/inkling2_vision.cu`,
  `serve/vision_inkling2_plan.py`, `moex/tools/inkling2/dspark_to_gguf.py`: model architecture, vision tower /
  image processor specification, and DSpark/DFlare drafter specification.

## inclusionAI / Ant Group (Ling-3 / BailingMoE3)

https://huggingface.co/inclusionAI/Ling-3.1-flash and https://huggingface.co/inclusionAI/Ling-3.2-flash:
- Model releases and chat templates: MIT License (per each release's model card; neither names a copyright line).
- `modeling_bailing_moe_v3.py` and `modeling_bailing_moe_v3_vl.py` (architecture references): Apache License 2.0
  (`LICENSES/Apache-2.0.txt`):

    Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.

- `image_processing_bailingmm2.py` (image preprocessor reference): Apache License 2.0 (`LICENSES/Apache-2.0.txt`):

    Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.

- `serve/family_templates/ling3.jinja`: adapted from Ling-3.1-flash's `chat_template.jinja` (MIT; modified with
  empty-message / `is string` guards, `content` local variable, and `from_json` for string `tool_calls[].arguments`,
  as noted at the top of the file).
- `serve/family_templates/ling32.jinja`: adapted from Ling-3.2-flash's `chat_template.jinja` (MIT; modified with
  `from_json` for string `tool_calls[].arguments` and OpenAI/Responses `image_url` / `input_image` / `input_text`
  content part types, as noted at the top of the file).
- `src/x/bailingmoe3.cpp`, `include/strata/x/bailingmoe3_kernels.hpp`, `src/x/bailingmoe3_kernels.cu`: BailingMoE3
  model architecture (KDA + Gated MLA + grouped top-k MoE + post-SiLU SwiGLU clamp + NextN MTP + Ling-3.2 `[8, 12, 12]`
  `video_rope` M-RoPE), following `modeling_bailing_moe_v3.py`, `modeling_bailing_moe_v3_vl.py` (Apache-2.0), and
  llama.cpp's `src/models/bailingmoe3.cpp` (MIT).
- `include/strata/x/ling32_vision.hpp`, `src/x/ling32_vision.cu`, `serve/vision_ling32_plan.py`: Ling-3.2-flash GPU
  vision encoder (`BailingMoeV3VLVisionModel` + `linear_proj`) and image preprocessor, following
  `modeling_bailing_moe_v3_vl.py` and `image_processing_bailingmm2.py` (Apache-2.0).
- `moex/tools/ling3/ling3_stream_convert.cu`, `moex/tools/ling3/prep_meta_and_calib.py`,
  `moex/tools/ling3/stream_pipeline.py`: streaming FP8-to-GGUF converter following llama.cpp's `bailingmoe3` GGUF
  mapping and metadata conventions (MIT) and `modeling_bailing_moe_v3_vl.py` (Apache-2.0) for the calibration forward pass.

## vLLM and SGLang

https://github.com/vllm-project/vllm and https://github.com/baidu/vLLM-ERNIE - Apache License 2.0
(`LICENSES/Apache-2.0.txt`):

    Copyright contributors to the vLLM project

https://github.com/sgl-project/sglang - Apache License 2.0 (`LICENSES/Apache-2.0.txt`):

    Copyright 2023-2024 SGLang Team
    Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.    (its ERNIE files)

- `moex/tools/ernie55/ref/model.py`, `include/strata/x/ernie_kernels.hpp`, `src/x/ernie.cpp`: written from vLLM-ERNIE's
  and SGLang's ERNIE code; `mhc_pre` and the other functions that cite vLLM or vLLM-ERNIE code at their definition
  follow it.
- `serve/vision_hy4.py`, `include/strata/x/hy4_vision.hpp`, `src/x/hy4_vision.cu`: Hy4-flash's image encoder after
  vLLM's; `serve/vision_hy4_plan.py` (`smart_resize`, `normalizer` and `to_rgb_array`) and
  `serve/vision_inkling2_plan.py` (`normalizer` and `to_rgb_array`, copied from `serve/vision_hy4_plan.py`) follow
  vLLM's image processor helpers.
- `src/x/hy4_dfly.cpp`: Hy4-flash's DFly2 drafter as vLLM runs it.
- ERNIE-5.5's DSpark drafter in `src/x/dspark.cpp` (`load_dspark_ernie` and its `ernie` branches) and
  `moex/tools/ernie55/ref/dspark_accept.py`: the draft step as vLLM-ERNIE's DSpark (`nvidia/dspark.py`) and vLLM's DSpark
  speculator run it.
- `src/x/inkling2_dspark.cpp`, `src/x/inkling2_kernels.cu`, `moex/tools/inkling2/dspark_to_gguf.py`: the Markov RNN
  head gate update in Inkling 2's DSpark/DFlare drafter follows SGLang's Apache-2.0 `RNNHead` (`_rnn_step` in
  `python/sglang/srt/models/dspark.py`, commit `f4284f2`).

## Mistral AI (Mistral 5 / NemoChonk & mistral-common)

https://github.com/mistralai/mistral-common - Apache License 2.0 (`LICENSES/Apache-2.0.txt`):

    Copyright 2024 Mistral AI

https://github.com/mistral/Mistral5-NemoChonk-Preview (Mistral's vLLM fork, with the model code) - Apache License 2.0
(`LICENSES/Apache-2.0.txt`):

    Copyright contributors to the vLLM project

The models themselves (https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview and the quantized
https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300: their weights, `params.json` and
`tekken.json`) are under the Mistral 5 Ecosystem Open-Weight License, not Apache-2.0, and no part of them is in this
repository: the converter and the tokenizer export read a user's own download (the tests' small Tekken fixtures use
llama.cpp's GPT-4o pre-tokenizer pattern, already in `tools/strata_tokenizer_families.py`, and a shortened form of the
Tekken v3 pattern of `mistral-common`'s `data/tekken_240718.json` - llama.cpp's `tekken` pre-tokenizer).

- `tools/strata_tokenizer_families.py`: `TekkenTokenizer` and `extract_tekken` follow `mistral-common`'s Tekken v15
  special-token numbering, byte-level BPE rank table, and regex splitting (`tekken.py`).
- `serve/family_templates/mistral5.jinja` and `serve/family_parsers.py` (`Mistral5Syntax`, `Mistral5Parser`): follow
  `mistral-common` v15 chat/thinking/tool-call token syntax (`[SYSTEM_PROMPT]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`,
  `[ARGS]`, `[TOOL_RESULTS]`); `Mistral5Parser`'s streaming also follows the vLLM fork's Rust parser
  (`rust/src/parser/src/{reasoning,tool}/mistral.rs`, Apache-2.0, below).  `serve/families.py`'s `_mistral_tools_json`
  and `serve/frontend.py`'s `_coalesce_parts` / `_v15_user_messages` write the tools and take the user messages as
  `mistral-common`'s `Tool.from_openai`, `InstructRequestNormalizerV15` and `encode_user_content` (`force_img_first`,
  `_maybe_put_image_first`) do in 1.11.7.
- `serve/vision_mistral5_plan.py`: Pixtral image resizing, CLIP normalization, and patch packing follow
  `mistral-common`'s `ImageEncoder` (`image.py`).
- `src/x/mistral5.cpp`, `include/strata/x/mistral5_kernels.hpp`, `src/x/mistral5_kernels.cu`,
  `include/strata/x/mistral5_vision.hpp`, `src/x/mistral5_vision.cu`, `moex/tools/mistral5/convert_gguf.cpp`,
  `moex/tools/mistral5/ref/model.py`: Mistral 5 architecture (3-stream Wide Residual, Gated DeltaProduct, NoPE Sparse
  MQA + FP8 DSA Lightning Indexer, clamped squared-ReLU FFNs, Shortcut Latent MXFP4 MoE, 3-token MTP, and Pixtral
  vision encoder) following `mistral/Mistral5-NemoChonk-Preview` (Apache-2.0).

## Xolotl and Delta

https://github.com/Indras-Mirror/Xolotl - MIT License, as its LICENSE read when the fixes below were taken from it:

    Copyright (c) 2026 Niko1221 and the Strata contributors

https://github.com/musicurgy/delta-inference-engine - MIT License:

    Copyright (c) 2026 Niko1221 and the Strata contributors
    Copyright (c) 2026 musicurgy (Delta Inference Engine)

- `serve/server.py`: a fix re-written from Xolotl #79; `serve/family_parsers.py` and its test in
  `serve/test_deepseek41.py`: Xolotl #106, via Delta 730cfb42. Both are credited at the code.
- `serve/server.py`: the "wrap" loop recovery, an idea Xolotl had first (credited at the code).
- `moex/tools/dsv41/cost_model.py`: uses Xolotl's published measurements.

## PyTorch and Pillow

- `serve/vision_hy4_plan.py`: `_aa_bicubic`, `_int16_weights` and `_resample_axis` transcribe PyTorch's uint8
  antialiased bicubic resize, which PyTorch derives from Pillow-SIMD's `Resample.c`.

PyTorch (https://github.com/pytorch/pytorch) - BSD 3-Clause License:

    From PyTorch:

    Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
    Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
    Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
    Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
    Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
    Copyright (c) 2011-2013 NYU                      (Clement Farabet)
    Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
    Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
    Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

    From Caffe2:

    Copyright (c) 2016-present, Facebook Inc. All rights reserved.

    All contributions by Facebook:
    Copyright (c) 2016 Facebook Inc.

    All contributions by Google:
    Copyright (c) 2015 Google Inc.
    All rights reserved.

    All contributions by Yangqing Jia:
    Copyright (c) 2015 Yangqing Jia
    All rights reserved.

    All contributions by Kakao Brain:
    Copyright 2019-2020 Kakao Brain

    All contributions by Cruise LLC:
    Copyright (c) 2022 Cruise LLC.
    All rights reserved.

    All contributions by Tri Dao:
    Copyright (c) 2024 Tri Dao.
    All rights reserved.

    All contributions by Arm:
    Copyright (c) 2021, 2023-2024 Arm Limited and/or its affiliates

    All contributions from Caffe:
    Copyright(c) 2013, 2014, 2015, the respective contributors
    All rights reserved.

    All other contributions:
    Copyright(c) 2015, 2016 the respective contributors
    All rights reserved.

    Caffe2 uses a copyright model similar to Caffe: each contributor holds
    copyright over their contributions to Caffe2. The project versioning records
    all such contribution and copyright details. If a contributor wants to further
    mark their specific copyright on a particular contribution, they should
    indicate their copyright solely in the commit message of the change when it is
    committed.

    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    1. Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    2. Redistributions in binary form must reproduce the above copyright
       notice, this list of conditions and the following disclaimer in the
       documentation and/or other materials provided with the distribution.

    3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
       and IDIAP Research Institute nor the names of its contributors may be
       used to endorse or promote products derived from this software without
       specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
    ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
    LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
    SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
    INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
    ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.

Pillow (https://github.com/python-pillow/Pillow) - MIT-CMU License (also known as HPND):

    The Python Imaging Library (PIL) is

        Copyright © 1997-2011 by Secret Labs AB
        Copyright © 1995-2011 by Fredrik Lundh and contributors

    Pillow is the friendly PIL fork. It is

        Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

    By obtaining, using, and/or copying this software and/or its associated
    documentation, you agree that you have read, understood, and will comply
    with the following terms and conditions:

    Permission to use, copy, modify and distribute this software and its
    documentation for any purpose and without fee is hereby granted,
    provided that the above copyright notice appears in all copies, and that
    both that copyright notice and this permission notice appear in supporting
    documentation, and that the name of Secret Labs AB or the author not be
    used in advertising or publicity pertaining to distribution of the software
    without specific, written prior permission.

    SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
    SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
    IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
    INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
    LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
    OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
    PERFORMANCE OF THIS SOFTWARE.

## The MIT License

The MIT notices above (llama.cpp / ggml, Project Maya, DeepSeek, Z.AI, Xiaomi, inclusionAI (Ling-3.1-flash / Ling-3.2-flash), Xolotl and Delta) refer to this text:

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
