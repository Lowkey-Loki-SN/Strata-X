// include/strata/x/ling32_vision.hpp - moex: Ling-3.2-flash's image encoder on the GPU (BailingMoeV3VLVisionModel:
// Qwen3-VL ViT without DeepStack + 2-layer linear_proj, read directly from vision.safetensors):
//   * patch embedding (2 x 16 x 16 Conv3d as a GEMM over each patch's 1,536 values + bias), plus bilinearly
//     interpolated 48 x 48 position grid (fast_pos_embed_interpolate, align_corners=True endpoints) in 2 x 2
//     merge-block patch order (mh, mw, kh, kw);
//   * 27 pre-LN ViT blocks: LayerNorm (eps 1e-6), q | k | v with biases, 2D RoPE on q and k (head_dim 72,
//     rot_dim 36 = 18 row + 18 col freqs, theta 10000, rotate_half split-half), bidirectional 16-head attention
//     (scale 1 / sqrt(72)), output projection + bias + residual, LayerNorm (eps 1e-6), MLP (4,304, gelu_pytorch_tanh)
//     + bias + residual;
//   * merger.norm (LayerNorm, eps 1e-6, pre-merge) -> view [L, 4608] (already contiguous in merge-block order) ->
//     linear_proj.0 (4608 -> 4096 + bias) -> GELU (erf) -> linear_proj.2 (4096 -> 4096 + bias).
// Deterministic: the same patches give the same rows, bit for bit.
//
// Weights stay in pinned host memory (~870.5 MiB) and stream into the caller's temporary GPU workspace; zero
// permanent encoder VRAM is held between calls (enabling vision allocates ~3 MiB/GPU at 256K or ~12 MiB/GPU at 1M
// for the M-RoPE position table).
// Provenance: follows inclusionAI/Ling-3.2-flash modeling_bailing_moe_v3_vl.py (Apache-2.0; see THIRD_PARTY_NOTICES.md).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::x {

class Ling32Vision {
public:
    static constexpr int kLayers = 27, kDim = 1152, kHeads = 16, kHeadDim = 72, kInter = 4304, kPatch = 16, kTemporal = 2,
                         kMerge = 2, kOut = 4096, kGrid = 48;
    static constexpr int kPatchIn = 3 * kTemporal * kPatch * kPatch;   ///< 1,536: (channel, temporal, py, px)
    static constexpr int kMergeIn = kDim * kMerge * kMerge;            ///< 4,608: 4 contiguous merge-block tokens of 1,152
    static constexpr int kProjHid = 4096;                              ///< linear_proj.0 output width
    static constexpr int kMaxTokens = 4096;                            ///< max_pixels / (32 * 32) = 4,194,304 / 1,024
    static constexpr int kMaxPatches = kMaxTokens * kMerge * kMerge;   ///< 16,384 patches

    using HostAlloc = std::function<void*(size_t)>;   ///< pinned host memory (the engine's host_buf)
    using HostFree = std::function<void(void*)>;

    Ling32Vision(HostAlloc alloc, HostFree free);
    ~Ling32Vision();
    Ling32Vision(const Ling32Vision&) = delete;
    Ling32Vision& operator=(const Ling32Vision&) = delete;

    /// Read all 333 model.visual.* and linear_proj.* tensors from vision.safetensors into pinned host memory,
    /// validating every dtype, shape, and file offset.  Once per run.
    bool load(const std::string& safetensors_path, std::string& err);
    bool loaded() const { return host_ != nullptr; }
    size_t host_bytes() const { return host_bytes_; }

    /// Merged output token rows of a picture of gh x gw patches: (gh / 2) * (gw / 2)
    static int64_t rows_of(int gh, int gw) { return (int64_t) (gh / kMerge) * (gw / kMerge); }
    /// Device workspace encode() needs (0 if dimensions are invalid: both sides must be even, >= 2, and gh * gw <= kMaxPatches)
    static size_t workspace_bytes(int gh, int gw);

    /// Encode one picture: `patches` (gh * gw rows of kPatchIn floats in merge-block (mh, mw, kh, kw) order from
    /// serve/vision_ling32_plan.py patches_of) -> `rows` (rows_of() x kOut floats).  Synchronous.
    bool encode(void* blas, void* stream, void* copy_stream, void* workspace, size_t ws_bytes, const float* patches, int gh, int gw,
                float* rows, std::string& err);

private:
    HostAlloc alloc_;
    HostFree free_;
    uint8_t* host_ = nullptr;
    size_t host_bytes_ = 0;
};

}  // namespace strata::x
