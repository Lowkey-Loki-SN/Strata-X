// include/strata/x/inkling2_vision.hpp - moex: Inkling 2 Small's image encoder on the GPU (inkling2v:
// Thinking Machines Lab's Inkling-2-Small vision tower and projector from Unsloth's mmproj-BF16.gguf,
// matching llama.cpp tools/mtmd/models/inkling2v.cpp step by step in fp32):
//   * patch embedding (20 x 20 conv as a GEMM over each patch's 1,200 values, no bias), plus the learned 32 x 32
//     position grid bilinearly resampled (align_corners=False) to gh x gw, then the CLS token (class_embd +
//     class_position_embd) prepended at index 0, then pre_ln (LayerNorm, eps 1e-5);
//   * 23 pre-LN ViT blocks: LayerNorm (eps 1e-5), q | k | v with biases, 2D RoPE on q and k (theta 10000,
//     CLS at (0,0), patch (y,x) at (pos_w=x+1, pos_h=y+1), standard paired rotation on [0..31] / [32..63]),
//     bidirectional 16-head attention (head_dim 64, scale 1/8), output projection + bias, LayerScale ls1 + residual,
//     LayerNorm, MLP (4,096, GELU erf) + bias, LayerScale ls2 + residual;
//   * drop CLS token, 2 x 2 spatial merge in row-major (ky, kx, c) order -> [L, 4096], then projector
//     mm.1 (4096 -> 4096, no bias) -> GELU erf -> mm.2 (4096 -> 4608, no bias).
// Deterministic: the same patches give the same rows, bit for bit.
//
// Weights stay in pinned host memory (~630 MiB) and stream into the caller's temporary GPU workspace; zero
// permanent VRAM is held between calls.
// Attributions: Thinking Machines Lab (Apache-2.0), llama.cpp / ggml (MIT); see THIRD_PARTY_NOTICES.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::x {

class Inkling2Vision {
public:
    static constexpr int kLayers = 23, kDim = 1024, kHeads = 16, kHeadDim = 64, kInter = 4096, kPatch = 20, kMerge = 2,
                         kOut = 4608, kGrid = 32;
    static constexpr int kPatchIn = 3 * kPatch * kPatch;     ///< 1,200: a patch's values, (channel, y, x)
    static constexpr int kMergeIn = kDim * kMerge * kMerge;   ///< 4,096: a merged cell's inputs (ky, kx, c)
    static constexpr int kProjHid = 4096;                     ///< mm.1 output width
    static constexpr int kMaxTokens = 4096;                   ///< maximum merged image tokens (mtmd limit)
    static constexpr int kMaxPatches = kMaxTokens * kMerge * kMerge;   ///< 16,384 patches (+1 CLS = 16,385 ViT tokens)

    using HostAlloc = std::function<void*(size_t)>;   ///< pinned host memory (the engine's host_buf)
    using HostFree = std::function<void(void*)>;
    /// A tensor of the mmproj by its GGUF name: its ggml type (0 F32, 30 BF16), its GGUF shape (dim 0 fastest) and its data;
    /// false when the file has no such tensor
    using TensorSource = std::function<bool(const std::string& name, uint32_t& type, std::vector<uint64_t>& shape,
                                            const uint8_t*& data)>;

    Inkling2Vision(HostAlloc alloc, HostFree free);
    ~Inkling2Vision();
    Inkling2Vision(const Inkling2Vision&) = delete;
    Inkling2Vision& operator=(const Inkling2Vision&) = delete;

    /// Every tensor the encoder reads copied into pinned memory, each checked for its type and shape.  Once per run.
    bool load(const TensorSource& src, std::string& err);
    bool loaded() const { return host_ != nullptr; }
    size_t host_bytes() const { return host_bytes_; }

    /// The output rows of a picture of gh x gw patches: (gh / 2) * (gw / 2) merged tokens (no newline token)
    static int64_t rows_of(int gh, int gw) { return (int64_t) (gh / kMerge) * (gw / kMerge); }
    /// The device workspace encode() needs for such a picture (0: not a picture it takes - both sides even and >= 2,
    /// at most kMaxPatches patches)
    static size_t workspace_bytes(int gh, int gw);

    /// One picture: `patches` (gh * gw rows of kPatchIn floats in reading order, serve/vision_inkling2_plan.py patches_of) ->
    /// `rows` (rows_of() x kOut floats).  On GPU `stream` with the cuBLAS handle `blas` (its stream set, its math mode
    /// pedantic for the call and restored), the weights copied on `copy_stream`; `workspace` holds workspace_bytes().
    /// Synchronous: `rows` is written when it returns.
    bool encode(void* blas, void* stream, void* copy_stream, void* workspace, size_t ws_bytes, const float* patches, int gh, int gw,
                float* rows, std::string& err);

private:
    HostAlloc alloc_;
    HostFree free_;
    uint8_t* host_ = nullptr;
    size_t host_bytes_ = 0;
};

}  // namespace strata::x
