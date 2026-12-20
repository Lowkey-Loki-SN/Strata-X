// include/strata/x/mistral5_vision.hpp - Pixtral vision encoder on the GPU for Mistral 5 (NemoChonk Nano & Flash):
//   * patch_conv (14 x 14 Conv2d, no bias -> GEMM over [N, 588] patches in row-major (gh, gw) order)
//   * ln_pre (RMSNorm, eps 1e-5)
//   * 30 pre-RMSNorm ViT blocks (dim 2048, inter 6144, heads 16, head_dim 128, no bias):
//     - 2D RoPE on Q and K (theta 10000: freqs_h = even freqs on pairs 0..31, freqs_w = odd freqs on pairs 32..63)
//     - Bidirectional 16-head self-attention (scale 1 / sqrt(128))
//     - SwiGLU MLP: silu(w1(x)) * w3(x) -> w2
//   * pre_mm_projector_norm (RMSNorm, eps 1e-5)
//   * 2 x 2 channel-major patch_merger: unfold (gh/2, 2, gw/2, 2, D) -> (L, D, 2, 2) -> (L, 4*D) -> merging_layer
//   * vision_language_adapter: w_in -> GELU(approximate="tanh") -> w_out (3072 for Nano, 4096 for Flash)
//
// Weights stay in pinned host memory (~3.11 GiB BF16) and stream layer-by-layer into the caller's temporary GPU
// workspace; zero permanent encoder VRAM is held between calls.
// Provenance: follows mistral/Mistral5-NemoChonk-Preview pixtral.py (Apache-2.0; see THIRD_PARTY_NOTICES.md).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::x {

class Mistral5Vision {
public:
    static constexpr int kLayers = 30, kDim = 2048, kHeads = 16, kHeadDim = 128, kInter = 6144, kPatch = 14, kMerge = 2;
    static constexpr int kPatchIn = 3 * kPatch * kPatch;   ///< 588: (C=3, py=14, px=14)
    static constexpr int kMergeIn = kDim * kMerge * kMerge;   ///< 8192: channel-major (D, 2, 2)
    static constexpr int kMaxGrid = 110;                      ///< max_image_size / patch_size = 1540 / 14
    static constexpr int kMaxPatches = kMaxGrid * kMaxGrid;   ///< 12,100 patches -> 3,025 merged tokens

    using HostAlloc = std::function<void*(size_t)>;
    using HostFree = std::function<void(void*)>;

    Mistral5Vision(HostAlloc alloc, HostFree free);
    ~Mistral5Vision();
    Mistral5Vision(const Mistral5Vision&) = delete;
    Mistral5Vision& operator=(const Mistral5Vision&) = delete;

    /// Read all vision_encoder.*, pre_mm_projector_norm.*, patch_merger.*, vision_language_adapter.* tensors from
    /// safetensors (single file or directory) into pinned host memory, validating shapes & dtypes.
    bool load(const std::string& safetensors_path, int expected_out_dim, std::string& err);
    bool loaded() const { return host_ != nullptr; }
    int out_dim() const { return out_dim_; }
    size_t host_bytes() const { return host_bytes_; }

    /// Merged output token rows of a picture of gh x gw patches: (gh / 2) * (gw / 2)
    static int64_t rows_of(int gh, int gw) { return (int64_t) (gh / kMerge) * (gw / kMerge); }
    /// Device workspace encode() needs (0 if dimensions are invalid: even >= 2, <= kMaxGrid, gh * gw <= kMaxPatches)
    static size_t workspace_bytes(int gh, int gw, int out_dim = 3072);

    /// Encode one picture: `patches` (gh * gw rows of kPatchIn floats, row-major (py, px) patches from
    /// serve/vision_mistral5_plan.py) -> `rows` (rows_of() x out_dim floats). Synchronous.
    bool encode(void* blas, void* stream, void* copy_stream, void* workspace, size_t ws_bytes, const float* patches,
                int gh, int gw, float* rows, std::string& err);

private:
    HostAlloc alloc_;
    HostFree free_;
    uint8_t* host_ = nullptr;
    size_t host_bytes_ = 0;
    int out_dim_ = 3072;
};

}  // namespace strata::x
