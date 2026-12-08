// VGGT-Omega compute graph for ggml (mapggml).
//
// Layout contract (official vggt-omega architecture, patch 16):
//   images:   {W, H, 3, S}  f32 in [0, 1]; the aggregator-internal ResNet
//             mean/std is applied as the first graph op
//   tokens:   {C, T, B}  f32, C contiguous per token
//   attention q/k/v: {dh, nh, T, B} views of the qkv projection, permuted to
//             {dh, T, nh, B} for ggml flash_attn_ext (no mask)
//   rope:     DINOv3-style axial rope with normalized coords; per-token
//             cos/sin rows [64] are precomputed on the host (identity rows
//             for camera/register tokens) and fed as {64, 1, T, 1} inputs
//   feature maps: {W', H', C', B} as required by ggml_conv_2d
//
// The graph is rebuilt whenever (S, H, W) changes; weights are staged once.
#pragma once

#include "backend.hpp"
#include "gguf_loader.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mapggml {

// Explicit runtime switches. Everything that used to travel through
// environment variables (MAPGGML_DUMP_STAGE / MAPGGML_DOT) goes through
// this struct, so behavior is reproducible from the call site alone.
struct RuntimeOptions {
    // Stage-dump directory (only effective in builds compiled with
    // MAPGGML_ENABLE_DUMP=ON): after each run() the selected intermediate
    // tensors are written as <dir>/*.bin for parity debugging. "" = off.
    std::string dump_dir;
    // Optional path for ggml_graph_dump_dot (graph-shape debugging aid).
    // "" = off.
    std::string dot_path;
    // Export the aggregator's cached-layer token outputs through
    // VGGTOutputs::cached_tokens (token-consuming models such as QuerySplat
    // build their decoder on top of them). Costs one set_output pin per
    // cached layer (~2C*Nagg*S*4B live working set each) - off by default.
    bool expose_tokens = false;
    // F32-accuracy attention: build attention from explicit F32
    // softmax/matmul ops instead of ggml_flash_attn_ext (whose CUDA kernels
    // convert F32 K/V to F16 — ~5e-4 relative per call, amplified through 24
    // aggregator blocks). Costs T^2 score memory; parity-critical CUDA runs
    // need it (torch computes attention in exact F32). On CPU/Vulkan the
    // flash path is already F32-exact, so the attention part is a no-op
    // there. It also dequantizes Q8_0/Q4_x/Q5_x Linear weights to F32 per
    // call on CPU/CUDA, whose quantized GEMMs otherwise quantize the
    // activation too (see lin()). Off by default.
    bool f32_accuracy = false;
    // Pi4 encoder F16 activations (CUDA only): the 24-block encoder stack
    // runs with F16 activations end-to-end (one cast in after patch_embed,
    // one cast out after enc.projection; norm/GN keep F32 accumulation via
    // ggml patch 0005, flash-attn K/V are F16 anyway). No per-call casts:
    // small weights are cast once per build and cached. Off by default —
    // the existing gates stay bit-identical; the F16 noise floor needs its
    // own gate calibration. No-op on CPU and for other models.
    bool f16_activations = false;
    // Pi4 tracking: build the motion decoder (8 frame/global steps over the
    // geometry-decoder initial/readout tokens) and export its patch tokens
    // through VGGTOutputs::motion_tokens. Off by default — the official
    // model only runs motion when query_frame is given, and the geometry
    // path must stay bit-identical for the existing gates.
    bool tracking = false;
    // Pi4 tracking query frame: the frame whose pixels are tracked across
    // all frames (official query_frame; the head's reference frame). The
    // head runs in rotated order (s+q)%S and outputs are restored.
    int query_frame = 0;
    // Camera-only graph: skip the dense (DPT depth) head, leaving
    // VGGTOutputs::depth/depth_conf empty - the official
    // VGGTEncoder.predict_cameras path ("without decoding depths"), used by
    // evaluators that only need poses for extra views. Honored by the
    // vggt-omega builder; others ignore it. Off by default.
    bool cameras_only = false;
    // MoGe-2 output resolution override. The official model feeds the encoder
    // an image resized to (base_h*14, base_w*14) but resizes the raw head
    // output (at base*16) to the ORIGINAL image size, so its outputs — and
    // therefore the focal/shift solve and force_projection — live at the
    // original resolution, not at the patch-grid input resolution. Setting
    // these reproduces that exactly; 0 keeps the historical behavior (output
    // == input), which every existing gate relies on. Honored only by the
    // moge2 builder.
    int out_height = 0;
    int out_width = 0;
};

struct VGGTOutputs {
    // pose_enc {S, 9} f32: absT 3 + quaR 4 + FoV 2 (fov passed through
    // relu(x) + 0.01, translation/quaternion linear)
    std::vector<float> pose_enc;
    // dense head outputs {S, H, W}: depth = exp(logits),
    // depth_conf = 1 + exp(logits)
    std::vector<float> depth;
    std::vector<float> depth_conf;
    // Original-VGGT point head outputs {S, H, W, 3} / {S, H, W}
    // (empty for vggt-omega, which has no point head)
    std::vector<float> world_points;
    std::vector<float> world_points_conf;
    // Pi3 outputs (empty for the VGGT builders). camera_poses are the
    // camera-to-world 4x4 matrices (row-major, S*16) after the host-side
    // SVD orthogonalization of the raw head output; pose_raw is the
    // pre-SVD fc_t|fc_rot stack (S*12); conf holds RAW logits (the
    // official model documents sigmoid() for probabilities).
    std::vector<float> camera_poses;   // {S, 4, 4}
    std::vector<float> pose_raw;       // {S, 12} (pi3) / {S, 7} (mapanything)
    std::vector<float> local_points;   // {S, H, W, 3}
    std::vector<float> conf;           // {S, H, W}
    // MapAnything outputs (empty for the other builders). mask is the
    // sigmoid probability; metric_scale = exp(scale-token head).
    std::vector<float> mask;           // {S, H, W}
    float metric_scale = 0.0f;
    // vggt-omega text alignment (enable_alignment=True checkpoints): the
    // L2-normalized language-aligned embedding {2048} read out of the
    // final cached layer (empty when the GGUF carries no text head)
    std::vector<float> text_embedding;
    // Pi4 tracking (RuntimeOptions::tracking): motion-decoder patch tokens
    // {C, P, S} f32 in ggml ne0-fast layout (flat addr = c + C*(p + P*s)),
    // i.e. the readout output minus the 5 register tokens. Empty otherwise.
    std::vector<float> motion_tokens;
    // Pi4 tracking head outputs (empty unless tracking): tracks_2d pixel
    // coordinates {S, H, W, 2} (x, y) in the FULL-resolution grid, relative
    // to the query frame; visibility / tracking confidence {S, H, W} are
    // sigmoid PROBABILITIES (the official prediction convention).
    std::vector<float> tracks;           // {S, H, W, 2}
    std::vector<float> visibility;       // {S, H, W} probabilities
    std::vector<float> track_conf;       // {S, H, W} probabilities
    // Pi4 motion mask + lifted tracks (empty unless tracking):
    // dynamic_mask {S, H, W} sigmoid probabilities; tracks_3d {S, H, W, 3}
    // metric world points sampled at the track coordinates, NaN outside
    // the frame (the official lift_tracks convention).
    std::vector<float> dynamic_mask;     // {S, H, W} probabilities
    std::vector<float> tracks_3d;        // {S, H, W, 3} metric, NaN-padded
    // MoGe-2 monocular family (empty for every other builder). intrinsics are
    // the NORMALIZED 3x3 (fx, fy relative to the image width / height, cx =
    // cy = 0.5) recovered host-side from the point map; normal is the
    // L2-normalized normal map and stays empty when the GGUF carries no
    // normal head (moge-2-vitl has none).
    std::vector<float> intrinsics;       // {S, 3, 3} row-major
    std::vector<float> normal;           // {S, H, W, 3}
    // Token-consumer support (RuntimeOptions::expose_tokens): the
    // aggregator's cached-layer outputs {2*embed_dim, Nagg, S} f32, appended
    // per layer in cached_layer_idx order (each block contiguous, ne[0]
    // fastest). Per layer this is torch (S, Nagg, 2*embed_dim) under the
    // repo's memory-order rules (numpy reshape(d, c, b, a) for ggml
    // ne{a, b, c, d}). Empty unless requested at construction.
    std::vector<float> cached_tokens;
    // The cached layer indices behind cached_tokens (e.g. {4, 11, 17, 23}).
    std::vector<int> cached_layer_idx;
    // Tokens per view ahead of the patch rows: [0] = camera token,
    // [1 .. patch_token_start) = register tokens (patch_token_start
    // == 1 + num_register_tokens). The final cached layer's first
    // patch_token_start rows are the camera/register tokens; patch rows
    // start there in every cached layer.
    int patch_token_start = 0;
    // Geometry of the dense outputs. vggt-omega produces the input
    // resolution (pixel-shuffle head); original-VGGT produces the
    // patch-aligned resolution (Hp*patch, Wp*patch), which differs from the
    // input whenever H/W are not multiples of the patch size.
    int out_h = 0;
    int out_w = 0;
    // wall-clock timings (ms) filled by run(): "build_graphs",
    // "stage1_backbone", "stage2_aggregator", "stage3_heads",
    // "inference_total" (used by the CLI --timing JSON)
    std::map<std::string, double> timing_ms;
};

class VGGTRuntime {
   public:
    // Does not take ownership of the GGUFModel; it must outlive the runtime.
    VGGTRuntime(const GGUFModel& model, Backend backend, int n_views,
                int height, int width,
                const RuntimeOptions& opts = RuntimeOptions());
    // Another view count / resolution on the SAME staged weights: the graph
    // is built anew, the weight buffer of `weights` is shared, not copied
    // (one 1B-model buffer instead of one per shape). `weights` must be
    // valid and outlive this runtime.
    VGGTRuntime(const VGGTRuntime& weights, int n_views, int height, int width,
                const RuntimeOptions& opts = RuntimeOptions());
    ~VGGTRuntime();

    // images_f32: S*3*H*W floats in [0,1], torch (S,3,H,W) order.
    // Returns false and logs on failure.
    bool run(const float* images_f32, VGGTOutputs& out);

    // False when construction failed (unknown architecture / init error);
    // run() would return false as well.
    bool valid() const { return impl_ != nullptr; }

    int n_views() const { return s_; }
    int height() const { return h_; }
    int width() const { return w_; }

    // Public nested types: Impl is the vggt-omega builder (registered as
    // "vggt_omega"); VGGTImpl is the original-VGGT builder ("vggt");
    // Pi3Impl is the Pi3 builder ("pi3"). All implement IGraphBuilder
    // (see graph_builder.hpp).
    struct Impl;
    struct VGGTImpl;
    struct Pi3Impl;
    struct Pi3XImpl;
    struct MapAnythingImpl;
    struct Dust3rImpl;
    struct Pi4Impl;
    struct MoGe2Impl;

   private:
    std::unique_ptr<Impl> impl_;
    int s_ = 0, h_ = 0, w_ = 0;
};

}  // namespace mapggml
