// VGGT-Omega compute graph for ggml (mapggml). See vggt_graph.hpp for the
// layout contract. Mirrors facebookresearch/vggt-omega (see
// third_party/vggt-omega-src): patch 16, DINOv3-style backbone with axial
// RoPE and 4 storage tokens, frame + inter-frame (global|register) blocks
// with QK-norm and LinearKMaskedBias (masks folded into the biases by the
// converter), single-pass camera head, and a pixel-shuffle dense head.
//
// Dimension conventions:
//   - GGUF tensors store ggml ne[] = reverse(torch shape) (done by gguf-py).
//   - Conv2d kernels ne {KW, KH, IC, OC}; ConvTranspose2d {KW, KH, OC, IC}.
//   - Conv2d output {OW, OH, OC, N}.
//   - Tokens {C, T, B}; attention {dh, nh, T, B} -> FA {dh, T, nh, B}.
//   - Rope rows: per-token cos/sin vectors of length dh (axial layout
//     [Ah|Aw|Ah|Aw], rotate pairs (i, i+dh/2)), identity rows for the
//     camera/register/cls/storage prefix, fed as {dh, 1, T, 1} inputs.

#include "vggt_graph.hpp"
#include "graph_builder.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef MAP_USE_CUDA
#  include "ggml-cuda.h"   // ggml_cuda_submconv_fun (fused submconv tag)
#  include "ggml-cuda-refiner.h"  // lev6: device-side refiner index build
#endif
#ifdef MAP_USE_VULKAN
#  include "ggml-vk-refiner.h"  // lev13 vk-4: device-side refiner conv0 indices
#  include "ggml-vulkan.h"  // ggml_vk_submconv_tc_fun (fused submconv tag)
#endif
#ifdef MAP_CUDA_HOSTPIN
#  include <cuda_runtime.h>  // cudaHostRegister: pinned staging for big uploads
#endif

#include <chrono>
#include <climits>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <limits>
#include <cstring>
#include <string.h>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <vector>

namespace mapggml {

// Parity stage-dump hooks are compiled only when requested at configure
// time (cmake -DMAPGGML_ENABLE_DUMP=ON); production builds drop them to
// save binary size and compile time. At runtime they are driven by
// RuntimeOptions::dump_dir (explicitly passed through the VGGTRuntime
// constructor — no environment variables).
#ifdef MAPGGML_ENABLE_DUMP
#define MAP_DUMP_ACTIVE() (!opts.dump_dir.empty())
#define MAP_DUMP_DIR() (opts.dump_dir.c_str())
#else
#define MAP_DUMP_ACTIVE() false
#define MAP_DUMP_DIR() ""
#endif

namespace {

constexpr float kEpsLN = 1e-5f;     // torch nn.LayerNorm default (all LNs here)
constexpr float kFovMin = 0.01f;    // camera activation fov = relu(x) + 0.01

// Exact (non-flash) attention over contiguous {dh, T, nh, B} q/k/v: identical
// math to ggml_flash_attn_ext (scale -> softmax over keys -> weighted V sum)
// but F32 softmax/matmul throughout. The CUDA flash kernels convert F32 K/V
// to F16 (~5e-4 relative per call), which deep stacks amplify;
// RuntimeOptions::f32_accuracy routes here instead (CUDA parity mode).
// Returns head-major {dim, T, B} — a drop-in replacement for
// flash_attn_ext + reshape_3d(dim, T, B).
ggml_tensor* exact_attention_core(ggml_context* ctx, ggml_tensor* q,
                                  ggml_tensor* k, ggml_tensor* v,
                                  float scale) {
    const int64_t dh = q->ne[0], T = q->ne[1], nh = q->ne[2], B = q->ne[3];
    ggml_tensor* qf = ggml_reshape_3d(ctx, q, dh, T, nh * B);
    // k/v may carry a different token count (cross-attention): their own ne
    ggml_tensor* kf = ggml_reshape_3d(ctx, k, k->ne[0], k->ne[1],
                                      k->ne[2] * k->ne[3]);
    ggml_tensor* vf = ggml_reshape_3d(ctx, v, v->ne[0], v->ne[1],
                                      v->ne[2] * v->ne[3]);
    ggml_tensor* scores = ggml_mul_mat(ctx, kf, qf);  // {Tq, Tk, nh*B}
    scores = ggml_scale(ctx, scores, scale);
    scores = ggml_soft_max(ctx, scores);              // normalize along keys
    ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vf));  // {Tk, dh, m}
    ggml_tensor* o = ggml_mul_mat(ctx, vt, scores);   // {dh, Tq, nh*B}
    o = ggml_reshape_4d(ctx, o, dh, T, nh, B);
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // {dh, nh, T, B}
    return ggml_reshape_3d(ctx, o, dh * nh, T, B);
}

// Dispatch: flash by default (exact on CPU/Vulkan already); exact F32
// attention under RuntimeOptions::f32_accuracy (CUDA parity mode).
ggml_tensor* attention_out(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k,
                           ggml_tensor* v, float scale, bool f32_accuracy) {
    if (f32_accuracy)
        return exact_attention_core(ctx, q, k, v, scale);
    return ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
}

// RopePositionEmbedding (base=100): periods_j = base^(2j/(D/2)), j < D/4.
// Row layout for one head: angles = [Ah(D/4) | Aw(D/4)] tiled twice, so the
// rotate pairs (i, i+D/2) reuse the same angle entries.
void build_rope_rows(int Hp, int Wp, int D_head, int prefix_rows,
                     bool sin_table, const float* periods_ckpt,
                     std::vector<float>& out) {  // out: (T, dh) rows
    // periods come from the checkpoint buffer (f16-rounded values!) —
    // recomputing from the formula shifts every angle and breaks parity
    const int grid = Hp * Wp;
    const int n_tok = prefix_rows + grid;
    const int D4 = D_head / 4;
    std::vector<double> periods(D4);
    for (int j = 0; j < D4; j++) periods[j] = periods_ckpt[j];
    const double max_hw = std::max(Hp, Wp);
    out.assign((size_t)n_tok * D_head, sin_table ? 0.0f : 1.0f);
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            const double ch = 2.0 * ((h + 0.5) / max_hw) - 1.0;
            const double cw = 2.0 * ((w + 0.5) / max_hw) - 1.0;
            float* row = &out[(size_t)(prefix_rows + h * Wp + w) * D_head];
            for (int j = 0; j < D4; j++) {
                const double ah = 2.0 * M_PI * ch / periods[j];
                const double aw = 2.0 * M_PI * cw / periods[j];
                // axial layout [Ah | Aw | Ah | Aw]
                const double vals[4] = {ah, aw, ah, aw};
                for (int k = 0; k < 4; k++) {
                    row[j + k * D4] = sin_table ? (float)std::sin(vals[k])
                                                : (float)std::cos(vals[k]);
                }
            }
        }
    }
}

// make_sincos_pos_embed (omega_0=100, torch computes omega in float64):
// row = [sin(pos*omega)_0..D/2-1 | cos(pos*omega)_0..D/2-1].
void make_sincos(int D, const std::vector<double>& pos, std::vector<float>& out) {
    const int half = D / 2;
    out.assign(pos.size() * (size_t)D, 0.0f);
    for (size_t m = 0; m < pos.size(); m++) {
        for (int j = 0; j < half; j++) {
            const double omega = 1.0 / std::pow(100.0, (double)j / (double)half);
            const double ang = pos[m] * omega;
            out[m * (size_t)D + (size_t)j] = (float)std::sin(ang);
            out[m * (size_t)D + (size_t)half + (size_t)j] = (float)std::cos(ang);
        }
    }
}

// DenseHead _apply_pos_embed source values (pre ratio=0.1) on an (Hp, Wp)
// grid with oc channels: per pixel [sincos_x(oc) | sincos_y(oc)].
// create_uv_grid spans [-span*(N-1)/N, +span*(N-1)/N] (torch utils.py), NOT
// the full [-span, +span]; with omega_0=100 even a 3% span error shifts the
// j=0 phase by ~2.6 rad and corrupts the whole depth field.
void build_dpt_uv_embed(int Hp, int Wp, int oc, std::vector<float>& out) {
    const double ar = (double)Wp / (double)Hp;
    const double diag = std::sqrt(ar * ar + 1.0);
    const double span_x = ar / diag, span_y = 1.0 / diag;
    const double ex_x = span_x * (double)(Wp - 1) / (double)Wp;
    const double ey_y = span_y * (double)(Hp - 1) / (double)Hp;
    std::vector<double> xs(Wp), ys(Hp);
    for (int i = 0; i < Wp; i++) {
        xs[i] = -ex_x + 2.0 * ex_x * ((double)i / (double)(Wp - 1));
    }
    for (int i = 0; i < Hp; i++) {
        ys[i] = -ey_y + 2.0 * ey_y * ((double)i / (double)(Hp - 1));
    }
    std::vector<double> px((size_t)Hp * Wp), py((size_t)Hp * Wp);
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            px[(size_t)h * Wp + w] = xs[w];
            py[(size_t)h * Wp + w] = ys[h];
        }
    }
    std::vector<float> ex, ey;
    // torch position_grid_to_embed: each axis gets embed_dim/2 channels from
    // its own make_sincos (=[sin(oc/4) | cos(oc/4)]), then concat ->
    // [sin_x | cos_x | sin_y | cos_y]. Passing the full oc here drops all
    // cos channels and doubles the per-axis frequency span.
    make_sincos(oc / 2, px, ex);
    make_sincos(oc / 2, py, ey);
    out.resize((size_t)Hp * Wp * oc);
    // torch concatenates [sincos_x | sincos_y] on the channel dim
    // (position_grid_to_embed), it does NOT add them; adding sin_x+sin_y
    // keeps the magnitude but biases every pixel systematically.
    // ggml tensor ne = {Wp, Hp, oc, 1}: linear idx = c*Wp*Hp + h*Wp + w.
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            const size_t m = (size_t)h * Wp + w;
            const int half = oc / 2;
            for (int c = 0; c < oc; c++) {
                const float v = (c < half) ? ex[m * half + c]
                                           : ey[m * half + (c - half)];
                out[(size_t)c * Wp * Hp + (size_t)h * Wp + w] = 0.1f * v;
            }
        }
    }
}

}  // namespace

// The vggt-omega builder: one implementation of the IGraphBuilder registry
// interface (see src/graph_builder.hpp). New architectures (vggt original,
// pi3, ...) add their own Impl + RegisterBuilder in a sibling file.
struct VGGTRuntime::Impl : IGraphBuilder {
    static constexpr int kPrefixBB = 5;  // 1 cls + 4 storage tokens

    const GGUFModel* m = nullptr;
    Backend be;
    int S = 0, H = 0, W = 0;
    int Hp = 0, Wp = 0;
    int C = 0, nh = 0, dh = 0;
    int P = 0;        // patch tokens per view
    int Nbb = 0;      // backbone tokens per view (5 + P)
    int Nagg = 0;     // aggregator tokens per view (1 + nreg + P)
    int Ncr = 0;      // camera+register tokens per view (1 + nreg)

    // staged weights (single backend buffer)
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, ggml_tensor*> wt;
    // non-null: wt points into this runtime's buffer (shared-weights
    // constructor); wctx/wbuf stay null so only the owner frees them
    const Impl* weights_from = nullptr;

    // single inference graph: backbone -> aggregator -> heads, so the
    // backbone output feeds the aggregator in-graph (no host bridge) and one
    // backend synchronization covers the whole model; dump hooks collect
    // intermediate tensors only in MAPGGML_ENABLE_DUMP builds
    ggml_context* gctx = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph* graph = nullptr;          // backbone + aggregator + heads
    ggml_tensor* out_patches = nullptr;    // backbone output (dump point)
    ggml_tensor* out_last = nullptr;       // cached layer 23 output
    std::vector<ggml_tensor*> inter_nodes; // aggregator cached outputs
    ggml_tensor* in_images = nullptr;  // {W, H, 3, S}
    ggml_tensor* in_mean = nullptr;    // {1,1,3,1}
    ggml_tensor* in_std = nullptr;     // {1,1,3,1}
    ggml_tensor* in_one = nullptr;     // {1,1,1,1}
    ggml_tensor* in_fov_min = nullptr; // {1,1,1,1}
    ggml_tensor* in_cos_bb = nullptr;  // {dh, 1, Nbb, 1}
    ggml_tensor* in_sin_bb = nullptr;
    ggml_tensor* in_cos_agg = nullptr; // {dh, 1, Nagg, 1}
    ggml_tensor* in_sin_agg = nullptr;
    ggml_tensor* uv_dp[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    ggml_tensor* out_pose = nullptr;   // {9, S}
    ggml_tensor* out_depth = nullptr;  // {W, H, 1, S}
    ggml_tensor* out_depthc = nullptr; // {W, H, 1, S}
    // original-VGGT point head outputs (VGGTImpl only)
    ggml_tensor* out_pts = nullptr;    // {W, H, 3, S}
    ggml_tensor* out_text = nullptr;   // {2048, 1, 1} text alignment (omega)
    ggml_tensor* dbg_all_tok = nullptr;  // dump-only copy of backbone tokens
    ggml_tensor* out_ptsc = nullptr;   // {W, H, 1, S}

    // host caches for the shape-derived graph inputs
    std::vector<float> host_cos_bb, host_sin_bb, host_cos_agg, host_sin_agg;
    std::vector<float> host_uv_dp[5];
    double build_ms = 0.0;  // weights staging + graph build (set by ctor)
    // explicit runtime switches (dump_dir / dot_path — see RuntimeOptions);
    // read by the MAP_DUMP_ACTIVE/MAP_DUMP_DIR macros below, so every dump
    // site must stay inside an Impl member function
    RuntimeOptions opts;

    // Exact-F32 attention is only needed where the flash kernels are not
    // F32-exact: CUDA converts F32 K/V to F16 inside the flash kernels.
    // CPU flash is F32 math; Vulkan flash under the f32-accuracy env knobs
    // is F32-exact too.
    bool f32_attn() const {
        return opts.f32_accuracy && be.name.rfind("CUDA", 0) == 0;
    }
#ifdef MAPGGML_ENABLE_DUMP
    mutable std::vector<ggml_tensor*> dbg_nodes;      // dumped after stage 1
    mutable std::vector<std::string> dbg_names;
    mutable std::vector<ggml_tensor*> dbg_nodes_late; // dumped after stage 3
    mutable std::vector<std::string> dbg_names_late;
#endif

    ggml_tensor* w(const char* name) const {
        auto it = wt.find(name);
        if (it == wt.end()) {
            log_error("missing weight tensor: %s", name);
            return nullptr;
        }
        return it->second;
    }

    ggml_tensor* ln(ggml_context* ctx, ggml_tensor* x, ggml_tensor* nw,
                    ggml_tensor* nb, float eps = kEpsLN) const {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), nw), nb);
    }

    // block quants every backend's cpy kernel can dequantize (not K-quants)
    static bool legacy_quant(ggml_type t) {
        return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 ||
               t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 ||
               t == GGML_TYPE_Q5_1;
    }

    ggml_tensor* lin(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w_,
                     ggml_tensor* b) const {
        // CPU mul_mat with an F16 weight against an F32 activation produced
        // wrong values in this shape family, so F16 weights are cast to F32
        // there — ONCE PER CALL, which on GPUs would re-copy the whole
        // weight matrix for every lin() (~350 casts per inference). GPU
        // backends handle F16-weight x F32-activation mul_mat natively
        // (verified vs f32 reference below 0.02 rel), so no cast there.
        // K-quant weights keep their native type everywhere (CUDA's cpy
        // kernel cannot cast K-quants; mul_mat dispatches to the quantized
        // vec_dot kernels). Exception: under f32_accuracy a Q8_0/Q4_0-family
        // weight on CPU/CUDA is dequantized to F32 per call, because those
        // backends' quantized GEMMs also quantize the ACTIVATION (CPU vec_dot
        // -> q8_0, CUDA MMQ -> q8_1); measured ~1 dB render loss vs GT on the
        // querysplat q8_0 tier, vs none on Vulkan (integer-dot off) where only
        // the weight is rounded. The cast is a gallocr-reused graph temp.
        ggml_tensor* w32 = w_;
        if (w_->type == GGML_TYPE_F16 && be.name == "CPU") {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        } else if (opts.f32_accuracy && legacy_quant(w_->type) &&
                   (be.name == "CPU" || be.name.rfind("CUDA", 0) == 0)) {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        }
        // flatten B to 2D before mul_mat (the f16-weight x 3D-f32 path
        // computes wrong values on the CPU backend)
        const int64_t kn = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2 = ggml_reshape_2d(ctx, x, x->ne[0], kn);
        // NOTE: an F16-activation variant (cast x2 to F16 for f16xf16 tensor
        // cores) measured SLOWER on RTX 4090 (176 -> 189 ms): the per-call
        // activation casts outweigh the matmul gain at these shapes. Kept
        // F32 activations; only the weights stay F16 on GPU backends.
        ggml_tensor* r = ggml_mul_mat(ctx, w32, x2);  // {Cout, kn}
        ggml_tensor* out = ggml_reshape_4d(ctx, r, w32->ne[1], x->ne[1],
                                           x->ne[2], x->ne[3]);
        if (b) {
            // bias {Cout} broadcasts over token/batch axes via {Cout,1,1,1}
            out = ggml_add(ctx, out,
                           ggml_reshape_4d(ctx, b, w32->ne[1], 1, 1, 1));
        }
        return out;
    }

    // conv outputs keep channels in ne2, so 1-D biases must become
    // {1, 1, oc, 1} for ggml's broadcast rule
    ggml_tensor* bias4(ggml_context* ctx, ggml_tensor* b, int64_t oc) const {
        return ggml_reshape_4d(ctx, b, 1, 1, oc, 1);
    }

    // 2D rope on {dh, nh, T, B} with per-token rows {dh, 1, T, 1}:
    // out = x*cos + rotate_half(x)*sin, pairs (i, i+dh/2), rows already
    // carry the axial [Ah|Aw|Ah|Aw] layout (identity rows for special tokens).
            ggml_tensor* rope_apply(ggml_context* ctx, ggml_tensor* x, int dh_l,
                            ggml_tensor* cos_rows, ggml_tensor* sin_rows) const {
        // 2D rope, fully flattened to 2D: ggml {dh, nh*T*S} rows.
        // cos_rows/sin_rows inputs are {dh, nh, T, S} (same trailing dims).
        // per-row layout in the flattened tail: row = (s*nh + t)*nh + h,
        // row content = [Ah(half/2)|Aw(half/2)] x2  (identity for specials).
        const int64_t half = dh_l / 2;
        // flatten x to {dh, R} where R = nh*T*S (same memory order)
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, dh_l, x->ne[1] * x->ne[2] * x->ne[3]);
        ggml_tensor* c2d = ggml_reshape_2d(ctx, cos_rows, dh_l,
                                           cos_rows->ne[1] * cos_rows->ne[2] * cos_rows->ne[3]);
        ggml_tensor* s2d = ggml_reshape_2d(ctx, sin_rows, dh_l,
                                           sin_rows->ne[1] * sin_rows->ne[2] * sin_rows->ne[3]);
        // per-row halves (contiguous views over ne0)
        ggml_tensor* x1 = ggml_cont(ctx, ggml_view_2d(ctx, x2d, half, x2d->ne[1],
                                                      x2d->nb[1], 0));
        ggml_tensor* x2 = ggml_cont(ctx, ggml_view_2d(ctx, x2d, half, x2d->ne[1],
                                                      x2d->nb[1], half * ggml_type_size(x->type)));
        ggml_tensor* c1 = ggml_cont(ctx, ggml_view_2d(ctx, c2d, half, c2d->ne[1],
                                                      c2d->nb[1], 0));
        ggml_tensor* s1 = ggml_cont(ctx, ggml_view_2d(ctx, s2d, half, s2d->ne[1],
                                                      s2d->nb[1], 0));
        // out rows: [x1*c1 - x2*s1 | x2*c1 + x1*s1]
        ggml_tensor* a = ggml_sub(ctx, ggml_mul(ctx, x1, c1),
                                  ggml_mul(ctx, x2, s1));
        ggml_tensor* b = ggml_add(ctx, ggml_mul(ctx, x2, c1),
                                  ggml_mul(ctx, x1, s1));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            const char* st = MAP_DUMP_DIR();
            auto dumpn = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + nm + ".bin");
            };
            dumpn(x, "cpp_rope_x");
            dumpn(x1, "cpp_x1c");
            dumpn(x2, "cpp_x2c");
            dumpn(c1, "cpp_c1c");
            dumpn(s1, "cpp_s1c");
            dumpn(a, "cpp_a2d");
            dumpn(b, "cpp_b2d");
        }
#endif
        ggml_tensor* o = ggml_concat(ctx, a, b, 0);           // {dh, R}
        return ggml_cont(ctx, ggml_reshape_4d(ctx, o, dh_l, x->ne[1],
                                              x->ne[2], x->ne[3]));
    }

    // Attention core: x {C, T, B} -> proj out {C, T, B}.
    ggml_tensor* attention(ggml_context* ctx, ggml_tensor* x, int dim,
                           ggml_tensor* wq, ggml_tensor* bq,
                           ggml_tensor* wk, ggml_tensor* bk,
                           ggml_tensor* wv, ggml_tensor* bv,
                           ggml_tensor* wq_n, ggml_tensor* bq_n,
                           ggml_tensor* wk_n, ggml_tensor* bk_n,
                           ggml_tensor* wproj, ggml_tensor* bproj,
                           ggml_tensor* cos_rows, ggml_tensor* sin_rows,
                           int T, int B) const {
        const int dh_l = dim / nh;  // per-block head dim (64 backbone/agg, 128 cam trunk)
        ggml_tensor* q_raw = lin(ctx, x, wq, bq);
        ggml_tensor* v_raw = lin(ctx, x, wv, bv);
        ggml_tensor* q = ggml_reshape_4d(ctx, q_raw, dh_l, nh, T, B);
        ggml_tensor* k = ggml_reshape_4d(ctx, lin(ctx, x, wk, bk), dh_l, nh, T, B);
        ggml_tensor* v = ggml_reshape_4d(ctx, v_raw, dh_l, nh, T, B);
        if (wq_n) {  // per-head LayerNorm(dh), eps 1e-5, before rope
            q = ln(ctx, q, wq_n, bq_n);
            k = ln(ctx, k, wk_n, bk_n);
        }
        if (cos_rows) {  // rope rows match this block's head dim
            q = rope_apply(ctx, q, dh_l, cos_rows, sin_rows);
            k = rope_apply(ctx, k, dh_l, cos_rows, sin_rows);
        }
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // {dh, T, nh, B}
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
#ifdef MAPGGML_ENABLE_DUMP
        static bool dbg_attn = !MAP_DUMP_ACTIVE();
        ggml_tensor* v_p = v;
        ggml_tensor* q_p = q;
        ggml_tensor* k_p = k;
#endif
        ggml_tensor* o = attention_out(ctx, q, k, v,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        // FA result ne is {dh, nh, T, B} (ggml returns it "permuted": ne1=n_head,
        // ne2=n_tokens, see ggml.c). Reshaping straight to {dim, T, B} yields the
        // head-major token vector (c = h*dh + d) — no extra permute needed.
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        ggml_tensor* attn_core [[maybe_unused]] = o;
        o = lin(ctx, o, wproj, bproj);
#ifdef MAPGGML_ENABLE_DUMP
        if (!dbg_attn) {
            dbg_attn = true;
            const char* st = MAP_DUMP_DIR();
            auto dumpa = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + nm + ".bin");
            };
            dumpa(v_p, "cpp_b0_vperm");
            dumpa(v_raw, "cpp_b0_vraw");
            dumpa(q_raw, "cpp_b0_qraw");
            dumpa(q_p, "cpp_b0_qperm");
            dumpa(k_p, "cpp_b0_kperm");
            dumpa(attn_core, "cpp_b0_fattn");
            dumpa(o, "cpp_b0_proj");
        }
#endif
        return o;
    }

    // Pre-norm residual block (SelfAttentionBlock). x {C, T, B}.
    ggml_tensor* block(ggml_context* ctx, ggml_tensor* x, const std::string& p,
                       int dim, bool with_qk, ggml_tensor* cos_rows,
                       ggml_tensor* sin_rows, int T, int B,
                       const char* dbg_prefix = nullptr) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()));
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_norm1.bin");
        }
#endif
        h = attention(ctx, h, dim,
                      w((p + ".attn.q.weight").c_str()),
                      w((p + ".attn.q.bias").c_str()),
                      w((p + ".attn.k.weight").c_str()),
                      w((p + ".attn.k.bias").c_str()),
                      w((p + ".attn.v.weight").c_str()),
                      w((p + ".attn.v.bias").c_str()),
                      with_qk ? w((p + ".attn.q_norm.weight").c_str()) : nullptr,
                      with_qk ? w((p + ".attn.q_norm.bias").c_str()) : nullptr,
                      with_qk ? w((p + ".attn.k_norm.weight").c_str()) : nullptr,
                      with_qk ? w((p + ".attn.k_norm.bias").c_str()) : nullptr,
                      w((p + ".attn.proj.weight").c_str()),
                      w((p + ".attn.proj.bias").c_str()),
                      cos_rows, sin_rows, T, B);
        h = ggml_mul(ctx, h, w((p + ".ls1.gamma").c_str()));
        h = ggml_add(ctx, x, h);
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_mid.bin");
        }
#endif

        ggml_tensor* f = ln(ctx, h, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()));
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_n2.bin");
        }
#endif
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_f1.bin");
        }
#endif
        f = ggml_gelu_erf(ctx, f);
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_ge.bin");
        }
#endif
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        f = ggml_mul(ctx, f, w((p + ".ls2.gamma").c_str()));
        return ggml_add(ctx, h, f);
    }

    // ggml_conv_2d hardwires its im2col activations to F16, which injects
    // f16-quantization noise into every conv output (the patch_embed input
    // IS the image). This variant keeps im2col in F32 — identical math,
    // identical output layout, no f16 rounding. Same rationale as the
    // querysplat decoder's conv_2d_f32: the cached-layer token noise is
    // amplified ~200x by near-cancellations in the downstream layer fusion
    // (measured 2026-10-17: tokens median|d| 4.7e-3 -> 1e-5 vs torch).
    ggml_tensor* conv_2d_f32(ggml_context* ctx, ggml_tensor* w_,
                             ggml_tensor* in, int s0, int s1, int p0,
                             int p1, int d0 = 1, int d1 = 1) const {
        ggml_tensor* w32 = w_;
        if (w_->type == GGML_TYPE_F16 && be.name == "CPU") {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        }
        ggml_tensor* im2col = ggml_im2col(ctx, w32, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F32);
        ggml_tensor* r = ggml_mul_mat(
            ctx,
            ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                            im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, w32,
                            w32->ne[0] * w32->ne[1] * w32->ne[2], w32->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                            im2col->ne[3], w32->ne[3]);
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    // ---------- backbone (DinoVisionTransformer) ----------
    // Returns patch tokens {C, P, S} (x_norm_patchtokens).
    ggml_tensor* backbone(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = conv_2d_f32(ctx, w("bb.patch_embed.proj.weight"), img,
                                     ps, ps, 0, 0);  // {Wp, Hp, C, S}
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // {C, Wp, Hp, S}
        x = ggml_reshape_3d(ctx, x, C, P, S);

        ggml_tensor* cls = ggml_repeat(ctx, w("bb.cls_token"),
                                       ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                                                          C, 1, S));
        ggml_tensor* stor = ggml_repeat(ctx, w("bb.storage_tokens"),
                                        ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                                                           C, 4, S));
        ggml_tensor* tokens =
            ggml_concat(ctx, ggml_concat(ctx, cls, stor, 1), x, 1);  // {C,Nbb,S}
#ifdef MAPGGML_ENABLE_DUMP
        const bool dbg = MAP_DUMP_ACTIVE();
        if (dbg) {
            ggml_set_output(x);
            dbg_nodes.push_back(x);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) +
                                "/cpp_conv4.bin");
            ggml_set_output(tokens);
            dbg_nodes.push_back(tokens);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) +
                                "/cpp_tokens0.bin");
        }
#else
        [[maybe_unused]] const bool dbg = false;
#endif
        for (int i = 0; i < m->meta.depth; i++) {
            tokens = block(ctx, tokens, "bb.blocks." + std::to_string(i), C,
                           false, in_cos_bb, in_sin_bb, Nbb, S,
#ifdef MAPGGML_ENABLE_DUMP
                           (dbg && i == 0)
                               ? (std::string(MAP_DUMP_DIR()) +
                                  "/cpp_b0")
                                     .c_str()
                               : nullptr
#else
                           nullptr
#endif
            );
#ifdef MAPGGML_ENABLE_DUMP
            if (dbg && (i == 0 || i == 1 || i == 3 || i == 7 || i == 11 || i == 15 || i == 19 || i == 23)) {
                char f[256];
                snprintf(f, sizeof(f), "%s/cpp_blk%d.bin",
                         MAP_DUMP_DIR(), i);
                ggml_set_output(tokens);  // gallocr never reuses outputs
                dbg_nodes.push_back(tokens);
                dbg_names.push_back(f);
            }
#endif
        }
        tokens = ln(ctx, tokens, w("bb.norm.weight"), w("bb.norm.bias"));
        // slice patch rows [5, Nbb). ggml_cont materializes the slice as a
        // dense {C, P, S} tensor: run() reads it with
        // ggml_backend_tensor_get, which memcpy's linearly and would
        // mis-align frames >= 1 on the raw strided view (frame s starts at
        // s * Nbb * C, not s * P * C).
        return ggml_cont(ctx, ggml_view_3d(ctx, tokens, C, P, S, tokens->nb[1],
                                           tokens->nb[2],
                                           (size_t)kPrefixBB * C * sizeof(float)));
    }

    // ---------- aggregator (frame + inter-frame[global|register]) ----------
    // Fills `inter` with the cached-layer outputs {2C, Nagg, S} (4 items).
    void aggregator(ggml_context* ctx, ggml_tensor* patches,
                    std::vector<ggml_tensor*>& inter) {
        ggml_tensor* cam = w("agg.cam_token");  // {C, 1, 2, 1}
        ggml_tensor* reg = w("agg.reg_token");  // {C, nreg, 2, 1}
        const int nreg = m->meta.num_register_tokens;
        auto pick = [&](ggml_tensor* t, int idx) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1],
                                t->nb[2], idx * t->nb[2]);
        };
        ggml_tensor* cam_all;
        ggml_tensor* reg_all;
        if (S > 1) {
            // frame 0 uses token slice 0, frames 1..S-1 use slice 1
            // (official slice_expand_and_flatten). Build both parts with
            // matching ne3 (=1) and concat along the FRAME axis (dim 2):
            // concat on dim 1 would require equal ne3, which only holds for
            // S=2 (S-1 == 1) and crashes for S>=3.
            cam_all = ggml_concat(
                ctx, pick(cam, 0),
                ggml_repeat(ctx, pick(cam, 1),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S - 1)),
                2);
            reg_all = ggml_concat(
                ctx, pick(reg, 0),
                ggml_repeat(ctx, pick(reg, 1),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, nreg,
                                               S - 1)),
                2);
        } else {
            cam_all = pick(cam, 0);
            reg_all = pick(reg, 0);
        }
        cam_all = ggml_reshape_3d(ctx, cam_all, C, 1, S);
        reg_all = ggml_reshape_3d(ctx, reg_all, C, nreg, S);
        ggml_tensor* tokens =
            ggml_concat(ctx, ggml_concat(ctx, cam_all, reg_all, 1), patches, 1);

        auto is_register_block = [&](int i) {
            for (int r : m->meta.register_attn_block_idx)
                if (r == i) return true;
            return false;
        };
        auto is_cached = [&](int i) {
            for (int r : m->meta.cached_layer_idx)
                if (r == i) return true;
            return false;
        };

        for (int i = 0; i < m->meta.aa_depth; i++) {
            // frame-level attention within each view (with rope)
            ggml_tensor* f = block(ctx, tokens, "agg.frame." + std::to_string(i),
                                   C, true, in_cos_agg, in_sin_agg, Nagg, S);
            // inter-frame attention across views (no rope)
            if (is_register_block(i)) {
                // only camera+register tokens attend across frames
                ggml_tensor* camreg = ggml_cont(ctx, ggml_view_3d(
                    ctx, f, C, Ncr, S, f->nb[1], f->nb[2], 0));
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr * S, 1);
                camreg = block(ctx, camreg, "agg.inter." + std::to_string(i),
                               C, true, nullptr, nullptr, Ncr * S, 1);
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr, S);
                ggml_tensor* pat = ggml_cont(ctx, ggml_view_3d(
                    ctx, f, C, P, S, f->nb[1], f->nb[2],
                    (size_t)Ncr * C * sizeof(float)));
                tokens = ggml_concat(ctx, camreg, pat, 1);
            } else {
                ggml_tensor* g_in = ggml_reshape_3d(ctx, f, C, Nagg * S, 1);
                tokens = block(ctx, g_in, "agg.inter." + std::to_string(i), C,
                               true, nullptr, nullptr, Nagg * S, 1);
                tokens = ggml_reshape_3d(ctx, tokens, C, Nagg, S);
            }
            if (is_cached(i)) {
                inter.push_back(ggml_concat(ctx, f, tokens, 0));  // {2C,Nagg,S}
            }
        }
    }

    // ---------- text alignment head (vggt-omega enable_alignment) ----------
    // Reads the language-aligned embedding out of the FINAL cached
    // aggregator layer: camera+register tokens (Ncr per view) get LayerNorm'd,
    // flattened frame-major (B, S*Ncr, 2C), joined by one learnable language
    // token, run through 4 rope-free SelfAttentionBlocks (same weight layout
    // as the aggregator blocks, so block() is reused with with_qk=false),
    // and the language slot goes through the projector (Linear-GELU-LN-Linear).
    // The trailing L2 normalize happens on the host in run().
    ggml_tensor* text_head(ggml_context* ctx, ggml_tensor* last) {
        const int C2 = (int)last->ne[0];               // 2 * embed_dim
        ggml_tensor* x = ggml_view_3d(ctx, last, C2, Ncr, S,
                                      last->nb[1], last->nb[2], 0);
        x = ln(ctx, x, w("text_alignment_head.token_norm.weight"),
               w("text_alignment_head.token_norm.bias"));
        // torch (B, S*Ncr, C) is frame-major: {C,Ncr,S} -> permute -> {C,S,Ncr}
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_3d(ctx, x, C2, S * Ncr, 1);
        x = ggml_concat(ctx, w("text_alignment_head.language_token"), x, 1);
        const int T = S * Ncr + 1;
        for (int i = 0; i < 4; i++)
            x = block(ctx, x,
                      "text_alignment_head.readout_blocks." +
                          std::to_string(i),
                      C2, false, nullptr, nullptr, T, 1);
        x = ggml_view_3d(ctx, x, C2, 1, 1, x->nb[1], x->nb[2], 0);
        x = ln(ctx, x, w("text_alignment_head.language_token_norm.weight"),
               w("text_alignment_head.language_token_norm.bias"));
        x = lin(ctx, x,
                w("text_alignment_head.embedding_projector.0.weight"),
                w("text_alignment_head.embedding_projector.0.bias"));
        x = ggml_gelu_erf(ctx, x);
        x = ln(ctx, x,
               w("text_alignment_head.embedding_projector.2.weight"),
               w("text_alignment_head.embedding_projector.2.bias"));
        x = lin(ctx, x,
                w("text_alignment_head.embedding_projector.3.weight"),
                w("text_alignment_head.embedding_projector.3.bias"));
        return x;                                      // {2048, 1, 1}
    }

    // ---------- camera head (single pass) ----------
    ggml_tensor* camera_head(ggml_context* ctx, ggml_tensor* last) {
        const int D2 = 2 * C;  // 2048
#ifdef MAPGGML_ENABLE_DUMP
        auto dump_cam = [&](ggml_tensor* t, const char* nm) {
            if (!MAP_DUMP_ACTIVE()) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(MAP_DUMP_DIR()) + "/" + nm + ".bin");
        };
#endif
        ggml_tensor* camreg = ggml_cont(ctx, ggml_view_3d(
            ctx, last, D2, Ncr, S, last->nb[1], last->nb[2], 0));
        camreg = ggml_reshape_3d(ctx, camreg, D2, Ncr * S, 1);
        camreg = ln(ctx, camreg, w("cam.token_norm.weight"),
                    w("cam.token_norm.bias"));
#ifdef MAPGGML_ENABLE_DUMP
        dump_cam(camreg, "cpp_cam_norm");
#endif
        for (int k = 0; k < m->meta.trunk_depth; k++) {
            camreg = block(ctx, camreg, "cam.trunk." + std::to_string(k), D2,
                           false, nullptr, nullptr, Ncr * S, 1);
#ifdef MAPGGML_ENABLE_DUMP
            dump_cam(camreg, ("cpp_cam_trunk" + std::to_string(k)).c_str());
#endif
        }
        camreg = ln(ctx, camreg, w("cam.trunk_norm.weight"),
                    w("cam.trunk_norm.bias"));
#ifdef MAPGGML_ENABLE_DUMP
        dump_cam(camreg, "cpp_cam_trunknorm");
#endif
        camreg = ggml_reshape_3d(ctx, camreg, D2, Ncr, S);
        // camera token is row 0 of each frame
        ggml_tensor* cam_tok = ggml_view_3d(ctx, camreg, D2, 1, S, camreg->nb[1],
                                            camreg->nb[2], 0);
        cam_tok = ggml_cont(ctx, cam_tok);
        cam_tok = ggml_reshape_3d(ctx, cam_tok, D2, S, 1);
        ggml_tensor* raw = lin(ctx, cam_tok, w("cam.camera_branch.0.weight"),
                               w("cam.camera_branch.0.bias"));
        raw = ggml_gelu_erf(ctx, raw);
        raw = lin(ctx, raw, w("cam.camera_branch.2.weight"),
                  w("cam.camera_branch.2.bias"));
#ifdef MAPGGML_ENABLE_DUMP
        dump_cam(cam_tok, "cpp_cam_tok");
        dump_cam(raw, "cpp_cam_raw");
#endif
        // activate: T linear (rows 0-2), quat linear (3-6), fov relu+0.01 (7-8)
        // ggml_cont: CUDA unary/concat kernels require contiguous inputs
        // (CPU handles strided views; the values are identical either way)
        ggml_tensor* tq = ggml_cont(
            ctx, ggml_view_2d(ctx, raw, 7, S, raw->nb[1], 0));
        ggml_tensor* fov = ggml_cont(
            ctx, ggml_view_2d(ctx, raw, 2, S, raw->nb[1], 7 * sizeof(float)));
        return ggml_concat(ctx, tq, ggml_add(ctx, ggml_relu(ctx, fov), in_fov_min), 0);
    }

    // ---------- dense head (DPT + pixel shuffle) ----------
    // ResidualConvUnit. The original VGGT constructs these with
    // nn.ReLU(inplace=True): the first activation(x) overwrites the module
    // input tensor, so the residual add sees relu(x), not x. vggt-omega
    // uses inplace=False and keeps x as the residual base (relu_residual
    // = false, the regression-locked default).
    ggml_tensor* rcu(ggml_context* ctx, const std::string& p, ggml_tensor* x,
                     const char* dump_tag = nullptr,
                     bool relu_residual = false) const {
        ggml_tensor* xr = ggml_relu(ctx, x);  // conv-path input AND residual base
        ggml_tensor* a = xr;
        a = ggml_add(ctx, conv_2d_f32(ctx, w((p + ".conv1.weight").c_str()), a,
                                       1, 1, 1, 1, 1, 1),
                     bias4(ctx, w((p + ".conv1.bias").c_str()), a->ne[2]));
#ifdef MAPGGML_ENABLE_DUMP
        if (dump_tag && MAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + dump_tag +
                                "_c1.bin");
        }
#endif
        a = ggml_relu(ctx, a);
        a = ggml_add(ctx, conv_2d_f32(ctx, w((p + ".conv2.weight").c_str()), a,
                                       1, 1, 1, 1, 1, 1),
                     bias4(ctx, w((p + ".conv2.bias").c_str()), a->ne[2]));
#ifdef MAPGGML_ENABLE_DUMP
        if (dump_tag && MAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + dump_tag +
                                "_c2.bin");
        }
#endif
        return ggml_add(ctx, a, relu_residual ? xr : x);
    }

    ggml_tensor* refinenet(ggml_context* ctx, const std::string& p,
                           ggml_tensor* x, ggml_tensor* skip, int64_t tw,
                           int64_t th, const char* dump_tag = nullptr,
                           bool relu_residual = false) const {
        if (skip)
            x = ggml_add(ctx, x, rcu(ctx, p + ".resConfUnit1", skip, nullptr,
                                     relu_residual));
        x = rcu(ctx, p + ".resConfUnit2", x,
                p == "dp.scratch.refinenet4" ? "vg_dp_ref4_rcu" : nullptr,
                relu_residual);
        if (tw > 0 && (tw != x->ne[0] || th != x->ne[1])) {
            x = ggml_interpolate(ctx, x, tw, th, x->ne[2], x->ne[3],
                                 GGML_SCALE_MODE_BILINEAR |
                                     GGML_SCALE_FLAG_ALIGN_CORNERS);
#ifdef MAPGGML_ENABLE_DUMP
            if (dump_tag && MAP_DUMP_ACTIVE()) {
                ggml_set_output(x);
                dbg_nodes.push_back(x);
                dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" +
                                    dump_tag + "_interp.bin");
            }
#endif
        }
        return ggml_add(ctx, conv_2d_f32(ctx, w((p + ".out_conv.weight").c_str()),
                                          x, 1, 1, 0, 0, 1, 1),
                        bias4(ctx, w((p + ".out_conv.bias").c_str()), x->ne[2]));
    }

    ggml_tensor* conv1x1(ggml_context* ctx, const std::string& p, ggml_tensor* x) const {
        ggml_tensor* kw = w((p + ".weight").c_str());
        ggml_tensor* r = conv_2d_f32(ctx, kw, x,
                                      1, 1, 0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    ggml_tensor* conv3x3(ggml_context* ctx, const std::string& p, ggml_tensor* x,
                         bool has_bias) const {
        ggml_tensor* r = conv_2d_f32(ctx, w((p + ".weight").c_str()), x, 1, 1,
                                      1, 1, 1, 1);
        return has_bias
                   ? ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]))
                   : r;
    }

    // torch pixel_shuffle(r): {C*r*r, H, W} -> {C, H*r, W*r}.
    // Input {W4, H4, C*r2, N} -> output {W, H, C, N}; r2 = r*r.
    // Channel c = i*r + j splits into output offsets (i on y, j on x).
    ggml_tensor* pixel_shuffle(ggml_context* ctx, ggml_tensor* x, int r) const {
        const int64_t W4 = x->ne[0], H4 = x->ne[1], N = x->ne[3];
        ggml_tensor* a = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // {c2, W4, H4, N}
        ggml_tensor* b = ggml_reshape_4d(ctx, a, r, r, W4, H4 * N);         // j, i, w4, (h4,s)
        ggml_tensor* c = ggml_cont(ctx, ggml_permute(ctx, b, 0, 2, 1, 3));  // j, w4, i, (h4,s)
        ggml_tensor* d = ggml_reshape_4d(ctx, c, W4 * r, r, H4, N);         // w, i, h4, s
        return ggml_reshape_4d(ctx, d, W4 * r, r * H4, 1, N);               // w, h, 1, s
    }

    void dense_head(ggml_context* ctx, const std::vector<ggml_tensor*>& inter,
                    ggml_tensor** out_depth, ggml_tensor** out_conf) {
        const int D2 = 2 * C;
        const std::string prefix = "dp";
        ggml_tensor* taps[4];
#ifdef MAPGGML_ENABLE_DUMP
        const char* dmp = MAP_DUMP_DIR();
        auto dmpn = [&](ggml_tensor* t, const char* nm) {
            if (!dmp) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(dmp) + "/" + nm + ".bin");
        };
#else
        auto dmpn = [](ggml_tensor*, const char*) {};
#endif
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x = ggml_cont(ctx, ggml_view_3d(
                ctx, inter[i], D2, P, S, inter[i]->nb[1], inter[i]->nb[2],
                (size_t)Ncr * D2 * sizeof(float)));
            x = ln(ctx, x, w((prefix + ".norm.weight").c_str()),
                   w((prefix + ".norm.bias").c_str()));
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_ln").c_str());
            // projects is a 1x1 conv == per-pixel GEMM. The token layout
            // {D2, P, S} is already (C_in, N), so a plain mul_mat against the
            // reshaped weight is exact and skips the direct-conv kernel's
            // per-output-thread scalar loop entirely.
            static const int kTapChLocal[4] = {256, 512, 1024, 1024};
            const int oc_tap = kTapChLocal[i];
            ggml_tensor* w2 = ggml_reshape_2d(
                ctx, w((prefix + ".projects." + std::to_string(i) +
                        ".weight").c_str()),
                D2, oc_tap);  // gguf ne {1,1,ic,oc} -> (ic, oc)
            x = ggml_mul_mat(ctx, w2, x);  // {oc, P, S} (oc on ne[0])
            x = ggml_add(
                ctx, x,
                ggml_reshape_4d(ctx, w((prefix + ".projects." +
                                        std::to_string(i) + ".bias").c_str()),
                                oc_tap, 1, 1, 1));
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_proj").c_str());
            // y ne {oc, P, S} has p = h*Wp + w (w fastest). Reshaping it
            // directly to {oc,Hp,Wp,S} would swap h/w (C-order); route via
            // permute {P, oc, S} so the p split lands as {Wp, Hp} w-fast.
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));  // {P, oc, S}
            // {Wp, Hp, oc, S} (w-fast) for the resize conv
            x = ggml_reshape_4d(ctx, x, Wp, Hp, oc_tap, S);
            x = ggml_add(ctx, x, uv_dp[i]);
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_uv").c_str());
            const std::string rl = prefix + ".resize_layers." + std::to_string(i);
            if (i == 0) {
                // NOTE: ggml's conv_transpose_2d_p0 kernel is the single
                // largest GPU cost (~33%). A GEMM+pixel_shuffle equivalent
                // (k==s case) was prototyped in tests/test_convt_gemm.cpp —
                // the math checks out there, but folding it into the graph
                // needs a 6-D intermediate (o,i,j x w,h interleaves) that
                // ggml's 4-D views cannot express; revisit with a conversion-
                // time weight repack + dedicated op (TODO P2).
                x = ggml_add(ctx, ggml_conv_transpose_2d_p0(
                                      ctx, w((rl + ".weight").c_str()), x, 4),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 1) {
                x = ggml_add(ctx, ggml_conv_transpose_2d_p0(
                                      ctx, w((rl + ".weight").c_str()), x, 2),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = conv_2d_f32(ctx, w((rl + ".weight").c_str()), x, 2, 2, 1, 1,
                                 1, 1);
                x = ggml_add(ctx, x, bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            }  // i == 2: Identity
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_resize").c_str());
            // layer_rn convs have no bias
            taps[i] = conv3x3(ctx, prefix + ".scratch.layer" +
                                  std::to_string(i + 1) + "_rn",
                              x, false);
            dmpn(taps[i], ("cpp_dpt" + std::to_string(i) + "_rn").c_str());
        }
        ggml_tensor* o = refinenet(ctx, prefix + ".scratch.refinenet4", taps[3],
                                   nullptr, taps[2]->ne[0], taps[2]->ne[1]);
        o = refinenet(ctx, prefix + ".scratch.refinenet3", o, taps[2],
                      taps[1]->ne[0], taps[1]->ne[1]);
        o = refinenet(ctx, prefix + ".scratch.refinenet2", o, taps[1],
                      taps[0]->ne[0], taps[0]->ne[1]);
        // refinenet1 keeps the same size (no-op interpolate)
        o = refinenet(ctx, prefix + ".scratch.refinenet1", o, taps[0],
                      taps[0]->ne[0], taps[0]->ne[1]);
        o = ggml_add(ctx, o, uv_dp[4]);  // fused uv embed at 1/4 resolution
        dmpn(o, "cpp_dpt_fused_uv");
        // prediction heads: 1x1 conv to 16 channels, pixel-shuffle x4
        ggml_tensor* logits = conv1x1(ctx, prefix + ".proj", o);
        dmpn(logits, "cpp_dpt_logits");
        logits = pixel_shuffle(ctx, logits, 4);  // {W, H, 1, S}
        *out_depth = ggml_exp(ctx, logits);
        ggml_tensor* clog = conv1x1(ctx, prefix + ".proj_conf", o);
        clog = pixel_shuffle(ctx, clog, 4);
        *out_conf = ggml_add(ctx, ggml_exp(ctx, clog), in_one);  // 1 + exp(x)
    }

    // ---------- host-side inputs (shape-derived, cached per runtime) ----------
    void prepare_host_inputs() {
        const int D_head = dh;
        const HostTensor* per_bb = m->tensor("bb.rope_embed.periods");
        const HostTensor* per_agg = m->tensor("agg.rope_periods");
        if (!per_bb || !per_agg) {
            log_error("rope periods buffers missing from GGUF");
            return;
        }
        const float* pbb = (const float*)per_bb->data.data();
        const float* pagg = (const float*)per_agg->data.data();
        // backbone rope rows: identity for cls + storage, grid for patches
        std::vector<float> rows_cos_bb, rows_sin_bb, rows_cos_agg, rows_sin_agg;
        build_rope_rows(Hp, Wp, D_head, kPrefixBB, false, pbb, rows_cos_bb);
        build_rope_rows(Hp, Wp, D_head, kPrefixBB, true, pbb, rows_sin_bb);
        build_rope_rows(Hp, Wp, D_head, Ncr, false, pagg, rows_cos_agg);
        build_rope_rows(Hp, Wp, D_head, Ncr, true, pagg, rows_sin_agg);
        // expand to full {dh, nh, T, S}: every (head, view) repeats the row set
        auto expand_rows = [&](const std::vector<float>& rows, int T,
                               std::vector<float>& out) {
            out.resize((size_t)D_head * nh * T * S);
            // ggml {dh, nh, T, S}: linear = d + dh*h + dh*nh*t + dh*nh*T*s
            for (int s = 0; s < S; s++)
                for (int t = 0; t < T; t++)
                    for (int h = 0; h < nh; h++)
                        for (int d = 0; d < D_head; d++)
                            out[((size_t)s * nh * T + (size_t)t * nh + h) *
                                    D_head +
                                d] = rows[(size_t)t * D_head + d];
        };
        expand_rows(rows_cos_bb, Nbb, host_cos_bb);
        expand_rows(rows_sin_bb, Nbb, host_sin_bb);
        expand_rows(rows_cos_agg, Nagg, host_cos_agg);
        expand_rows(rows_sin_agg, Nagg, host_sin_agg);
        // dense-head uv embeddings: 4 taps at patch grid + fused at 1/4 res
        static const int kTapCh[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            build_dpt_uv_embed(Hp, Wp, kTapCh[i], host_uv_dp[i]);
        }
        build_dpt_uv_embed(Hp * 4, Wp * 4, m->meta.dpt_features,
                           host_uv_dp[4]);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            std::string d(MAP_DUMP_DIR());
            auto save = [&](const std::string& f, const std::vector<float>& v) {
                FILE* fp = fopen((d + "/" + f).c_str(), "wb");
                fwrite(v.data(), 4, v.size(), fp);
                fclose(fp);
            };
            save("cpp_rope_cos_bb.bin", host_cos_bb);
            save("cpp_rope_sin_bb.bin", host_sin_bb);
        }
#endif
    }

    // ---------- weights ----------
    // CUDA-parity hook (default off, so every existing model keeps its
    // native quantized GEMM path). Pi4Impl overrides it: CUDA's MMQ
    // kernels quantize ACTIVATIONS to q8_1 online (block scale = max/127),
    // whose noise floor (med rel 0.0054, p99 0.39 — measured vs a numpy
    // q8_1 simulation matching MMQ to 1.1e-6) is ~33x the weight-quant
    // noise. pi4's 18+16-block stack with massive activations amplifies
    // that chaotically on degenerate inputs (teaser identical-frame pair:
    // scale drifted 21%). Staging the quantized weights as F32 on CUDA
    // restores the GPU floor of the staged CPU path (CPU keeps f32
    // activations for f32 weights). Cost: VRAM grows to the
    // f32 tier and GEMMs run f32 cuBLAS — acceptable because pi4's
    // bottleneck is the sparse refiner's gather bandwidth, not GEMM
    // throughput.
    virtual bool dequant_quant_on_cuda() const { return false; }

    // Finer-grained CUDA staging: tensor-name prefixes whose QUANTIZED
    // weights are staged as F32 on a CUDA backend. NON-EMPTY overrides the
    // all-or-nothing hook above (default empty = every model that does not
    // override it keeps its existing behaviour byte-for-byte). Pi4Impl uses
    // this to EXCLUDE its scale head: prefix attribution on the kart gate
    // frames (2026-12-08) showed `shead.` is the ONLY prefix whose staging
    // makes the recovered metric scale WORSE — see Pi4Impl's comment.
    virtual std::vector<const char*> cuda_dequant_prefixes() const {
        return {};
    }

    // F16-weight staging hook: prefixes whose F32 weights are STORED as F16
    // on a CUDA backend (default empty). The point is the F16 im2col path:
    // the im2col kernel's dst type drives its write traffic, so an F16 dst
    // halves it and drops the f16->f32->f16 round trip. The caller MUST route
    // those convs through an F16 mul_mat helper (both operands F16) and MUST
    // keep biases / conv_transpose weights out of the list — a F16 bias added
    // to a F32 activation trips the binbcast type assert, and
    // ggml_conv_transpose_2d is F32-only. CUDA only; CPU/Vulkan keep F32 and
    // their conv helper falls back. MoGe2Impl uses this for its ConvStack
    // (im2col was 31.3% of its CUDA kernel time).
    virtual std::vector<const char*> f16_weight_prefixes() const {
        return {};
    }

    // F16-NATIVE staging hook: prefixes whose GGUF-F16 weights are KEPT F16
    // on a CUDA backend instead of being widened to F32 (default empty, so
    // every model that does not override it keeps the widening).
    //
    // Why the widening exists: an F16 GGUF tensor is exactly representable
    // in F32, so staging it F32 makes the f16 tier bit-identical to the f32
    // tier. On CUDA that costs the F16 tensor-core path — the GEMM falls to
    // s1688gemm (TF32) and the activation is rounded to 10 mantissa bits.
    //
    // What keeping F16 buys (moge2 f16 tier, nsys 2026-12-08, 518x518 S=1):
    // 17.88 ms of 56.4 ms (31.7%, 159 instances) was cutlass s1688gemm TF32.
    // An F16-weight mul_mat runs h16816gemm instead, and the activation's
    // mantissa gets WIDER (F16 11 bit vs TF32 10 bit) — the precision risk
    // is the exponent range (5 vs 8 bit), not the mantissa, so it has to be
    // probed per model. MoGe2Impl lists its 144 encoder linears + 3 scale
    // head linears and keeps the default on every other arch.
    //
    // The prefix MUST only match LINEAR weights: a F16 conv weight would
    // reach conv_2d_f32's F32 im2col. MoGe2Impl's F16 tensors are exactly
    // {q,k,v,proj,fc1,fc2}.weight x 24 blocks + shead.{0,2,4}.weight (all
    // verified from the GGUF, no conv among them).
    virtual std::vector<const char*> f16_native_prefixes() const {
        return {};
    }

    // CPU-parity hook: tensor-name prefixes whose QUANTIZED weights are
    // staged as F32 on the CPU backend (default = the shared DINOv2
    // backbone; Dust3rImpl names its encoder "enc."). The prefix must cover
    // the encoder BLOCKS only: in every fleet GGUF the quantized tensors
    // under the prefix are exactly the backbone blocks (the other bb.* /
    // enc.* tensors are F32), and pi4's "enc." would additionally catch
    // the encoder->decoder projection (see Pi4Impl). Why the
    // backbone only: ggml-cpu's quantized matmul quantizes the ACTIVATIONS
    // too — Q8_0 per 32 elements under q8_0 weights, Q8_K per 256 under
    // K-quants (one fp16 scale for the whole 256-wide block;
    // ggml_compute_forward_mul_mat). The GPU backends keep the activation
    // rounding far coarser-grained (CUDA MMQ: q8_1 per 32, the hook above;
    // cuBLAS/Vulkan paths: f16 weights x f16/f32 activations), which is why
    // the same GGUF gates clean on CUDA/Vulkan. ViT token streams
    // carry per-channel outliers that make one 256-wide block scale crush
    // every small element of the block, so the CPU quant tiers used to
    // sit 1.5-5.6x above the GPU tiers on the same GGUF. Attribution by
    // staging subsets (teaser/kart gate frames, 2026-11-28; "all" = every
    // quantized tensor, encoder = this hook only):
    //   omega q8_0   depth  native 0.01707  encoder 0.00544  all 0.00513
    //   pi3   q5_K   lp     native 0.07286  encoder 0.05739  all 0.06089
    //   pi3x  q6_K   lp     native 0.08182  encoder 0.01886  all 0.01886
    //   mapanything q6_K depth native 0.02551 encoder 0.00509  all 0.00248
    //   vggt-1b q5_K depth  native 0.05879  encoder 0.04980  all 0.05008
    //   dust3r q6_K  lp     native 0.03234  encoder 0.01314  all 0.01263
    // (pi4 q8_0 kart CPU cell, three variants: native lp 0.00645 / scale rel
    // 0.01556; enc.blocks staged 0.00665 / 0.00501; enc.projection staged too
    // 0.01306 / 0.02242 -> pi4 stages the blocks only.)
    // The encoder explains the whole excess on every model, so the decoder
    // / head weights keep the native int8 dot and their RAM saving; the
    // staged part costs F32 RAM (302M params = 1.2 GB on the 518-family
    // backbones) and no measurable CPU time (pi3x q6_K P50 12.4-12.8 s
    // either way). MAPGGML_CPU_NATIVE_QUANT=<non-empty> restores the
    // pre-2026-11-28 behaviour (not gate-covered; its floors are the
    // "native" column above and in benchmarks/results/gate_matrix.md).
    virtual std::vector<const char*> cpu_dequant_prefixes() const {
        return {"bb."};
    }

    // Backend-level knobs a model needs set BEFORE the first kernel runs. ggml
    // reads MAPGGML_F16_GEMM_ACC32 from its batched_mul_mat_traits<GGML_TYPE_F16>
    // static initialiser, which fires on the FIRST F16 mul_mat of the process
    // — i.e. at graph compute, long after staging — so setting it here is early
    // enough. Default no-op; MoGe2Impl opts into FP32 accumulation (patch 0005).
    virtual void configure_backend_env() const {}

    bool stage_weights() {
        configure_backend_env();
        const size_t n = m->tensors.size();
        ggml_init_params wp{ggml_tensor_overhead() * n + (1u << 20), nullptr,
                            true};
        wctx = ggml_init(wp);
        if (!wctx) return false;
        // F16-stored weights are exactly representable in F32: staging them
        // as F32 makes the f16 GGUF tier bit-identical to the f32 tier on
        // every backend (the CUDA f16-weight GEMM kernels otherwise quantize
        // activations internally; the CPU backend already cast per call).
        // K-quants keep their native type — the quant IS the tier — unless
        // the model opts into CUDA dequant staging (hook above).
        const bool dq_cuda =
            dequant_quant_on_cuda() && be.name.rfind("CUDA", 0) == 0;
        // Priority: (1) the MAPGGML_CUDA_DEQUANT_PREFIXES env override (an
        // A/B probe, "none" = native int8), (2) the model's own
        // cuda_dequant_prefixes() hook, (3) the all-or-nothing
        // dequant_quant_on_cuda() hook.
        std::vector<std::string> dq_cuda_prefixes;
        bool dq_cuda_prefix_mode = false;
        if (be.name.rfind("CUDA", 0) == 0) {
            if (const char* e = getenv("MAPGGML_CUDA_DEQUANT_PREFIXES")) {
                dq_cuda_prefix_mode = true;
                const std::string s(e);
                size_t pos = 0;
                while (pos <= s.size()) {
                    const size_t c = s.find(',', pos);
                    const std::string p = s.substr(
                        pos, c == std::string::npos ? std::string::npos : c - pos);
                    if (p == "none") { dq_cuda_prefixes.clear(); break; }
                    if (!p.empty()) dq_cuda_prefixes.emplace_back(p);
                    if (c == std::string::npos) break;
                    pos = c + 1;
                }
                log_info("cuda dequant staging: ENV OVERRIDE, %zu prefix(es)%s",
                         dq_cuda_prefixes.size(),
                         dq_cuda_prefixes.empty() ? " (none -> native int8)"
                                                  : "");
            } else {
                for (const char* p : cuda_dequant_prefixes())
                    dq_cuda_prefixes.emplace_back(p);
                if (!dq_cuda_prefixes.empty()) dq_cuda_prefix_mode = true;
            }
            if (!dq_cuda_prefix_mode && dq_cuda) {
                dq_cuda_prefixes.emplace_back("");  // empty prefix matches all
                dq_cuda_prefix_mode = true;
            }
            for (const auto& p : dq_cuda_prefixes)
                log_info("cuda dequant staging:   prefix '%s'",
                         p.empty() ? "<ALL>" : p.c_str());
        }
        const bool dq_cpu_native = [] {
            const char* e = getenv("MAPGGML_CPU_NATIVE_QUANT");
            return e && *e;
        }();
        std::vector<std::string> dq_cpu;
        if (be.name == "CPU" && !dq_cpu_native)
            for (const char* p : cpu_dequant_prefixes()) dq_cpu.emplace_back(p);
        auto dq_cpu_hit = [&dq_cpu](const std::string& name) {
            for (const auto& p : dq_cpu)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        size_t n_dq_cuda = 0, n_f16w = 0, n_f16n = 0;
        std::vector<std::string> f16w;
        // MAPGGML_NO_F16CONV is the same-binary A/B control arm for the F16
        // im2col island (moge2: 2026-12-08). Unset = the island, which is the
        // shipped default; SET-BUT-EMPTY also disables, so an A/B "on" run must
        // UNSET the variable rather than clear it.
        if (be.name.rfind("CUDA", 0) == 0 &&
            getenv("MAPGGML_NO_F16CONV") == nullptr)
            for (const char* p : f16_weight_prefixes()) f16w.emplace_back(p);
        // MAPGGML_NO_F16NATIVE is the control arm for the F16-NATIVE linear
        // staging (same unset-is-on semantics as above).
        std::vector<std::string> f16n;
        if (be.name.rfind("CUDA", 0) == 0 &&
            getenv("MAPGGML_NO_F16NATIVE") == nullptr) {
            if (const char* e = getenv("MAPGGML_F16NATIVE_PREFIXES")) {
                // attribution probe: comma-separated prefixes, "none" = off
                const std::string s(e);
                size_t pos = 0;
                while (pos <= s.size()) {
                    const size_t c = s.find(',', pos);
                    const std::string p = s.substr(
                        pos, c == std::string::npos ? std::string::npos : c - pos);
                    if (p == "none") { f16n.clear(); break; }
                    if (!p.empty()) f16n.emplace_back(p);
                    if (c == std::string::npos) break;
                    pos = c + 1;
                }
            } else {
                for (const char* p : f16_native_prefixes()) f16n.emplace_back(p);
            }
        }
        auto f16n_hit = [&f16n](const std::string& name) {
            // LINEAR weights only: a F16 conv weight would reach conv_2d_f32's
            // F32 im2col and silently undo the F16 conv island. A linear's
            // ne[0] is its input width (>= 64 everywhere in the fleet); a
            // conv kernel is <= 7. The caller passes the name only, so the
            // shape check happens in staged_type.
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            for (const auto& p : f16n)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        auto f16w_hit = [&f16w](const std::string& name) {
            // weights only: a F16 bias under a F32 activation asserts in
            // binbcast (ggml_add does not type-check). Of the resampler
            // weights only the conv_transpose one (".0.weight") must stay
            // F32 — ggml_conv_transpose_2d is F32-only. Its ".1.weight" is an
            // ordinary 3x3 conv and is the LARGEST im2col in the graph (592x592
            // at ConvStack level 4), so excluding it here cost 17 F32 im2cols
            // of 10.4 ms.
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            if (name.find(".resamplers.") != std::string::npos &&
                name.size() >= 10 &&
                name.compare(name.size() - 10, 10, ".0.weight") == 0)
                return false;
            for (const auto& p : f16w)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        auto staged_type = [&dq_cuda_prefixes, dq_cuda_prefix_mode, dq_cuda,
                            &dq_cpu_hit, &n_dq_cuda, &f16w_hit, &f16n_hit,
                            &n_f16w, &n_f16n](const std::string& name,
                                             ggml_type t, int64_t ne0) {
            if (t == GGML_TYPE_F16) {
                // keep the GGUF's F16 where the model asks for it (CUDA only:
                // f16n is empty elsewhere, so CPU/Vulkan keep widening).
                if (ne0 >= 64 && f16n_hit(name)) {
                    n_f16n++;
                    return GGML_TYPE_F16;
                }
                return GGML_TYPE_F32;
            }
            if (t == GGML_TYPE_F32 && f16w_hit(name)) {
                n_f16w++;
                return GGML_TYPE_F16;
            }
            if (!ggml_is_quantized(t)) return t;
            if (dq_cuda_prefix_mode) {
                for (const auto& p : dq_cuda_prefixes)
                    if (name.rfind(p, 0) == 0) { n_dq_cuda++; return GGML_TYPE_F32; }
                return t;
            }
            if (dq_cuda) { n_dq_cuda++; return GGML_TYPE_F32; }
            if (dq_cpu_hit(name)) return GGML_TYPE_F32;
            return t;
        };
        for (const auto& [name, ht] : m->tensors) {
            ggml_tensor* t = ggml_new_tensor(wctx, staged_type(name, ht.type, ht.ne[0]), 4, ht.ne);
            ggml_set_name(t, name.c_str());
            wt[name] = t;
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, be.handle);
        if (!wbuf) return false;
        size_t n_dq_cpu = 0, n_quant = 0, n_f16_gguf = 0;
        for (const auto& [name, ht] : m->tensors) {
            if (ggml_is_quantized(ht.type)) n_quant++;
            if (ht.type == GGML_TYPE_F16) n_f16_gguf++;
            if (ht.type == GGML_TYPE_F16) {
                const int64_t nels =
                    ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                if (wt[name]->type == GGML_TYPE_F16) {
                    // kept F16 (f16_native_prefixes): the GGUF bytes are
                    // already exactly what the backend wants.
                    ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                            nels * sizeof(ggml_fp16_t));
                    continue;
                }
                std::vector<float> f32((size_t)nels);
                const auto* h16 = reinterpret_cast<const ggml_fp16_t*>(
                    ht.data.data());
                for (int64_t i = 0; i < nels; i++)
                    f32[(size_t)i] = ggml_fp16_to_fp32(h16[i]);
                ggml_backend_tensor_set(wt[name], f32.data(), 0,
                                        nels * sizeof(float));
            } else if (ggml_is_quantized(ht.type) &&
                       wt[name]->type == GGML_TYPE_F32) {
                if (!dq_cuda) n_dq_cpu++;
                // row-wise dequantization via the type traits (same code
                // path the CPU backend uses before its f32 dot products)
                const int64_t nrows = ht.ne[1] * ht.ne[2] * ht.ne[3];
                const size_t row_bytes = ggml_row_size(ht.type, ht.ne[0]);
                std::vector<float> f32((size_t)(nrows * ht.ne[0]));
                const ggml_to_float_t to_float =
                    ggml_get_type_traits(ht.type)->to_float;
                for (int64_t r = 0; r < nrows; r++)
                    to_float(ht.data.data() + (size_t)r * row_bytes,
                             f32.data() + (size_t)r * ht.ne[0], ht.ne[0]);
                ggml_backend_tensor_set(wt[name], f32.data(), 0,
                                        f32.size() * sizeof(float));
            } else if (ht.type == GGML_TYPE_F32 &&
                       wt[name]->type == GGML_TYPE_F16) {
                const int64_t nels =
                    ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                std::vector<ggml_fp16_t> h16((size_t)nels);
                const float* f32 =
                    reinterpret_cast<const float*>(ht.data.data());
                for (int64_t i = 0; i < nels; i++)
                    h16[(size_t)i] = ggml_fp32_to_fp16(f32[i]);
                ggml_backend_tensor_set(wt[name], h16.data(), 0,
                                        nels * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                        nbytes_of(ht.type, ht.ne));
            }
        }
        if (!dq_cpu.empty() && n_quant > 0 && n_dq_cpu == 0) {
            // a stale prefix list would silently restore the noisy path
            log_error("cpu dequant staging: no quantized tensor matches the "
                      "prefix list");
            return false;
        }
        if (dq_cuda_prefix_mode && !dq_cuda_prefixes.empty() && n_quant > 0 &&
            n_dq_cuda == 0) {
            // same guard for the CUDA prefix list: a stale prefix would
            // silently restore the native int8 MMQ path
            log_error("cuda dequant staging: no quantized tensor matches the "
                      "prefix list");
            return false;
        }
        log_info("weights staged: %zu tensors, buffer %.2f GB", n,
                 ggml_backend_buffer_get_size(wbuf) / 1e9);
        if (n_dq_cpu > 0)
            log_info("cpu dequant staging: %zu of %zu quantized tensors -> F32",
                     n_dq_cpu, n_quant);
        if (n_dq_cuda > 0 || dq_cuda_prefix_mode)
            log_info("cuda dequant staging: %zu of %zu quantized tensors -> F32",
                     n_dq_cuda, n_quant);
        if (n_f16w > 0)
            log_info("f16 weight staging: %zu F32 weights -> F16", n_f16w);
        if (!f16n.empty() && n_f16_gguf > 0 && n_f16n == 0) {
            // a stale prefix would silently leave the TF32 path in place. Only
            // an error when the GGUF actually HAS F16 tensors: a quantized
            // tier carries none, and the hook is a no-op there by design.
            log_error("f16 native staging: no F16 tensor matches the prefix "
                      "list");
            return false;
        }
        if (n_f16n > 0)
            log_info("f16 native staging: %zu F16 weights kept F16", n_f16n);
        return true;
    }

    // ---------- graph ----------
    // virtual: the original-VGGT builder (VGGTImpl, below) overrides the
    // graph-construction stage while reusing weight staging and run()
    virtual bool build_graph() {
        prepare_host_inputs();
        // single merged graph: backbone (~600 nodes) + aggregator+heads;
        // sized with headroom so both fit in one ggml context
        const size_t kNodes = 20480;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1();
    }

    virtual bool build_stage1() {
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // ---- graph inputs (in_images is the only per-run input) ----
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_cos_bb = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nbb, S);
        in_sin_bb = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nbb, S);
        ggml_set_input(in_cos_bb);
        ggml_set_input(in_sin_bb);
        in_cos_agg = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nagg, S);
        in_sin_agg = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nagg, S);
        ggml_set_input(in_cos_agg);
        ggml_set_input(in_sin_agg);
        in_one = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        in_fov_min = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_one);
        ggml_set_input(in_fov_min);
        static const int kTapChDpt[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            uv_dp[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp, Hp,
                                          kTapChDpt[i], 1);
            ggml_set_input(uv_dp[i]);
        }
        uv_dp[4] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp * 4, Hp * 4,
                                      256, 1);
        ggml_set_input(uv_dp[4]);

        // ---- backbone -> patch tokens ----
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        out_patches = backbone(gctx, img);
#ifdef MAPGGML_ENABLE_DUMP
        // dump point; set_output pins the buffer against pool reuse, which
        // would otherwise cost ~51 MB of live working set in production
        ggml_set_output(out_patches);
#endif

        // ---- aggregator + heads in the SAME graph: the backbone output
        // feeds the aggregator in-graph, so there is no host bridge and one
        // backend synchronization covers the whole model
        std::vector<ggml_tensor*> inter;
        aggregator(gctx, out_patches, inter);
        if (inter.size() != 4) {
            log_error("expected 4 cached layers, got %zu", inter.size());
            return false;
        }
        for (int i = 0; i < 4; i++) {
#ifdef MAPGGML_ENABLE_DUMP
            ggml_set_output(inter[i]);  // keep alive (dump reads)
#endif
            if (opts.expose_tokens)
                ggml_set_output(inter[i]);  // keep alive (token export reads)
            inter_nodes.push_back(inter[i]);
        }
        out_last = inter.back();
#ifdef MAPGGML_ENABLE_DUMP
        ggml_set_output(out_last);
#endif
        if (m->meta.enable_text_alignment) {
            out_text = text_head(gctx, out_last);
            ggml_set_output(out_text);
        }
        out_pose = camera_head(gctx, inter[3]);
        if (!opts.cameras_only) {
            dense_head(gctx, inter, &out_depth, &out_depthc);
            ggml_set_output(out_depth);
            ggml_set_output(out_depthc);
        }
        ggml_set_output(out_pose);

        graph = ggml_new_graph_custom(gctx, 20480, false);
        ggml_build_forward_expand(graph, out_patches);
        for (int i = 0; i < 4; i++)
            ggml_build_forward_expand(graph, inter_nodes[i]);
        ggml_build_forward_expand(graph, out_last);
        if (out_text)
            ggml_build_forward_expand(graph, out_text);
        ggml_build_forward_expand(graph, out_pose);
        if (out_depth) {
            ggml_build_forward_expand(graph, out_depth);
            ggml_build_forward_expand(graph, out_depthc);
        }
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("graph allocation failed");
            return false;
        }

        // static inputs are uploaded ONCE here (the gallocr-assigned device
        // addresses are reused every run); only in_images changes per run
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_bb, host_cos_bb.data(), 0,
                                host_cos_bb.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_bb, host_sin_bb.data(), 0,
                                host_sin_bb.size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_agg, host_cos_agg.data(), 0,
                                host_cos_agg.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_agg, host_sin_agg.data(), 0,
                                host_sin_agg.size() * sizeof(float));
        const float one = 1.0f, fov_min = kFovMin;
        ggml_backend_tensor_set(in_one, &one, 0, sizeof(float));
        ggml_backend_tensor_set(in_fov_min, &fov_min, 0, sizeof(float));
        for (int i = 0; i < 5; i++) {
            ggml_backend_tensor_set(uv_dp[i], host_uv_dp[i].data(), 0,
                                    host_uv_dp[i].size() * sizeof(float));
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) {
                std::string f = std::string(MAP_DUMP_DIR()) + "/cpp_uv" +
                                std::to_string(i) + ".bin";
                FILE* fp = fopen(f.c_str(), "wb");
                fwrite(host_uv_dp[i].data(), 4, host_uv_dp[i].size(), fp);
                fclose(fp);
            }
#endif
        }
        log_info("graph built: %d nodes (backbone+aggregator+heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    // ---------- inference ----------
    bool run(const float* imgs, VGGTOutputs& out) {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        // the only per-run input; every other input is static and was
        // uploaded once at build time. imgs goes straight to the backend:
        // normalization is the graph's first op (GGUF mean/std), so no
        // host-side intermediate buffer is needed.
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t1 = now();
        ggml_backend_graph_compute(be.handle, graph);
        const auto t2 = now();
        out.timing_ms["input_upload"] = ms_between(t0, t1);
        out.timing_ms["graph_compute"] = ms_between(t1, t2);
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MAPGGML_ENABLE_DUMP
        // all dump reads happen after the single compute
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
            log_info("dumped %s", dbg_names[i].c_str());
        }
        for (size_t i = 0; i < dbg_nodes_late.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes_late[i]));
            ggml_backend_tensor_get(dbg_nodes_late[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names_late[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
            log_info("dumped %s", dbg_names_late[i].c_str());
        }
        if (MAP_DUMP_ACTIVE()) {
            const char* dump_dir = MAP_DUMP_DIR();
            std::string f = std::string(dump_dir) + "/cpp_patches.bin";
            std::vector<float> tmpP((size_t)C * P * S);
            ggml_backend_tensor_get(out_patches, tmpP.data(), 0,
                                    tmpP.size() * sizeof(float));
            FILE* fp = fopen(f.c_str(), "wb");
            fwrite(tmpP.data(), 4, tmpP.size(), fp);
            fclose(fp);
            log_info("dumped %s", f.c_str());
            for (int i = 0; i < 4; i++) {
                std::vector<float> tmpI((size_t)2 * C * Nagg * S);
                ggml_backend_tensor_get(inter_nodes[i], tmpI.data(), 0,
                                        tmpI.size() * sizeof(float));
                std::string fi = std::string(dump_dir) + "/cpp_inter" +
                                 std::to_string(m->meta.cached_layer_idx[i]) +
                                 ".bin";
                FILE* fpi = fopen(fi.c_str(), "wb");
                fwrite(tmpI.data(), 4, tmpI.size(), fpi);
                fclose(fpi);
            }
            log_info("dumped cached layers");
        }
#endif

        if (opts.expose_tokens) {
            // cached-layer tokens {2C, Nagg, S} per layer, appended in
            // cached_layer_idx order; per layer torch (S, Nagg, 2C) under
            // the repo's memory-order rules (ne[0] fastest).
            const int C2 = 2 * C;
            const size_t per_layer = (size_t)C2 * Nagg * S;
            out.cached_tokens.resize(per_layer * inter_nodes.size());
            for (size_t i = 0; i < inter_nodes.size(); i++) {
                ggml_backend_tensor_get(
                    inter_nodes[i], out.cached_tokens.data() + i * per_layer,
                    0, per_layer * sizeof(float));
            }
            out.cached_layer_idx.assign(m->meta.cached_layer_idx,
                                        m->meta.cached_layer_idx + 4);
            out.patch_token_start = Ncr;
        }

        // pose {9, S} -> torch (S, 9)
        out.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(out_pose, out.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));

        // {W, H, ch, S} -> torch (S, H, W, ch)
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)W * H * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            dst.resize((size_t)S * H * W * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        const size_t src = (size_t)w + (size_t)W * h +
                                           (size_t)W * H * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * H + h) * W + w) * ch + c] =
                                tmp[src + (size_t)W * H * c];
                        }
                    }
                }
            }
        };
        out.out_h = H;  // omega's pixel-shuffle head returns the input res
        out.out_w = W;
        if (out_depth) {
            fetch_perm(out_depth, 1, out.depth);
            fetch_perm(out_depthc, 1, out.depth_conf);
        }

        if (out_text) {
            constexpr int kTextDim = 2048;  // 2 * embed_dim(1024)
            std::vector<float> tmp(kTextDim);
            ggml_backend_tensor_get(out_text, tmp.data(), 0,
                                    kTextDim * sizeof(float));
            // official head ends with F.normalize(dim=-1)
            double n2 = 0.0;
            for (float v : tmp) n2 += double(v) * v;
            const float inv = n2 > 0.0 ? float(1.0 / std::sqrt(n2)) : 0.0f;
            for (float& v : tmp) v *= inv;
            out.text_embedding = std::move(tmp);
        }
        return true;
    }

    // ---------- IGraphBuilder ----------
    // Load-time: shapes/derived constants, weight staging, graph build,
    // one-time upload of static inputs.
    bool init(const GGUFModel& model, Backend backend, int n_views, int height,
              int width, const RuntimeOptions& runtime_opts) override {
        m = &model;
        be = backend;
        opts = runtime_opts;
        S = n_views;
        H = height;
        W = width;
        C = model.meta.embed_dim;
        nh = model.meta.num_heads;
        dh = C / nh;
        const int ps = model.meta.patch_size;
        if (height < ps || width < ps) {
            log_error("H and W must be at least the patch size %d, got %dx%d",
                      ps, height, width);
            return false;
        }
        // Non-multiple sizes are fine: the patch conv truncates
        // (floor((H-ps)/ps)+1 == H/ps integer division), matching torch.
        Hp = height / ps;
        Wp = width / ps;
        P = Hp * Wp;
        Ncr = 1 + model.meta.num_register_tokens;
        Nbb = kPrefixBB + P;
        Nagg = Ncr + P;
        const auto build_t0 = std::chrono::steady_clock::now();
        if (weights_from) {
            wt = weights_from->wt;
        } else if (!stage_weights()) {
            log_error("vggt: weight staging failed");
            return false;
        }
        log_info("vggt: weights staged, building graph");
        if (!build_graph()) {
            log_error("builder init failed");
            return false;
        }
        build_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - build_t0)
                       .count();
        // graph-shape debugging aid, valid in every build for every
        // registered builder (moved here from the pi3 builder so the
        // switch is uniform; unlike the dumps it has no compile-time
        // dependency)
        if (!opts.dot_path.empty())
            ggml_graph_dump_dot(graph, nullptr, opts.dot_path.c_str());
        return true;
    }

    // own backend buffer for the static graph inputs (see build_stage1_vggt)
    ggml_context* ictx = nullptr;
    ggml_backend_buffer_t ibuf = nullptr;

    virtual ~Impl() {
        if (galloc) ggml_gallocr_free(galloc);
        if (gctx) ggml_free(gctx);
        if (ibuf) ggml_backend_buffer_free(ibuf);
        if (ictx) ggml_free(ictx);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
    }
};

// -----------------------------------------------------------------
// The original-VGGT builder (facebook/VGGT-1B, general.architecture="vggt").
// Differences vs vggt-omega, grounded in the official sources:
//   * patch_embed is DINOv2: no rope; a learnable pos_embed (1, 1+P0, C)
//     added over [cls | patches] BEFORE the register tokens are inserted
//     (registers carry no positional embedding); identity at the official
//     518x518 resolution — other sizes need bicubic interpolation (TODO);
//   * BOTH frame and global attention apply the formula-based
//     RotaryPositionEmbedding2D (freq 100, patch coords +1, special tokens
//     at 0); omega applies rope only on frame attention via a periods
//     buffer, with a different channel layout;
//   * cross-frame blocks are named global_blocks (internals identical to
//     omega's inter_frame_blocks: qk-norm + LayerScale); frame blocks use a
//     plain qkv bias (no LinearKMaskedBias), and there are no
//     register-attention blocks;
//   * register count 4 (omega 16);
//   * camera head: 4-step adaLN iterative refinement (embed_pose /
//     poseLN_modulation / parameter-free adaln_norm / pose_branch),
//     producing pose_enc = activate(prev + delta) with fov = relu (no
//     +0.01 clamp);
//   * two classic-DPT heads (depth output_dim=2 activation=exp; point
//     output_dim=4 activation=inv_log; conf expp1 -> 1+exp), final
//     upsampling by bilinear interpolate to (Hp*patch, Wp*patch) instead of
//     omega's pixel_shuffle.
struct VGGTRuntime::VGGTImpl : VGGTRuntime::Impl {
    // host-side formula rope rows {dh, nh, Nagg, S} and DPT uv embeddings
    std::vector<float> host_cos_v, host_sin_v;
    std::vector<float> host_pos_embed;  // {1+P, C} rows (cls row first)
    std::vector<float> host_uv_tap[4];
    std::vector<float> host_uv_fused;   // {(Hp*ps), (Wp*ps), 128}
    ggml_tensor* in_cos_v = nullptr;
    ggml_tensor* in_sin_v = nullptr;
    ggml_tensor* in_pos_embed = nullptr;
    ggml_tensor* uv_tap[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* uv_fused = nullptr;

    // RotaryPositionEmbedding2D(frequency=100): per-axis frequency
    // f_j = 100^(-2j/32), j in [0,16), applied to the two dh/2 halves;
    // patch coords are (h+1, w+1) and special tokens sit at 0.
    void build_rope_rows_vggt() {
        const int dh_l = C / nh;
        const int half = dh_l / 4;  // 16: frequency count per axis
        host_cos_v.assign((size_t)dh_l * nh * Nagg * S, 0.0f);
        host_sin_v.assign((size_t)dh_l * nh * Nagg * S, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < nh; h++) {
                for (int t = 0; t < Nagg; t++) {
                    double py = 0.0, px = 0.0;
                    if (t >= Ncr) {
                        const int i = t - Ncr;
                        py = double(i / Wp) + 1.0;
                        px = double(i % Wp) + 1.0;
                    }
                    // ggml {dh_l, nh, Nagg, S} row-major: linear =
                    // d + dh_l*h + dh_l*nh*t + dh_l*nh*Nagg*s (matches the
                    // omega builder's expand_rows indexing)
                    float* crow = &host_cos_v[(((size_t)s * Nagg + t) * nh + h) * dh_l];
                    float* srow = &host_sin_v[(((size_t)s * Nagg + t) * nh + h) * dh_l];
                    for (int j = 0; j < half; j++) {
                        const double f = std::pow(100.0, -2.0 * j / (double)(half * 2));
                        const float cy = (float)std::cos(py * f);
                        const float sy = (float)std::sin(py * f);
                        const float cx = (float)std::cos(px * f);
                        const float sx = (float)std::sin(px * f);
                        crow[j] = cy;            crow[j + half] = cy;
                        crow[j + 2 * half] = cx; crow[j + 3 * half] = cx;
                        srow[j] = sy;            srow[j + half] = sy;
                        srow[j + 2 * half] = sx; srow[j + 3 * half] = sx;
                    }
                }
            }
        }
    }

    // DPT pos-embed tables: one per tap at the PATCH-grid resolution (the
    // official head applies pos_embed right after projects, before resize),
    // plus the fused map at full resolution; same utils as omega (verified
    // identical), so build_dpt_uv_embed is reused verbatim.
    void build_uv_tables_vggt() {
        for (int i = 0; i < 4; i++) {
            build_dpt_uv_embed(Hp, Wp, kTapChV[i], host_uv_tap[i]);
        }
        build_dpt_uv_embed(Hp * m->meta.patch_size, Wp * m->meta.patch_size,
                           128, host_uv_fused);
    }

    static constexpr int kTapChV[4] = {256, 512, 1024, 1024};

#ifdef MAPGGML_ENABLE_DUMP
    // blocks instrumented for the stage-by-stage parity sweep
    static bool is_dump_block(const std::string& p) {
        return p == "bb.blocks.0" || p == "agg.frame.0" || p == "agg.inter.0"
               || p == "dec.1" || p == "dec.2";
    }
    static std::string dump_tag(const std::string& p) {
        std::string s = p;
        for (auto& c : s)
            if (c == '.') c = '_';
        return s;
    }
    void dump_node(ggml_tensor* t, const std::string& name) const {
        ggml_set_output(t);
        dbg_nodes.push_back(t);
        dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + name + ".bin");
    }
#endif

    // x (64, R) with rows [y(32) | x(32)]: out = x*cos + rot32(x)*sin where
    // rot32 halves each 32-d segment (pairs (j, j+16)).
    ggml_tensor* rope_apply_vggt(ggml_context* ctx, ggml_tensor* x, int dh_l,
                                 ggml_tensor* cos_rows,
                                 ggml_tensor* sin_rows) const {
        auto seg = [&](ggml_tensor* t2d, int off) {
            // off is a 16-float segment index within each 64-float row
            return ggml_cont(ctx, ggml_view_2d(ctx, t2d, dh_l / 4, t2d->ne[1],
                                               t2d->nb[1],
                                               off * (dh_l / 4) * sizeof(float)));
        };
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, dh_l,
                                           x->ne[1] * x->ne[2] * x->ne[3]);
        ggml_tensor* c2d = ggml_reshape_2d(ctx, cos_rows, dh_l,
                                           cos_rows->ne[1] * cos_rows->ne[2] * cos_rows->ne[3]);
        ggml_tensor* s2d = ggml_reshape_2d(ctx, sin_rows, dh_l,
                                           sin_rows->ne[1] * sin_rows->ne[2] * sin_rows->ne[3]);
        ggml_tensor* v1 = seg(x2d, 0), * v2 = seg(x2d, 1);
        ggml_tensor* h1 = seg(x2d, 2), * h2 = seg(x2d, 3);
        ggml_tensor* cy1 = seg(c2d, 0), * cy2 = seg(c2d, 1);
        ggml_tensor* sy1 = seg(s2d, 0), * sy2 = seg(s2d, 1);
        ggml_tensor* cx1 = seg(c2d, 2), * cx2 = seg(c2d, 3);
        ggml_tensor* sx1 = seg(s2d, 2), * sx2 = seg(s2d, 3);
        ggml_tensor* o = ggml_concat(
            ctx,
            ggml_concat(ctx, ggml_sub(ctx, ggml_mul(ctx, v1, cy1),
                                      ggml_mul(ctx, v2, sy1)),
                        ggml_add(ctx, ggml_mul(ctx, v2, cy2),
                                 ggml_mul(ctx, v1, sy2)), 0),
            ggml_concat(ctx, ggml_sub(ctx, ggml_mul(ctx, h1, cx1),
                                      ggml_mul(ctx, h2, sx1)),
                        ggml_add(ctx, ggml_mul(ctx, h2, cx2),
                                 ggml_mul(ctx, h1, sx2)), 0),
            0);
        return ggml_cont(ctx, ggml_reshape_4d(ctx, o, dh_l, x->ne[1],
                                              x->ne[2], x->ne[3]));
    }

    // Attention with the VGGT rope layout (otherwise identical to
    // Impl::attention).
    ggml_tensor* attention_v(ggml_context* ctx, ggml_tensor* x, int dim,
                             const std::string& p, bool with_qk,
                             ggml_tensor* cos_rows, ggml_tensor* sin_rows,
                             int T, int B) const {
        const int dh_l = dim / nh;
        ggml_tensor* q_raw = lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                                 w((p + ".attn.q.bias").c_str()));
        ggml_tensor* v_raw = lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                                 w((p + ".attn.v.bias").c_str()));
        ggml_tensor* k_raw = lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                                 w((p + ".attn.k.bias").c_str()));
        ggml_tensor* q = ggml_reshape_4d(ctx, q_raw, dh_l, nh, T, B);
        ggml_tensor* k = ggml_reshape_4d(ctx, k_raw, dh_l, nh, T, B);
        ggml_tensor* v = ggml_reshape_4d(ctx, v_raw, dh_l, nh, T, B);
        if (with_qk) {
            q = ln(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                   w((p + ".attn.q_norm.bias").c_str()));
            k = ln(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                   w((p + ".attn.k_norm.bias").c_str()));
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(q, "vg_" + dump_tag(p) + "_q_norope");
            dump_node(k, "vg_" + dump_tag(p) + "_k_norope");
        }
        if (MAP_DUMP_ACTIVE() && p == "bb.blocks.0") {
            dump_node(q, "vg_bb0_q_raw");
            dump_node(k, "vg_bb0_k_raw");
            dump_node(v, "vg_bb0_v_raw");
        }
#endif
        if (cos_rows) {
            q = rope_apply_vggt(ctx, q, dh_l, cos_rows, sin_rows);
            k = rope_apply_vggt(ctx, k, dh_l, cos_rows, sin_rows);
        }
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
#ifdef MAPGGML_ENABLE_DUMP
        // dump AFTER the permute-cont: these are main-chain nodes, and the
        // {dh,T,nh,B} layout equals numpy (B,nh,T,dh) directly
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(q, "vg_" + dump_tag(p) + "_q_rope");
            dump_node(k, "vg_" + dump_tag(p) + "_k_rope");
        }
#endif
        ggml_tensor* o = attention_out(ctx, q, k, v,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(o, "vg_" + dump_tag(p) + "_sdpa");
        }
#endif
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                   w((p + ".attn.proj.bias").c_str()));
    }

    // Pre-norm block with LayerScale and the VGGT rope (no bias-mask).
    // eps: LayerNorm epsilon — the DINOv2 backbone uses 1e-6 (see
    // vision_transformer.py norm_layer), the aggregator blocks 1e-5.
    // mlp_swiglu: MapAnything's DINOv2-G/AAT blocks use SwiGLUFFNFused
    // (w12 2*hidden + w3) instead of the GELU fc1/fc2 pair.
    ggml_tensor* block_v(ggml_context* ctx, ggml_tensor* x, const std::string& p,
                         int dim, bool with_qk, ggml_tensor* cos_rows,
                         ggml_tensor* sin_rows, int T, int B,
                         float eps = kEpsLN, bool with_ls = true,
                         bool mlp_swiglu = false) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), eps);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "agg.frame.0") {
            dump_node(h, "vg_agg_frame_0_norm1");
        }
#endif
        h = attention_v(ctx, h, dim, p, with_qk, cos_rows, sin_rows, T, B);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(h, "vg_" + dump_tag(p) + "_attn");
        }
#endif
        if (with_ls) h = ggml_mul(ctx, h, w((p + ".ls1.gamma").c_str()));
        h = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, h, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()), eps);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(f, "vg_" + dump_tag(p) + "_mlpin");
        }
#endif
        if (mlp_swiglu) {
            // SwiGLUFFNFused: w12 (dim -> 2*hidden), silu(x1)*x2, w3.
            f = lin(ctx, f, w((p + ".mlp.w12.weight").c_str()),
                    w((p + ".mlp.w12.bias").c_str()));          // {2*Hid, T, B}
            const int64_t hid = f->ne[0] / 2;
            ggml_tensor* x1 = ggml_cont(ctx, ggml_view_3d(
                ctx, f, hid, f->ne[1], f->ne[2], f->nb[1], f->nb[2], 0));
            ggml_tensor* x2 = ggml_cont(ctx, ggml_view_3d(
                ctx, f, hid, f->ne[1], f->ne[2], f->nb[1], f->nb[2],
                hid * sizeof(float)));
            f = ggml_mul(ctx, ggml_silu(ctx, x1), x2);
            f = lin(ctx, f, w((p + ".mlp.w3.weight").c_str()),
                    w((p + ".mlp.w3.bias").c_str()));
        } else {
            f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                    w((p + ".mlp.fc1.bias").c_str()));
            f = ggml_gelu_erf(ctx, f);
            f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                    w((p + ".mlp.fc2.bias").c_str()));
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(f, "vg_" + dump_tag(p) + "_mlpout");
        }
#endif
        if (with_ls) f = ggml_mul(ctx, f, w((p + ".ls2.gamma").c_str()));
        ggml_tensor* out = ggml_add(ctx, h, f);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(out, "vg_" + dump_tag(p) + "_blk");
        }
#endif
        return out;
    }

    // DINOv2 patch embed: conv proj -> [cls | patches] + pos_embed ->
    // insert registers -> 24 blocks (no rope, no qk-norm) -> final norm ->
    // slice patch tokens {C, P, S}.
    ggml_tensor* backbone_vggt(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = conv_2d_f32(ctx, w("bb.patch_embed.proj.weight"), img,
                                     ps, ps, 0, 0);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls = ggml_repeat(ctx, w("bb.cls_token"),
                                       ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);  // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        ggml_tensor* regs = ggml_repeat(ctx, w("bb.register_tokens"),
                                        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 4, S));
        ggml_tensor* cls_row = ggml_cont(ctx, ggml_view_3d(ctx, pc, C, 1, S,
                                                           pc->nb[1], pc->nb[2], 0));
        ggml_tensor* pat = ggml_cont(ctx, ggml_view_3d(
            ctx, pc, C, P, S, pc->nb[1], pc->nb[2], C * sizeof(float)));
        ggml_tensor* tokens = ggml_concat(ctx, ggml_concat(ctx, cls_row, regs, 1),
                                          pat, 1);  // {C, Nbb, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(tokens);
            dbg_nodes.push_back(tokens);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/vg_tokens0.bin");
        }
#endif
        for (int i = 0; i < m->meta.depth; i++) {
            tokens = block_v(ctx, tokens, "bb.blocks." + std::to_string(i), C,
                             false, nullptr, nullptr, Nbb, S, 1e-6f);
        }
        tokens = ln(ctx, tokens, w("bb.norm.weight"), w("bb.norm.bias"), 1e-6f);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            // a cont COPY as an independent output; it must also be reachable
            // from the graph outputs (expanded explicitly in build), since
            // isolated tensors are never computed/allocated by the gallocr
            dbg_all_tok = ggml_cont(ctx, tokens);
            ggml_set_output(dbg_all_tok);
        }
#endif
        return ggml_cont(ctx, ggml_view_3d(ctx, tokens, C, P, S, tokens->nb[1],
                                           tokens->nb[2],
                                           (size_t)Ncr * C * sizeof(float)));
    }

    // Aggregator: same cam/register expansion and alternating frame/global
    // pattern as omega; BOTH attentions carry the formula rope; no
    // register-attention blocks.
    void aggregator_vggt(ggml_context* ctx, ggml_tensor* patches,
                         std::vector<ggml_tensor*>& inter) {
        ggml_tensor* cam = w("agg.cam_token");
        ggml_tensor* reg = w("agg.reg_token");
        const int nreg = m->meta.num_register_tokens;
        auto pick = [&](ggml_tensor* t, int idx) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1],
                                t->nb[2], idx * t->nb[2]);
        };
        ggml_tensor* cam_all;
        ggml_tensor* reg_all;
        if (S > 1) {
            cam_all = ggml_concat(ctx, pick(cam, 0),
                                  ggml_repeat(ctx, pick(cam, 1),
                                              ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S - 1)), 2);
            reg_all = ggml_concat(ctx, pick(reg, 0),
                                  ggml_repeat(ctx, pick(reg, 1),
                                              ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, nreg, S - 1)), 2);
        } else {
            cam_all = pick(cam, 0);
            reg_all = pick(reg, 0);
        }
        cam_all = ggml_reshape_3d(ctx, cam_all, C, 1, S);
        reg_all = ggml_reshape_3d(ctx, reg_all, C, nreg, S);
        ggml_tensor* tokens = ggml_concat(ctx, ggml_concat(ctx, cam_all, reg_all, 1),
                                          patches, 1);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(tokens, "vg_agg_in");
        }
#endif
        auto is_cached = [&](int i) {
            for (int r : m->meta.cached_layer_idx)
                if (r == i) return true;
            return false;
        };
        for (int i = 0; i < m->meta.aa_depth; i++) {
            // NOTE: the official Aggregator defaults qk_norm=True, so BOTH
            // the frame and the global blocks apply q_norm/k_norm.
            ggml_tensor* f = block_v(ctx, tokens, "agg.frame." + std::to_string(i),
                                     C, true, in_cos_v, in_sin_v, Nagg, S);
            ggml_tensor* g_in = ggml_reshape_3d(ctx, f, C, Nagg * S, 1);
            tokens = block_v(ctx, g_in, "agg.inter." + std::to_string(i), C,
                             true, in_cos_v, in_sin_v, Nagg * S, 1);
            tokens = ggml_reshape_3d(ctx, tokens, C, Nagg, S);
            if (is_cached(i)) {
                inter.push_back(ggml_concat(ctx, f, tokens, 0));
            }
        }
    }

    // Camera head: 4-step adaLN iterative refinement on the camera token
    // (index 0 of the last cached layer).
    ggml_tensor* camera_head_vggt(ggml_context* ctx, ggml_tensor* last) {
        const int D2 = 2 * C;
        ggml_tensor* pose_tokens = ggml_cont(ctx, ggml_view_3d(
            ctx, last, D2, 1, S, last->nb[1], last->nb[2], 0));
        pose_tokens = ggml_reshape_3d(ctx, pose_tokens, D2, S, 1);
        pose_tokens = ln(ctx, pose_tokens, w("cam.token_norm.weight"),
                         w("cam.token_norm.bias"));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pose_tokens, "vg_cam_in");
        }
#endif
        ggml_tensor* pred = nullptr;
        for (int k = 0; k < 4; k++) {
            ggml_tensor* module_input;
            if (k == 0) {
                ggml_tensor* empty = ggml_repeat(
                    ctx, w("cam.empty_pose_tokens"),
                    ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 9, S, 1));
                module_input = lin(ctx, empty, w("cam.embed_pose.weight"),
                                   w("cam.embed_pose.bias"));
            } else {
                module_input = lin(ctx, pred, w("cam.embed_pose.weight"),
                                   w("cam.embed_pose.bias"));
            }
            // poseLN_modulation = Sequential(SiLU, Linear): the modulation
            // input passes through SiLU before the Linear (index 1)
            ggml_tensor* mod3 = lin(ctx, ggml_silu(ctx, module_input),
                                    w("cam.poseLN_modulation.1.weight"),
                                    w("cam.poseLN_modulation.1.bias"));
            // chunk(3) on ne[0]: each of shift/scale/gate is {D2, S}
            ggml_tensor* shift = ggml_cont(ctx, ggml_view_3d(
                ctx, mod3, D2, S, 1, mod3->nb[1], mod3->nb[2], 0));
            ggml_tensor* scale = ggml_cont(ctx, ggml_view_3d(
                ctx, mod3, D2, S, 1, mod3->nb[1], mod3->nb[2], D2 * sizeof(float)));
            ggml_tensor* gate = ggml_cont(ctx, ggml_view_3d(
                ctx, mod3, D2, S, 1, mod3->nb[1], mod3->nb[2],
                2 * D2 * sizeof(float)));
            // adaln_norm: parameter-free LayerNorm eps 1e-6; modulate:
            // x * (1 + scale) + shift (in_one {1,1,1,1} broadcasts)
            ggml_tensor* nrm = ggml_norm(ctx, pose_tokens, 1e-6f);
            nrm = ggml_add(ctx, ggml_mul(ctx, nrm,
                                         ggml_add(ctx, scale, in_one)),
                           shift);
            ggml_tensor* modulated = ggml_add(
                ctx, ggml_mul(ctx, gate, nrm), pose_tokens);
            ggml_tensor* h = modulated;
            for (int b = 0; b < 4; b++) {
                h = block_v(ctx, h, "cam.trunk." + std::to_string(b), D2,
                            false, nullptr, nullptr, S, 1);
            }
            h = ln(ctx, h, w("cam.trunk_norm.weight"),
                   w("cam.trunk_norm.bias"));
            ggml_tensor* delta = lin(ctx, h, w("cam.pose_branch.fc1.weight"),
                                     w("cam.pose_branch.fc1.bias"));
            delta = ggml_gelu_erf(ctx, delta);
            delta = lin(ctx, delta, w("cam.pose_branch.fc2.weight"),
                        w("cam.pose_branch.fc2.bias"));
            pred = (k == 0) ? delta : ggml_add(ctx, pred, delta);
        }
        // activate: T linear, quat linear, fov relu (VGGT has no +0.01 clamp)
        ggml_tensor* tq = ggml_cont(ctx, ggml_view_2d(ctx, pred, 7, S,
                                                      pred->nb[1], 0));
        ggml_tensor* fov = ggml_cont(ctx, ggml_view_2d(ctx, pred, 2, S,
                                                       pred->nb[1], 7 * sizeof(float)));
        return ggml_concat(ctx, tq, ggml_relu(ctx, fov), 0);
    }

    // Classic DPT head (depth: output_dim 2, activation exp; point:
    // output_dim 4, activation inv_log). Returns the raw activated outputs
    // {W, H, (dim-1), S} and {W, H, 1, S} confidence.
    void dpt_vggt(ggml_context* ctx, const std::vector<ggml_tensor*>& inter,
                  const std::string& prefix, int output_dim,
                  ggml_tensor** out_main, ggml_tensor** out_conf) {
        const int D2 = 2 * C;
        ggml_tensor* taps[4];
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x = ggml_cont(ctx, ggml_view_3d(
                ctx, inter[i], D2, P, S, inter[i]->nb[1], inter[i]->nb[2],
                (size_t)Ncr * D2 * sizeof(float)));
            x = ln(ctx, x, w((prefix + ".norm.weight").c_str()),
                   w((prefix + ".norm.bias").c_str()));
            // tokens are row-major over the (Hp, Wp) grid; the conv input
            // needs ne {Wp, Hp, D2, S} (permute: old axis 0 -> new 2, etc.)
            x = ggml_reshape_4d(ctx, x, D2, Wp, Hp, S);
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
            x = conv1x1(ctx, prefix + ".projects." + std::to_string(i), x);
            x = ggml_add(ctx, x, uv_tap[i]);
            const std::string rl = prefix + ".resize_layers." + std::to_string(i);
            if (i == 0) {
                x = ggml_add(ctx, ggml_conv_transpose_2d_p0(
                                      ctx, w((rl + ".weight").c_str()), x, 4),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 1) {
                x = ggml_add(ctx, ggml_conv_transpose_2d_p0(
                                      ctx, w((rl + ".weight").c_str()), x, 2),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = conv_2d_f32(ctx, w((rl + ".weight").c_str()), x, 2, 2, 1, 1, 1, 1);
                x = ggml_add(ctx, x, bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            }  // i == 2: Identity
            taps[i] = x;
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && prefix == "dp") {
                dump_node(x, "vg_dp_tap" + std::to_string(i));
            }
#endif
        }
        ggml_tensor* rn[4];
        for (int i = 0; i < 4; i++) {
            rn[i] = conv3x3(ctx, prefix + ".scratch.layer" +
                                     std::to_string(i + 1) + "_rn",
                            taps[i], false);
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") {
            for (int i = 0; i < 4; i++) {
                dump_node(rn[i], "vg_dp_rn_in" + std::to_string(i + 1));
            }
        }
#endif
        // refinenet chain: 4 (upsampled to tap2 size) -> 3 (tap1) -> 2 (tap0)
        // -> 1 (2x upsample, see below)
        ggml_tensor* o = refinenet(ctx, prefix + ".scratch.refinenet4", rn[3],
                                   nullptr, rn[2]->ne[0], rn[2]->ne[1],
                                   prefix == "dp" ? "vg_dp_ref4" : nullptr,
                                   true);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref4");
#endif
        o = refinenet(ctx, prefix + ".scratch.refinenet3", o, rn[2],
                      rn[1]->ne[0], rn[1]->ne[1], nullptr, true);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref3");
#endif
        o = refinenet(ctx, prefix + ".scratch.refinenet2", o, rn[1],
                      rn[0]->ne[0], rn[0]->ne[1], nullptr, true);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref2");
#endif
        // The official head calls refinenet1 WITHOUT a size argument, and
        // FeatureFusionBlock then defaults to scale_factor=2 (bilinear,
        // align_corners=True) — NOT a no-op: the fused map must reach 2x the
        // finest tap grid (296 for 518 input) before the full-res
        // interpolate. (vggt-omega passes size= explicitly, so the shared
        // refinenet() no-ops there — same helper, different call convention.)
        o = refinenet(ctx, prefix + ".scratch.refinenet1", o, rn[0],
                      2 * rn[0]->ne[0], 2 * rn[0]->ne[1], nullptr, true);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref1");
#endif
        o = conv3x3(ctx, prefix + ".scratch.output_conv1", o, true);  // 256->128
        // upsample to the full image resolution and add the pos embed
        o = ggml_interpolate(ctx, o, Wp * m->meta.patch_size,
                             Hp * m->meta.patch_size, o->ne[2], o->ne[3],
                             GGML_SCALE_MODE_BILINEAR |
                                 GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = ggml_add(ctx, o, uv_fused);
        o = conv3x3(ctx, prefix + ".scratch.output_conv2.0", o, true);  // 128->32
        o = ggml_relu(ctx, o);
        o = conv1x1(ctx, prefix + ".scratch.output_conv2.2", o);        // 32->dim
        // split channels: main = [0, output_dim-1), conf = last channel.
        // o is {W, H, output_dim, S} (conv layout, channels on ne[2]); the
        // view strides are the DIM-1/2/3 strides, so h steps by o->nb[1],
        // the (size-1) channel dim by o->nb[2], frames by o->nb[3].
        ggml_tensor* main_c = ggml_cont(ctx, ggml_view_4d(
            ctx, o, o->ne[0], o->ne[1], output_dim - 1, o->ne[3],
            o->nb[1], o->nb[2], o->nb[3], 0));
        ggml_tensor* conf_c = ggml_cont(ctx, ggml_view_4d(
            ctx, o, o->ne[0], o->ne[1], 1, o->ne[3],
            o->nb[1], o->nb[2], o->nb[3],
            (output_dim - 1) * o->nb[2]));
        *out_main = main_c;
        *out_conf = conf_c;
    }

    bool build_graph() override {
        prepare_host_inputs_vggt();
        const size_t kNodes = 45000;  // backbone + agg + camera + two DPT heads
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_vggt();
    }

    // Host-side tables: formula rope rows, DINOv2 pos-embed rows, DPT uv
    // embeddings. The pos-embed rows support any resolution via the official
    // interpolate_pos_encoding (antialias bicubic at 518 identity).

    // Pillow-style cubic kernel (A=-0.5). torch's ANTIALIAS bicubic
    // evaluates THIS kernel at distance/scale — not the A=-0.75 Keys kernel
    // used by the non-antialias path (verified against F.interpolate on the
    // real pos-embed to 2e-7, CPU and CUDA consistent).
    static float cubic_w_aa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.5f * at - 2.5f) * at * at + 1.0f;
        if (at < 2.0f) return ((2.5f - 0.5f * at) * at - 4.0f) * at + 2.0f;
        return 0.0f;
    }

    // Keys cubic kernel (A=-0.75): torch's NON-antialias bicubic (cubic
    // convolution). Fixed 4-tap support regardless of the scale, tap indices
    // clamped (replicate borders), and NO renormalization — verified against
    // F.interpolate(antialias=False) on the real pi3 pos-embed to 2.4e-7 at
    // both down- and up-scaled non-square targets.
    static float cubic_w_nonaa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.25f * at - 2.25f) * at * at + 1.0f;
        if (at < 2.0f)
            return ((-0.75f * at + 3.75f) * at - 6.0f) * at + 3.0f;
        return 0.0f;
    }

    // DINOv2 interpolate_pos_encoding (official vision_transformer.py).
    // antialias=true / offset=0 (default): the VGGT aggregator's settings.
    // antialias=false / offset=0.1: the pi3 + mapanything encoder defaults
    // (both DINOv2 copies keep the torch-hub defaults).
    // NOTE: the official code reads "B, nc, w, h = x.shape" on a (B,C,H,W)
    // tensor, so its w/h names are swapped; the net effect is the NATURAL
    // alignment: the (M,M) patch grid is resized to (Hp, Wp) (h axis -> Hp,
    // w axis -> Wp), and row 1 + h*Wp + w is added to patch token (h, w).
    // Verified numerically against the executed model (implied-pos match
    // 0.0) at 392x518.
    bool build_pos_embed_rows(std::vector<float>& pe_rows, bool antialias = true,
                              float offset = 0.0f) {
        const HostTensor& pe = m->tensors.at("bb.pos_embed");
        const int64_t Psrc = pe.ne[1] - 1;  // stored patch rows (1369)
        const int M = (int)std::lround(std::sqrt((double)Psrc));
        if (M * M != Psrc) {
            log_error("pos_embed patch rows %lld are not a square grid",
                      (long long)Psrc);
            return false;
        }
        const size_t nsrc = (size_t)(1 + Psrc) * C;
        std::vector<float> pef(nsrc);
        if (pe.type == GGML_TYPE_F32) {
            std::memcpy(pef.data(), pe.data.data(), nsrc * sizeof(float));
        } else if (pe.type == GGML_TYPE_F16) {
            for (size_t i = 0; i < nsrc; i++) {
                ggml_fp16_t h16;
                std::memcpy(&h16, pe.data.data() + i * 2, 2);
                pef[i] = ggml_fp16_to_fp32(h16);
            }
        } else {
            log_error("unsupported pos_embed type %d", (int)pe.type);
            return false;
        }
        pe_rows.assign((size_t)(1 + P) * C, 0.0f);
        // cls row is carried over unchanged
        std::copy(pef.begin(), pef.begin() + C, pe_rows.begin());
        if (P == Psrc) {
            // identity at the trained square grid (official early return)
            std::copy(pef.begin() + C, pef.end(), pe_rows.begin() + C);
            return true;
        }
        const int Ho = Hp, Wo = Wp;  // h axis -> Hp rows, w axis -> Wp cols
        if (!antialias) {
            // torch non-antialias bicubic with the interpolate_offset
            // kludge: the scale_factor path makes rheight = 1/scales_h =
            // M / (Ho + offset) (the offset only shifts the sampling grid,
            // the output size stays floor(M * scales_h) = Ho); the source
            // index max(src, 0) clamp does NOT apply to cubic (negative
            // indices are floored and the TAP indices are clamped instead,
            // replicate); weights are NOT renormalized.
            const float shy = (float)M / (Ho + offset);
            const float shx = (float)M / (Wo + offset);
            for (int a = 0; a < Ho; a++) {
                const float cy = shy * (a + 0.5f) - 0.5f;
                const int iy = (int)std::floor(cy);
                const float ty = cy - (float)iy;
                const float wy[4] = {cubic_w_nonaa(ty + 1.0f),
                                     cubic_w_nonaa(ty),
                                     cubic_w_nonaa(1.0f - ty),
                                     cubic_w_nonaa(2.0f - ty)};
                for (int b = 0; b < Wo; b++) {
                    const float cx = shx * (b + 0.5f) - 0.5f;
                    const int ix = (int)std::floor(cx);
                    const float tx = cx - (float)ix;
                    const float wx[4] = {cubic_w_nonaa(tx + 1.0f),
                                         cubic_w_nonaa(tx),
                                         cubic_w_nonaa(1.0f - tx),
                                         cubic_w_nonaa(2.0f - tx)};
                    // row 1 + h*Wp + w aligns with patch token (h, w)
                    float* dst = &pe_rows[(size_t)(1 + (a * Wo + b)) * C];
                    for (int i = 0; i < 4; i++) {
                        const float wv = wy[i];
                        if (wv == 0.0f) continue;
                        const int sy = std::min(std::max(iy - 1 + i, 0), M - 1);
                        for (int j = 0; j < 4; j++) {
                            const float wgt = wv * wx[j];
                            if (wgt == 0.0f) continue;
                            const int sx =
                                std::min(std::max(ix - 1 + j, 0), M - 1);
                            const float* src_row =
                                &pef[(size_t)(1 + sy * M + sx) * C];
                            for (int c = 0; c < C; c++)
                                dst[c] += wgt * src_row[c];
                        }
                    }
                }
            }
            return true;
        }
        const float sh = (float)M / Ho, sw = (float)M / Wo;
        std::vector<float> wy, wx;
        for (int a = 0; a < Ho; a++) {
            const float cy = sh * (a + 0.5f) - 0.5f;
            const float supy = sh > 1.0f ? 2.0f * sh : 2.0f;
            const int sy0 = std::max(0, (int)std::ceil(cy - supy));
            const int sy1 = std::min(M - 1, (int)std::floor(cy + supy));
            const float invy = sh > 1.0f ? 1.0f / sh : 1.0f;
            wy.assign(sy1 - sy0 + 1, 0.0f);
            for (int sy = sy0; sy <= sy1; sy++)
                wy[sy - sy0] = cubic_w_aa((float)(sy - cy) * invy);
            for (int b = 0; b < Wo; b++) {
                const float cx = sw * (b + 0.5f) - 0.5f;
                const float supx = sw > 1.0f ? 2.0f * sw : 2.0f;
                const int sx0 = std::max(0, (int)std::ceil(cx - supx));
                const int sx1 = std::min(M - 1, (int)std::floor(cx + supx));
                const float invx = sw > 1.0f ? 1.0f / sw : 1.0f;
                wx.assign(sx1 - sx0 + 1, 0.0f);
                for (int sx = sx0; sx <= sx1; sx++)
                    wx[sx - sx0] = cubic_w_aa((float)(sx - cx) * invx);
                float wy_sum = 0.0f, wx_sum = 0.0f;
                for (float v : wy) wy_sum += v;
                for (float v : wx) wx_sum += v;
                const float wsum = wy_sum * wx_sum;  // joint 2D normalization
                // row 1 + h*Wp + w aligns with patch token (h, w)
                float* dst = &pe_rows[(size_t)(1 + (a * Wo + b)) * C];
                for (int sy = sy0; sy <= sy1; sy++) {
                    const float wv = wy[sy - sy0];
                    for (int sx = sx0; sx <= sx1; sx++) {
                        const float w = wv * wx[sx - sx0];
                        if (w == 0.0f) continue;
                        const float* src_row = &pef[(size_t)(1 + sy * M + sx) * C];
                        for (int c = 0; c < C; c++) dst[c] += w * src_row[c];
                    }
                }
                for (int c = 0; c < C; c++) dst[c] /= wsum;
            }
        }
        return true;
    }

    bool prepare_host_inputs_vggt(bool pe_antialias = true,
                                  float pe_offset = 0.0f) {
        build_rope_rows_vggt();
        build_uv_tables_vggt();
        // pos-embed rows: row 0 = cls, rows 1..P = the (Hp, Wp) grid via the
        // official interpolation (identity at 518x518); registers carry no
        // positional embedding and get zero rows in the tensor (they are
        // inserted AFTER the pos-embed add in the graph).
        if (!build_pos_embed_rows(host_pos_embed, pe_antialias, pe_offset))
            return false;
        return true;
    }

    bool build_stage1_vggt() {
        log_info("vggt: creating graph inputs");
        // Static inputs get their OWN backend buffer, not the gallocr compute
        // pool: the pool recycles memory across ops and a stray out-of-range
        // write from a later op clobbered a static table that the NEXT
        // run() would read (measured: in_cos_v drifted 47.8 after one
        // compute). ggml_gallocr skips tensors that already carry a buffer,
        // so pre-allocating them here removes them from the pool.
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // ---- graph inputs (in_images is the only per-run input) ----
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        in_one = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_one);
        for (int i = 0; i < 4; i++) {
            uv_tap[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp, Hp,
                                           kTapChV[i], 1);
            ggml_set_input(uv_tap[i]);
        }
        uv_fused = ggml_new_tensor_4d(ictx, GGML_TYPE_F32,
                                      Wp * m->meta.patch_size,
                                      Hp * m->meta.patch_size, 128, 1);
        ggml_set_input(uv_fused);

        // ---- backbone (DINOv2) -> patch tokens ----
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        out_patches = backbone_vggt(gctx, img);
        ggml_set_output(out_patches);

        // ---- aggregator + camera/depth/point heads in ONE graph ----
        std::vector<ggml_tensor*> inter;
        aggregator_vggt(gctx, out_patches, inter);
        if (inter.size() != 4) {
            log_error("expected 4 cached layers, got %zu", inter.size());
            return false;
        }
        for (int i = 0; i < 4; i++) {
#ifdef MAPGGML_ENABLE_DUMP
            ggml_set_output(inter[i]);
            if (MAP_DUMP_ACTIVE()) {
                dump_node(inter[i], "vg_inter" +
                              std::to_string(m->meta.cached_layer_idx[i]));
            }
#endif
            inter_nodes.push_back(inter[i]);
        }
        out_last = inter.back();
#ifdef MAPGGML_ENABLE_DUMP
        ggml_set_output(out_last);
#endif
        out_pose = camera_head_vggt(gctx, inter[3]);
        ggml_tensor *pts = nullptr, *ptsc = nullptr;
        dpt_vggt(gctx, inter, "dp", 2, &out_depth, &out_depthc);
        dpt_vggt(gctx, inter, "pt", 4, &pts, &ptsc);
        // activations: depth = exp(raw), conf = 1 + exp(raw); points =
        // sign(y)*(expm1(|y|)), conf = 1 + exp(raw)
        out_depth = ggml_exp(gctx, out_depth);
        out_depthc = ggml_add(gctx, ggml_exp(gctx, out_depthc), in_one);
        out_pts = ggml_mul(gctx, ggml_sgn(gctx, pts),
                           ggml_expm1(gctx, ggml_abs(gctx, pts)));
        out_ptsc = ggml_add(gctx, ggml_exp(gctx, ptsc), in_one);
        ggml_set_output(out_pose);
        ggml_set_output(out_depth);
        ggml_set_output(out_depthc);
        ggml_set_output(out_pts);
        ggml_set_output(out_ptsc);

        const size_t kNodesV = 45000;  // matches the build_graph() budget
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
#ifdef MAPGGML_ENABLE_DUMP
        if (dbg_all_tok) ggml_build_forward_expand(graph, dbg_all_tok);
#endif
        ggml_build_forward_expand(graph, out_patches);
        for (int i = 0; i < 4; i++)
            ggml_build_forward_expand(graph, inter_nodes[i]);
        ggml_build_forward_expand(graph, out_last);
        ggml_build_forward_expand(graph, out_pose);
        ggml_build_forward_expand(graph, out_depth);
        ggml_build_forward_expand(graph, out_depthc);
        ggml_build_forward_expand(graph, out_pts);
        ggml_build_forward_expand(graph, out_ptsc);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("vggt: graph allocation failed");
            return false;
        }
        log_info("vggt: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        const float one = 1.0f;
        ggml_backend_tensor_set(in_one, &one, 0, sizeof(float));
        for (int i = 0; i < 4; i++) {
            ggml_backend_tensor_set(uv_tap[i], host_uv_tap[i].data(), 0,
                                    host_uv_tap[i].size() * sizeof(float));
        }
        ggml_backend_tensor_set(uv_fused, host_uv_fused.data(), 0,
                                host_uv_fused.size() * sizeof(float));
        log_info("graph built: %d nodes (vggt: backbone+aggregator+3 heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        ggml_backend_graph_compute(be.handle, graph);
        const auto t2 = now();
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
        for (size_t i = 0; i < dbg_nodes_late.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes_late[i]));
            ggml_backend_tensor_get(dbg_nodes_late[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names_late[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
        if (dbg_all_tok) {
            std::vector<float> tmp(ggml_nelements(dbg_all_tok));
            ggml_backend_tensor_get(dbg_all_tok, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen((std::string(MAP_DUMP_DIR()) + "/vg_all_tokens.bin").c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
#endif
        out.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(out_pose, out.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            // dense outputs live at the PATCH-ALIGNED resolution
            // (Hp*ps, Wp*ps), not the input resolution
            const int Ho = Hp * m->meta.patch_size;
            const int Wo = Wp * m->meta.patch_size;
            out.out_h = Ho;
            out.out_w = Wo;
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < Ho; h++) {
                    for (int w = 0; w < Wo; w++) {
                        const size_t src = (size_t)w + (size_t)Wo * h +
                                           (size_t)Wo * Ho * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * Ho + h) * Wo + w) * ch + c] =
                                tmp[src + (size_t)Wo * Ho * c];
                        }
                    }
                }
            }
        };
        fetch_perm(out_depth, 1, out.depth);
        fetch_perm(out_depthc, 1, out.depth_conf);
        fetch_perm(out_pts, 3, out.world_points);
        fetch_perm(out_ptsc, 1, out.world_points_conf);
        return true;
    }
};

// -----------------------------------------------------------------
// The Pi3 builder (yyfz233/Pi3, general.architecture="pi3").
// Reuses the VGGT builder's DINOv2 encoder path (backbone_vggt: identical
// architecture — cls + 4 registers + patches, no rope, no qk-norm, eps
// 1e-6, LayerScale) and its rope machinery (rope100, (y+1, x+1) patches,
// 0 for specials). Differences, grounded in the official sources:
//   * no camera token: 5 register tokens are prepended at the DECODER
//     entry (dec.reg_token); the 36 decoder blocks alternate per-frame
//     (even) and global (odd) attention, all with qk-norm + LayerScale;
//   * three parallel TransformerDecoder heads (project + 5 blocks, no
//     qk-norm, no LayerScale) reading the concat of the LAST TWO decoder
//     outputs: local points (LinearPts3d: linear + pixel-shuffle 14,
//     z = exp(z), local = [xy*z, z]), conf (raw logits; sigmoid gives
//     probabilities), camera (fc_t/fc_rot; the host does the marepo-style
//     SVD orthogonalization and the global-point unprojection);
//   * ImageNet mean/std normalization (buffers, applied first).
static void pi3_svd_pose(const float* raw12, float* pose16) {
    // marepo svd_orthogonalize: rows of the 3x3 are L2-normalized,
    // transposed, SVD'd; R = V diag(1, 1, det(V U^T)) U^T.
    // The SVD uses one-sided (Hestenes) Jacobi on the columns of A = m_t:
    // numerically robust and matches torch.svd to fp precision.
    double a[3][3];  // A = m_t: a[r][c], rows r = 0..2
    for (int i = 0; i < 3; i++) {
        double n = 0.0;
        for (int j = 0; j < 3; j++)
            n += (double)raw12[3 + i * 3 + j] * raw12[3 + i * 3 + j];
        n = std::sqrt(n);
        for (int j = 0; j < 3; j++) a[j][i] = raw12[3 + i * 3 + j] / n;
    }
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 3; p++) {
            for (int q = p + 1; q < 3; q++) {
                const double ap = a[0][p] * a[0][p] + a[1][p] * a[1][p] +
                                  a[2][p] * a[2][p];
                const double aq = a[0][q] * a[0][q] + a[1][q] * a[1][q] +
                                  a[2][q] * a[2][q];
                const double alpha = a[0][p] * a[0][q] + a[1][p] * a[1][q] +
                                     a[2][p] * a[2][q];
                if (ap == 0.0 || aq == 0.0) continue;
                off = std::max(off,
                               std::fabs(alpha) / std::sqrt(ap * aq));
                if (std::fabs(alpha) <= 1e-15 * std::sqrt(ap * aq)) continue;
                const double zeta = (aq - ap) / (2.0 * alpha);
                const double t =
                    (zeta >= 0 ? 1.0 : -1.0) /
                    (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = c * t;
                for (int i = 0; i < 3; i++) {
                    const double acp = a[i][p], acq = a[i][q];
                    a[i][p] = c * acp - sn * acq;
                    a[i][q] = sn * acp + c * acq;
                    const double vp = v[i][p], vq = v[i][q];
                    v[i][p] = c * vp - sn * vq;
                    v[i][q] = sn * vp + c * vq;
                }
            }
        }
        if (off < 1e-14) break;
    }
    // sigma = column norms of a; sort descending (v columns follow)
    double sig[3];
    for (int j = 0; j < 3; j++)
        sig[j] = std::sqrt(a[0][j] * a[0][j] + a[1][j] * a[1][j] +
                           a[2][j] * a[2][j]);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            if (sig[j] > sig[i]) {
                std::swap(sig[i], sig[j]);
                for (int k = 0; k < 3; k++) std::swap(a[k][i], a[k][j]);
                for (int k = 0; k < 3; k++) std::swap(v[k][i], v[k][j]);
            }
    // U = (A V) Sigma^-1: after the sweeps the rotated a already IS A*V,
    // so u is just the normalized columns of a (no extra V factor).
    double u[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            u[i][j] = a[i][j] / std::max(sig[j], 1e-30);
    // M = V U^T; det via cofactors
    auto mm = [&](int i, int j) {
        double s2 = 0.0;
        for (int k = 0; k < 3; k++) s2 += v[k][i] * u[j][k];
        return s2;
    };
    const double det = mm(0, 0) * (mm(1, 1) * mm(2, 2) - mm(1, 2) * mm(2, 1)) -
                       mm(0, 1) * (mm(1, 0) * mm(2, 2) - mm(1, 2) * mm(2, 0)) +
                       mm(0, 2) * (mm(1, 0) * mm(2, 1) - mm(1, 1) * mm(2, 0));
    // R = V' U^T with the det-corrected last column of V:
    // R[i][j] = sum_k V'[i][k] * U[j][k]
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s2 = 0.0;
            for (int k = 0; k < 3; k++) {
                const double vik = v[i][k] * (k == 2 ? det : 1.0);
                s2 += vik * u[j][k];
            }
            pose16[i * 4 + j] = (float)s2;
        }
    pose16[0 * 4 + 3] = raw12[0];
    pose16[1 * 4 + 3] = raw12[1];
    pose16[2 * 4 + 3] = raw12[2];
    pose16[3 * 4 + 0] = pose16[3 * 4 + 1] = pose16[3 * 4 + 2] = 0.0f;
    pose16[3 * 4 + 3] = 1.0f;
}

// -----------------------------------------------------------------
// The Pi3 builder (yyfz233/Pi3, general.architecture="pi3").
// Reuses the VGGT builder's DINOv2 encoder path (backbone_vggt: identical
// architecture — cls + 4 registers + patches, no rope, no qk-norm, eps
// 1e-6, LayerScale) and its rope machinery (rope100, (y+1, x+1) patches,
// 0 for specials). Differences, grounded in the official sources:
//   * no camera token: 5 register tokens are prepended at the DECODER
//     entry (dec.reg_token); the 36 decoder blocks alternate per-frame
//     (even) and global (odd) attention, all with qk-norm + LayerScale;
//   * three parallel TransformerDecoder heads (project + 5 blocks, no
//     qk-norm, no LayerScale) reading the concat of the LAST TWO decoder
//     outputs: local points (LinearPts3d: linear + pixel-shuffle 14,
//     z = exp(z), local = [xy*z, z]), conf (raw logits; sigmoid gives
//     probabilities), camera (fc_t/fc_rot; the host does the marepo-style
//     SVD orthogonalization and the global-point unprojection);
//   * ImageNet mean/std normalization (buffers, applied first).
static void pi3_svd_pose(const float* raw12, float* pose16);
struct VGGTRuntime::Pi3Impl : VGGTRuntime::VGGTImpl {
    ggml_tensor* out_local = nullptr;    // {W, H, 3, S} local point map
    ggml_tensor* out_confp = nullptr;    // {W, H, 1, S} raw conf logits
    ggml_tensor* out_pose_raw = nullptr; // {12, 1, S} fc_t | fc_rot

    // TransformerDecoder: Linear project + head_depth BlockRope + Linear out.
    // Per-frame layout ({D, N, S}, T = N, B = S).
    ggml_tensor* transformer_decoder(ggml_context* ctx, ggml_tensor* x,
                                     const std::string& p, int out_dim) const {
        x = lin(ctx, x, w((p + ".projects.weight").c_str()),
                w((p + ".projects.bias").c_str()));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_" + p + "_proj");
#endif
        for (int i = 0; i < m->meta.head_depth; i++) {
            x = block_v(ctx, x, p + ".blocks." + std::to_string(i),
                        m->meta.embed_dim, false, in_cos_v, in_sin_v,
                        Nagg, S, kEpsLN, false);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && p == "pdec" && i == 0)
                dump_node(x, "vg_pdec_blk0");
            if (MAP_DUMP_ACTIVE() && p == "pdec" && i == 4)
                dump_node(x, "vg_pdec_blk4");
#endif
        }
        return lin(ctx, x, w((p + ".linear_out.weight").c_str()),
                   w((p + ".linear_out.bias").c_str()));
    }

    // LinearPts3d: slice the patch tokens (skip the 5 registers), linear
    // proj, pixel-shuffle 14. x {D, N, S} -> {W, H, output_dim, S}.
    ggml_tensor* linear_pts3d(ggml_context* ctx, ggml_tensor* x,
                              const std::string& p, int output_dim) const {
        const int D = m->meta.embed_dim;
        // slice the 5 DECODER register tokens (Ncr = 1 + encoder regs = 5,
        // which equals the decoder register count for this architecture)
        x = ggml_cont(gctx, ggml_view_3d(
            gctx, x, D, P, S, x->nb[1], x->nb[2],
            (size_t)Ncr * D * sizeof(float)));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3)
            dump_node(x, "vg_pts3d_view");
#endif
        x = lin(ctx, x, w((p + ".proj.weight").c_str()),
                w((p + ".proj.bias").c_str()));               // {od*196, P, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3)
            dump_node(x, "vg_pts3d_lin");
#endif
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)); // {P, od*196, S}
        // p = h*Wp + w is the fastest axis, so the reshape splits it as
        // (w, h) — matching torch's view(B, od*196, Hp, Wp) before the
        // shuffle (channel slowest per pixel).
        x = ggml_reshape_4d(ctx, x, Wp, Hp, output_dim * 196, S);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3)
            dump_node(x, "vg_pts3d_reshaped");
#endif
        // pixel_shuffle handles a single output channel (c2 == r*r); split
        // the od output channels and shuffle each independently. x is
        // {Wp, Hp, od*196, S}, so the {Wp, Hp, 196, S} view takes the
        // (nb1, nb2, nb3) stride slots from x's nb[1..3] (ne[0] strides are
        // always 4B and ne[2] steps one pixel-block).
        ggml_tensor* out = nullptr;
        for (int ch = 0; ch < output_dim; ch++) {
            ggml_tensor* g = ggml_view_4d(ctx, x, Wp, Hp, 196, S,
                                          x->nb[1], x->nb[2], x->nb[3],
                                          ch * 196 * x->nb[2]);
            g = pixel_shuffle(ctx, ggml_cont(ctx, g), 14);     // {W, H, 1, S}
            out = (ch == 0) ? g : ggml_concat(ctx, out, g, 2);
        }
        return out;                                            // {W, H, od, S}
    }

    // CameraHead: 2 ResConvBlocks (linear relu x3 + skip), spatial average
    // pool, 2-layer MLP, then the raw fc_t (3) | fc_rot (9) stack. The
    // official call site slices the register tokens off BEFORE the head, so
    // the average pool covers the patch grid only.
    ggml_tensor* camera_head_pi3(ggml_context* ctx, ggml_tensor* x) {
        x = ggml_cont(gctx, ggml_view_3d(
            gctx, x, x->ne[0], P, S, x->nb[1], x->nb[2],
            (size_t)Ncr * x->ne[0] * sizeof(float)));
        for (int i = 0; i < 2; i++) {
            const std::string p =
                "mhead.res_conv." + std::to_string(i) + ".res_conv";
            ggml_tensor* res = x;
            ggml_tensor* a = ggml_relu(
                ctx, lin(ctx, x, w((p + "1.weight").c_str()),
                         w((p + "1.bias").c_str())));
            a = ggml_relu(ctx, lin(ctx, a, w((p + "2.weight").c_str()),
                                   w((p + "2.bias").c_str())));
            a = ggml_relu(ctx, lin(ctx, a, w((p + "3.weight").c_str()),
                                   w((p + "3.bias").c_str())));
            x = ggml_add(ctx, res, a);
        }
        // AdaptiveAvgPool2d(1) over the (Hp, Wp) grid. {512, N, S} already
        // has n = h*Wp + w as the fastest axis, so the reshape splits it
        // as (w, h); the pool needs (w, h) on ne0/ne1 -> permute.
        x = ggml_reshape_4d(ctx, x, 512, Wp, Hp, S);
        // ggml permute axes = DESTINATION positions: old0 (512) -> ne2,
        // old1 (Wp) -> ne0, old2 (Hp) -> ne1
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3)); // {Wp, Hp, 512, S}
        x = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f, 0.0f);
        x = ggml_reshape_3d(ctx, x, 512, 1, S);
        x = ggml_relu(ctx, lin(ctx, x, w("mhead.more_mlps.0.weight"),
                               w("mhead.more_mlps.0.bias")));
        x = ggml_relu(ctx, lin(ctx, x, w("mhead.more_mlps.2.weight"),
                               w("mhead.more_mlps.2.bias")));
        ggml_tensor* t = lin(ctx, x, w("mhead.fc_t.weight"),
                             w("mhead.fc_t.bias"));            // {3, 1, S}
        ggml_tensor* r = lin(ctx, x, w("mhead.fc_rot.weight"),
                             w("mhead.fc_rot.bias"));          // {9, 1, S}
        return ggml_concat(ctx, t, r, 0);                      // {12, 1, S}
    }

    bool build_graph() override {
        // rope rows (y+1, x+1) reused verbatim; pi3's DINOv2 keeps the
        // torch-hub interpolation defaults (antialias=false, offset=0.1)
        prepare_host_inputs_vggt(false, 0.1f);
        const size_t kNodes = 60000;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_pi3();
    }

    bool build_stage1_pi3() {
        log_info("pi3: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        // (no in_one: pi3's conf head outputs raw logits, nothing adds 1)

        // ---- encoder (DINOv2, reused from the VGGT builder) ----
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        out_patches = backbone_vggt(gctx, img);   // {C, P, S}
        ggml_set_output(out_patches);

        // ---- decoder entry: [reg(5) | patches] ----
        ggml_tensor* reg = w("dec.reg_token");    // {C, 5, 1, 1}
        ggml_tensor* reg_all = ggml_repeat(
            gctx, ggml_view_3d(gctx, reg, C, 5, 1, reg->nb[1], reg->nb[2], 0),
            ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, 5, S));
        ggml_tensor* tokens = ggml_concat(gctx, reg_all, out_patches, 1);

        // ---- 36 alternating blocks (even per-frame, odd global) ----
        ggml_tensor* h_penult = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* x;
            int T, B;
            if (i % 2 == 0) {
                x = tokens;
                T = Nagg;
                B = S;
            } else {
                x = ggml_reshape_3d(gctx, tokens, C, Nagg * S, 1);
                T = Nagg * S;
                B = 1;
            }
            x = block_v(gctx, x, "dec." + std::to_string(i), C, true,
                        in_cos_v, in_sin_v, T, B);
            if (i % 2 == 1) x = ggml_reshape_3d(gctx, x, C, Nagg, S);
            tokens = x;
            if (i == m->meta.aa_depth - 2) h_penult = tokens;
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 4)
                dump_node(tokens, ("vg_dec" + std::to_string(i)).c_str());
#endif
        }
        ggml_tensor* hidden2 = ggml_concat(gctx, h_penult, tokens, 0);
        ggml_set_output(hidden2);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(hidden2, "vg_hidden2");
#endif

        // ---- three parallel heads ----
        ggml_tensor* pt = transformer_decoder(gctx, hidden2, "pdec", 1024);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pt, "vg_pdec_out");
            dump_node(pt, "vg_pdec_out2");
        }
#endif
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pt, "vg_pdec_out");
            dump_node(pt, "vg_pdec_out2");
        }
#endif
        ggml_tensor* local_raw = linear_pts3d(gctx, pt, "phead", 3);
        // z = exp(z); local_points = [x*z, y*z, z]. local_raw is
        // {W, H, 3, S}; the {W, H, 1, S} channel views take their stride
        // slots from nb[1..3] (nb[0] is the 4B inner stride).
        ggml_tensor* zc = ggml_cont(gctx, ggml_view_4d(
            gctx, local_raw, local_raw->ne[0], local_raw->ne[1], 1, S,
            local_raw->nb[1], local_raw->nb[2], local_raw->nb[3],
            2 * local_raw->nb[2]));
        zc = ggml_exp(gctx, zc);
        ggml_tensor* xc = ggml_cont(gctx, ggml_view_4d(
            gctx, local_raw, local_raw->ne[0], local_raw->ne[1], 1, S,
            local_raw->nb[1], local_raw->nb[2], local_raw->nb[3], 0));
        ggml_tensor* yc = ggml_cont(gctx, ggml_view_4d(
            gctx, local_raw, local_raw->ne[0], local_raw->ne[1], 1, S,
            local_raw->nb[1], local_raw->nb[2], local_raw->nb[3],
            local_raw->nb[2]));
        out_local = ggml_concat(gctx,
                                ggml_concat(gctx, ggml_mul(gctx, xc, zc),
                                            ggml_mul(gctx, yc, zc), 2),
                                zc, 2);                    // {W, H, 3, S}

        ggml_tensor* cf = transformer_decoder(gctx, hidden2, "cdec", 1024);
        out_confp = linear_pts3d(gctx, cf, "chead", 1);    // {W, H, 1, S}

        ggml_tensor* cm = transformer_decoder(gctx, hidden2, "mdec", 512);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(cm, "pi3x_mdec_out");
#endif
        out_pose_raw = camera_head_pi3(gctx, cm);          // {12, 1, S}

        ggml_set_output(out_local);
        ggml_set_output(out_confp);
        ggml_set_output(out_pose_raw);

        const size_t kNodesV = 60000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_patches);
        ggml_build_forward_expand(graph, hidden2);
        ggml_build_forward_expand(graph, out_local);
        ggml_build_forward_expand(graph, out_confp);
        ggml_build_forward_expand(graph, out_pose_raw);
#ifdef MAPGGML_ENABLE_DUMP
        // keep the parity-dump tensors alive: without an expand the gallocr
        // treats them as reusable intermediates and the dumps read garbage
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("pi3: graph allocation failed");
            return false;
        }
log_info("pi3: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        log_info("graph built: %d nodes (pi3: encoder+decoder+3 heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        ggml_backend_graph_compute(be.handle, graph);
        const auto t2 = now();
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
#endif
        // dense outputs are patch-aligned (Wp*14, Hp*14)
        const int Wo = Wp * m->meta.patch_size;
        const int Ho = Hp * m->meta.patch_size;
        out.out_h = Ho;
        out.out_w = Wo;
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < Ho; h++) {
                    for (int w = 0; w < Wo; w++) {
                        const size_t src = (size_t)w + (size_t)Wo * h +
                                           (size_t)Wo * Ho * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * Ho + h) * Wo + w) * ch + c] =
                                tmp[src + (size_t)Wo * Ho * c];
                        }
                    }
                }
            }
        };
        fetch_perm(out_local, 3, out.local_points);
        fetch_perm(out_confp, 1, out.conf);

        // raw camera params -> host SVD orthogonalization + 4x4 poses
        out.pose_raw.resize((size_t)12 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)12 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            float pose16[16];
            pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
            for (int i = 0; i < 16; i++)
                out.camera_poses[(size_t)16 * s + i] = pose16[i];
        }
        // global points: camera_poses @ homogenize(local_points)
        out.world_points.assign((size_t)S * Ho * Wo * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int h = 0; h < Ho; h++) {
                for (int w = 0; w < Wo; w++) {
                    const size_t o = (((size_t)s * Ho + h) * Wo + w) * 3;
                    const float x = out.local_points[o];
                    const float y = out.local_points[o + 1];
                    const float z = out.local_points[o + 2];
                    for (int r = 0; r < 3; r++) {
                        out.world_points[o + r] =
                            R[r * 4 + 0] * x + R[r * 4 + 1] * y +
                            R[r * 4 + 2] * z + R[r * 4 + 3];
                    }
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_pi3(
    "pi3", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi3Impl());
    });

// -----------------------------------------------------------------
// The MapAnything builder (facebook/map-anything,
// general.architecture="mapanything"). Grounded in the official sources:
//   * encoder: DINOv2 ViT-G/14 (1536, 24 heads), FIRST 24 blocks, swiglu
//     FFN, LayerScale 1e-5, LN eps 1e-6, NO final norm (the model sets
//     norm_returned_features=false -> norm=Identity), registers=None ->
//     the CLS token (1 per view) becomes the per-view additional token;
//   * AAT: 16 SelfAttentionBlocks (swiglu, ls 1e-5, qk_norm=False, NO
//     rope), EVEN = global attention over [view-major tokens | scale
//     token], ODD = frame attention with the scale token REMOVED (it only
//     participates in global); reference view (idx 0) tokens (incl. cls)
//     get is_view_pe row 0 added (a deterministic sin/cos buffer);
//   * IFR at blocks 7/11 (post-block, through the final LN) + final LN:
//     DPT consumes [enc_final, IFR0, IFR1, final]; pose head consumes
//     final; scale head consumes the final scale-token feature;
//   * DPT: dust3r-style input_process (1x1 conv + ConvTranspose 4x/2x +
//     stride-2 conv + 3x3 rn), refinenet chain with a FIXED 2x bilinear
//     (align_corners) after every stage, regressor conv3x3 -> bilinear
//     resize to (W,H) -> conv3x3+relu+conv1x1 -> 6 channels
//     [raydirs(3) | depth(1) | conf(1) | mask(1)];
//   * activations: raydirs / ||v||.clip(1e-8) (unit sphere), depth = exp,
//     conf = 1 + exp (vmin=1), mask = sigmoid; pose head: proj 1x1 -> 2
//     ResConvBlocks (1x1, residual base = input) -> spatial avgpool ->
//     more_mlps -> fc_t(3) + fc_rot(4 quaternion, L2-normalized on host);
//     scale head: MLPHead(1536->196->196->196->1) -> exp (host).
struct VGGTRuntime::MapAnythingImpl final : VGGTRuntime::VGGTImpl {
    int Nv = 0;  // tokens per view = P + 1 (the cls register)

    ggml_tensor* out_rays = nullptr;     // {W, H, 3, S} raw (unit-sphere on host)
    ggml_tensor* out_dense = nullptr;    // {W, H, 3, S} [depth_log, conf_log, mask_log]
    ggml_tensor* out_pose_raw = nullptr; // {7, 1, S} t(3) | quat(4)
    ggml_tensor* out_scale_raw = nullptr;// {1, 1, 1}

    // DINOv2 encoder: [cls | patches] + pos_embed -> 24 swiglu blocks ->
    // (no final norm). Returns the full {C, 1+P, S} sequence.
    ggml_tensor* backbone_ma(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = conv_2d_f32(ctx, w("bb.patch_embed.proj.weight"), img,
                                      ps, ps, 0, 0, 1, 1);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls = ggml_repeat(ctx, w("bb.cls_token"),
                                       ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                                                          C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);  // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        const int Tbb = 1 + P;  // no encoder registers (unlike vggt's Nbb)
        for (int i = 0; i < m->meta.depth; i++) {
            pc = block_v(ctx, pc, "bb.blocks." + std::to_string(i), C,
                         false, nullptr, nullptr, Tbb, S, 1e-6f, true, true);
        }
        return pc;  // {C, 1+P, S} — cls row 0, patches rows 1..P
    }

    // DPT input_process chain for one hook (torch key indices differ per
    // branch: 0=[conv1x1,convT4,rn3x3] 1=[conv1x1,convT2,rn3x3]
    // 2=[conv1x1,rn3x3] 3=[conv1x1,conv_s2,rn3x3]).
    ggml_tensor* dpt_input_process(ggml_context* ctx, int branch,
                                   ggml_tensor* x) const {
        const std::string p =
            "dp.input_process." + std::to_string(branch) + ".";
        if (branch == 0 || branch == 1) {
            x = conv1x1(ctx, p + "0.0", x);
            x = ggml_add(ctx,
                         ggml_conv_transpose_2d_p0(
                             ctx, w((p + "0.1.weight").c_str()), x,
                             branch == 0 ? 4 : 2),
                         bias4(ctx, w((p + "0.1.bias").c_str()), x->ne[2]));
        } else if (branch == 2) {
            // act_3 is a single-element Sequential -> key 2.0.0
            x = conv1x1(ctx, p + "0.0", x);
        } else {
            // act_4 = Sequential(Conv2d, Conv2d) -> keys 3.0.0 / 3.0.1
            x = conv1x1(ctx, p + "0.0", x);
            x = conv_2d_f32(ctx, w((p + "0.1.weight").c_str()), x, 2, 2, 1, 1,
                             1, 1);
            x = ggml_add(ctx, x, bias4(ctx, w((p + "0.1.bias").c_str()),
                                      x->ne[2]));
        }
        // layer_rn: 3x3 conv, no bias (rn is always the LAST index:
        // 0.1 / 1.1 / 2.1 / 3.1)
        return conv3x3(ctx, p + "1", x, false);
    }

    // tokens {C, P, S} (token-major, p = w + Wp*h) -> conv grid
    // {Wp, Hp, C, S}.
    ggml_tensor* tokens_to_grid(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g = ggml_reshape_4d(ctx, x, C, Wp, Hp, S);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    bool build_graph() override {
        // pos-embed rows only (no rope, no uv tables); mapanything's DINOv2
        // keeps the torch-hub interpolation defaults (antialias=false,
        // offset=0.1)
        if (!build_pos_embed_rows(host_pos_embed, false, 0.1f)) return false;
        Nv = Ncr + P;            // P + 1 tokens per view (cls register)
        Nagg = S * Nv + 1;       // + the global scale token
        const size_t kNodes = 120000;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_mapanything();
    }

    bool build_stage1_mapanything() {
        log_info("mapanything: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);

        // ---- encoder (DINOv2 ViT-G, first 24 blocks, no final norm) ----
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        ggml_tensor* enc = backbone_ma(gctx, img);       // {C, 1+P, S}
        ggml_set_output(enc);

        // ---- AAT input assembly (view-major) ----
        // per-view [patch | cls] {C, P+1, S}; torch concatenates the
        // per-view register AFTER the flattened spatial tokens.
        ggml_tensor* cls_row = ggml_cont(gctx, ggml_view_3d(
            gctx, enc, C, 1, S, enc->nb[1], enc->nb[2], 0));
        ggml_tensor* pat = ggml_cont(gctx, ggml_view_3d(
            gctx, enc, C, P, S, enc->nb[1], enc->nb[2], C * sizeof(float)));
        // The official forward runs fusion_norm_layer on the encoder features
        // UNCONDITIONALLY (channel-last LN over C), even with images_only
        // inputs and before the cls registers are attached.  pat is {C,P,S}
        // with C on ne0, so ggml_norm normalises exactly that axis.
        pat = ln(gctx, pat, w("fusion_norm_layer.weight"),
                 w("fusion_norm_layer.bias"), 1e-6f);
        ggml_tensor* per_view = ggml_concat(gctx, pat, cls_row, 1);  // {C,P+1,S}
        // view-major flatten: {C, S*(P+1), 1} (ne2 is the slow axis)
        ggml_tensor* tokens = ggml_reshape_3d(gctx, per_view, C, S * Nv, 1);
        // reference-view PE: add is_view_pos_table row 0 (the buffer holds
        // only the reference row, torch (1, C) -> ggml ne {C, 1})
        ggml_tensor* ref_seg = ggml_cont(gctx, ggml_view_3d(
            gctx, tokens, C, Nv, 1, tokens->nb[1], tokens->nb[2], 0));
        ref_seg = ggml_add(gctx, ref_seg, ggml_reshape_3d(
            gctx, w("is_view_pos_table"), C, 1, 1));   // broadcast over Nv
        ggml_tensor* nonref_seg = ggml_cont(gctx, ggml_view_3d(
            gctx, tokens, C, (S - 1) * Nv, 1, tokens->nb[1], tokens->nb[2],
            (size_t)Nv * C * sizeof(float)));
        ggml_tensor* scale_tok = ggml_reshape_3d(gctx, w("is_scale_token"),
                                                 C, 1, 1);
        tokens = ggml_concat(gctx,
                             ggml_concat(gctx, ref_seg, nonref_seg, 1),
                             scale_tok, 1);                   // {C, Nagg, 1}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(tokens, "vg_ma_assembled");
#endif
        // NOTE: AAT block order is the REVERSE of vggt: even = global.
        ggml_tensor* h_penult0 = nullptr;
        ggml_tensor* h_penult1 = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            if (i % 2 == 0) {
                tokens = block_v(gctx, tokens, "is." + std::to_string(i), C,
                                 false, nullptr, nullptr, Nagg, 1, 1e-6f,
                                 true, true);
            } else {
                ggml_tensor* scale_now = ggml_view_3d(
                    gctx, tokens, C, 1, 1, tokens->nb[1], tokens->nb[2],
                    (size_t)S * Nv * C * sizeof(float));
                ggml_tensor* f = ggml_view_3d(gctx, tokens, C, S * Nv, 1,
                                              tokens->nb[1],
                                              (size_t)S * Nv * C * sizeof(float),
                                              0);  // contiguous prefix
                f = ggml_reshape_3d(gctx, f, C, Nv, S);
                f = block_v(gctx, f, "is." + std::to_string(i), C, false,
                            nullptr, nullptr, Nv, S, 1e-6f, true, true);
                tokens = ggml_reshape_3d(gctx, f, C, S * Nv, 1);
                tokens = ggml_concat(gctx, tokens, scale_now, 1);
            }
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && (i <= 1 || i == 15)) dump_node(tokens, "vg_ma_is" + std::to_string(i));
#endif
            if (i == m->meta.cached_layer_idx[0]) h_penult0 = tokens;
            if (i == m->meta.cached_layer_idx[1]) h_penult1 = tokens;
        }
        // IFR/final features: LN over the full sequence, then slice the
        // spatial part and drop each view's cls register -> {C, P, S}.
        // Fully-physical implementation: every slice is materialized with
        // cont() so no implicit stride survives across view/reshape chains.
        auto spatial_feat = [&](ggml_tensor* t) {
            t = ln(gctx, t, w("is_norm.weight"), w("is_norm.bias"), 1e-6f);
            // drop the scale token (last of the S*Nv+1 sequence)
            t = ggml_cont(gctx, ggml_view_3d(
                gctx, t, C, S * Nv, 1, t->nb[1], t->nb[2], 0));
            // per view: take the first P tokens (drop the cls register)
            std::vector<ggml_tensor*> parts;
            for (int s = 0; s < S; s++) {
                ggml_tensor* vs = ggml_cont(gctx, ggml_view_3d(
                    gctx, t, C, Nv, 1, t->nb[1], t->nb[2],
                    (size_t)s * Nv * C * sizeof(float)));
                parts.push_back(ggml_cont(gctx, ggml_view_3d(
                    gctx, vs, C, P, 1, vs->nb[1], vs->nb[2], 0)));
            }
            ggml_tensor* acc = parts[0];
            for (int s = 1; s < S; s++)
                acc = ggml_concat(gctx, acc, parts[s], 1);   // {C, S*P, 1}
            // cont: the reshape is a VIEW of acc's buffer; without an
            // independent buffer the gallocr overwrites it during the DPT
            // and every downstream consumer (and the parity dump) reads
            // clobbered values.
            return ggml_cont(gctx, ggml_reshape_3d(gctx, acc, C, P, S));
        };
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(tokens, "vg_ma_ln_in");
#endif
        // one shared is_norm LayerNorm: the full map feeds the parity dump,
        // the tail view is the final scale-token feature
        ggml_tensor* ln_final = ln(gctx, tokens, w("is_norm.weight"),
                                   w("is_norm.bias"), 1e-6f);
        // final scale-token feature {C, 1, 1}
        ggml_tensor* scale_feat = ggml_cont(gctx, ggml_view_3d(
            gctx, ln_final, C, 1, 1, C * sizeof(float), C * sizeof(float),
            (size_t)S * Nv * C * sizeof(float)));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ln_final, "vg_ma_ln_out");
#endif
        ggml_tensor* f_ifr0 = spatial_feat(h_penult0);
        ggml_tensor* f_ifr1 = spatial_feat(h_penult1);
        ggml_tensor* f_final = spatial_feat(tokens);
        ggml_tensor* enc_final = ggml_cont(gctx, pat);   // no norm
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(enc, "vg_ma_enc");
            dump_node(f_final, "vg_ma_final");
        }
#endif

        // ---- DPT: [enc_final, ifr0, ifr1, final] (hooks 0..3) ----
        ggml_tensor* taps[4];
        const ggml_tensor* feats[4] = {enc_final, f_ifr0, f_ifr1, f_final};
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x = tokens_to_grid(gctx, const_cast<ggml_tensor*>(feats[i]));
            x = dpt_input_process(gctx, i, x);
            taps[i] = x;
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) dump_node(taps[i], "vg_ma_tap" + std::to_string(i));
#endif
        }
        // refinenet chain: fixed 2x bilinear (align_corners) after every
        // stage; rn4 output is cropped to the tap2 grid first (torch slice).
        ggml_tensor* o = refinenet(gctx, "dp.scratch.refinenet4", taps[3],
                                   nullptr, 2 * taps[3]->ne[0],
                                   2 * taps[3]->ne[1], nullptr, false);
        o = ggml_cont(gctx, ggml_view_4d(gctx, o, taps[2]->ne[0],
                                         taps[2]->ne[1], o->ne[2], o->ne[3],
                                         o->nb[1], o->nb[2], o->nb[3], 0));
        o = refinenet(gctx, "dp.scratch.refinenet3", o, taps[2],
                      2 * o->ne[0], 2 * o->ne[1], nullptr, false);
        o = refinenet(gctx, "dp.scratch.refinenet2", o, taps[1],
                      2 * o->ne[0], 2 * o->ne[1], nullptr, false);
        o = refinenet(gctx, "dp.scratch.refinenet1", o, taps[0],
                      2 * o->ne[0], 2 * o->ne[1], nullptr, false);
        // regressor: conv3x3 -> bilinear (W,H) -> conv3x3+relu+conv1x1
        o = conv3x3(gctx, "dr.conv1", o, true);
        o = ggml_interpolate(gctx, o, W, H, o->ne[2], o->ne[3],
                             GGML_SCALE_MODE_BILINEAR |
                                 GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = conv3x3(gctx, "dr.conv2.0", o, true);
        o = ggml_relu(gctx, o);
        o = conv1x1(gctx, "dr.conv2.2", o);              // {W, H, 6, S}
        ggml_set_output(o);
        // channel split: rays(3) | depth_log(1) | conf_log(1) | mask_log(1)
        out_rays = ggml_cont(gctx, ggml_view_4d(
            gctx, o, o->ne[0], o->ne[1], 3, S, o->nb[1], o->nb[2], o->nb[3],
            0));
        out_dense = ggml_cont(gctx, ggml_view_4d(
            gctx, o, o->ne[0], o->ne[1], 3, S, o->nb[1], o->nb[2], o->nb[3],
            3 * o->nb[2]));

        // ---- pose head: proj 1x1 -> 2 ResConv -> avgpool -> MLPs ----
        ggml_tensor* ph = tokens_to_grid(gctx, f_final);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pgin");
#endif
        ph = conv1x1(gctx, "cam.proj", ph);              // {Wp, Hp, 784, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pj");
#endif
        for (int i = 0; i < 2; i++) {
            const std::string p = "cam.res_conv." + std::to_string(i);
            ggml_tensor* res = ph;
            ggml_tensor* a = ggml_relu(gctx, conv1x1(gctx, p + ".res_conv1", ph));
            a = ggml_relu(gctx, conv1x1(gctx, p + ".res_conv2", a));
            a = ggml_relu(gctx, conv1x1(gctx, p + ".res_conv3", a));
            ph = ggml_add(gctx, res, a);
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_rc");
#endif
        ph = ggml_pool_2d(gctx, ph, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f,
                          0.0f);                          // {1, 1, 784, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pl");
#endif
        ph = ggml_reshape_3d(gctx, ph, 784, 1, S);
        ph = ggml_relu(gctx, lin(gctx, ph, w("cam.more_mlps.0.weight"),
                                 w("cam.more_mlps.0.bias")));
        ph = ggml_relu(gctx, lin(gctx, ph, w("cam.more_mlps.2.weight"),
                                 w("cam.more_mlps.2.bias")));
        ggml_tensor* ft = lin(gctx, ph, w("cam.fc_t.weight"),
                              w("cam.fc_t.bias"));         // {3, 1, S}
        ggml_tensor* fr = lin(gctx, ph, w("cam.fc_rot.weight"),
                              w("cam.fc_rot.bias"));       // {4, 1, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) { dump_node(ft, "vg_ma_ft"); dump_node(fr, "vg_ma_fr"); dump_node(ph, "vg_ma_mlpout2"); }
#endif
        out_pose_raw = ggml_concat(gctx, ft, fr, 0);          // {7, 1, S}
        ggml_set_output(out_pose_raw);

        // ---- scale head (MLPHead on the scale token) ----
        ggml_tensor* sc = scale_feat;
        sc = lin(gctx, sc, w("scl.proj.weight"), w("scl.proj.bias"));
        sc = ggml_relu(gctx, lin(gctx, sc, w("scl.mlp.0.0.weight"),
                                 w("scl.mlp.0.0.bias")));
        sc = ggml_relu(gctx, lin(gctx, sc, w("scl.mlp.1.0.weight"),
                                 w("scl.mlp.1.0.bias")));
        out_scale_raw = lin(gctx, sc, w("scl.output_proj.weight"),
                            w("scl.output_proj.bias"));   // {1, 1, 1}
        ggml_set_output(out_scale_raw);

        ggml_set_output(out_rays);
        ggml_set_output(out_dense);

        const size_t kNodesV = 120000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_rays);
        ggml_build_forward_expand(graph, out_dense);
        ggml_build_forward_expand(graph, out_pose_raw);
        ggml_build_forward_expand(graph, out_scale_raw);
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("mapanything: graph allocation failed");
            return false;
        }
log_info("mapanything: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        log_info("graph built: %d nodes (mapanything)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        ggml_backend_graph_compute(be.handle, graph);
        out.timing_ms["inference_total"] =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count();
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
#endif
        // dense outputs {W, H, ch, S} -> (S, H, W, ch) row-major
        auto fetch = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)W * H * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            dst.resize((size_t)S * H * W * ch);
            for (int s = 0; s < S; s++)
                for (int hh = 0; hh < H; hh++)
                    for (int ww = 0; ww < W; ww++)
                        for (int c = 0; c < ch; c++)
                            dst[(((size_t)s * H + hh) * W + ww) * ch + c] =
                                tmp[(size_t)ww + (size_t)W * hh +
                                    (size_t)W * H * c + (size_t)W * H * ch * s];
        };
        // rays: unit-sphere normalize on the fly
        std::vector<float> rays;
        fetch(out_rays, 3, rays);
        out.local_points.assign(rays.size(), 0.0f);  // reused as ray dirs
        for (size_t i = 0; i < rays.size() / 3; i++) {
            float nx = rays[3 * i], ny = rays[3 * i + 1], nz = rays[3 * i + 2];
            float n = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (n < 1e-8f) n = 1e-8f;
            out.local_points[3 * i] = nx / n;
            out.local_points[3 * i + 1] = ny / n;
            out.local_points[3 * i + 2] = nz / n;
        }
        std::vector<float> dense;
        fetch(out_dense, 3, dense);  // [depth_log, conf_log, mask_log]
        const size_t npix = (size_t)S * H * W;
        out.conf.resize(npix);       // official "conf" = 1 + exp (vmin=1):
                                     // the single dense-head confidence channel
        out.depth.resize(npix);      // depth = exp(log)
        out.depth_conf.resize(npix); // same channel under the vggt key name
        out.mask.resize(npix);       // mask = sigmoid(log)
        for (size_t i = 0; i < npix; i++) {
            out.depth[i] = std::exp(dense[3 * i]);
            out.depth_conf[i] = 1.0f + std::exp(dense[3 * i + 1]);
            out.conf[i] = out.depth_conf[i];
            out.mask[i] = 1.0f / (1.0f + std::exp(-dense[3 * i + 2]));
        }
        // scale = exp(raw); the official forward multiplies cam_trans,
        // depth_along_ray and both pointmaps by it (rays and quats unscaled)
        float sraw = 0.0f;
        ggml_backend_tensor_get(out_scale_raw, &sraw, 0, sizeof(float));
        out.metric_scale = std::exp(sraw);
        // pose: t | quat(xyzw, scalar-last) -> 4x4 c2w with L2-normalized quat
        out.pose_raw.resize((size_t)7 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)7 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* p = &out.pose_raw[(size_t)7 * s];
            float qx = p[3], qy = p[4], qz = p[5], qw = p[6];
            float qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
            if (qn < 1e-8f) qn = 1e-8f;
            qx /= qn; qy /= qn; qz /= qn; qw /= qn;
            float* R = &out.camera_poses[(size_t)16 * s];
            R[0] = 1 - 2 * (qy * qy + qz * qz);
            R[1] = 2 * (qx * qy - qz * qw);
            R[2] = 2 * (qx * qz + qy * qw);
            R[4] = 2 * (qx * qy + qz * qw);
            R[5] = 1 - 2 * (qx * qx + qz * qz);
            R[6] = 2 * (qy * qz - qx * qw);
            R[8] = 2 * (qx * qz - qy * qw);
            R[9] = 2 * (qy * qz + qx * qw);
            R[10] = 1 - 2 * (qx * qx + qy * qy);
            // ROW-MAJOR camera-to-world: translation in the LAST COLUMN
            // (indices 3/7/11), matching pi3_svd_pose and the evaluator
            // convention (ext[..., :3, 3]).  The world_points unprojection
            // below reads exactly these slots.
            R[3] = p[0] * out.metric_scale;
            R[7] = p[1] * out.metric_scale;
            R[11] = p[2] * out.metric_scale;
            R[15] = 1.0f;
        }
        for (size_t i = 0; i < npix; i++)
            out.depth[i] *= out.metric_scale;
        // camera-frame points (world = c2w @ p, host side)
        out.world_points.assign(npix * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int hh = 0; hh < H; hh++) {
                for (int ww = 0; ww < W; ww++) {
                    const size_t o3 = (((size_t)s * H + hh) * W + ww) * 3;
                    const float dx = out.local_points[o3];
                    const float dy = out.local_points[o3 + 1];
                    const float dz = out.local_points[o3 + 2];
                    const float d = out.depth[o3 / 3];
                    const float px = dx * d, py = dy * d, pz = dz * d;
                    for (int r = 0; r < 3; r++)
                        out.world_points[o3 + r] =
                            R[r * 4] * px + R[r * 4 + 1] * py +
                            R[r * 4 + 2] * pz + R[r * 4 + 3];
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_mapanything(
    "mapanything", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::MapAnythingImpl());
    });

// -----------------------------------------------------------------
// The DUSt3R builder (naver/dust3r, general.architecture="dust3r") — M5,
// the pair-wise third branch. Grounded in third_party/dust3r-src:
//   * siamese CroCo ViT-L/16 encoder (both views of the pair batched — the
//     official _encode_image_pairs behaviour for same-shape pairs):
//     patch conv k16 s16 (PatchEmbed norm is Identity), fused qkv split by
//     the converter, RoPE2D(freq 100) on q AND k with 0-based (y, x)
//     positions, no LayerScale, no qk-norm, LN eps 1e-6, GELU-erf MLP;
//   * decoder_embed Linear(1024->768) per view; 12 block PAIRS with
//     separate weights per side (dec_blocks -> dec.0.N, dec_blocks2 ->
//     dec.1.N); each side: self-attn + cross-attn into the OTHER side's
//     PREVIOUS output + MLP (both sides read the previous-pair state —
//     model.py _decoder). Cross-attn: projq/projk/projv, rope on q (qpos)
//     and k (kpos), norm_y on the memory;
//   * same-size pairs make pos1 == pos2 elementwise, so ONE (y, x) table
//     per side serves every q/k (only the head count differs: enc 16,
//     dec 12 -> two tables, same row content);
//   * DPT taps per view (dpt_head.py hooks [0, 6, 9, 12] into the
//     post-del decout list): [encoder feature (pre-projection, 1024-dim),
//     dec block 5, 8, 11 (768-dim; the last one dec-normed)];
//   * dust3r DPT head: act_{1,2,3,4}_postprocess (same four-branch
//     structure as mapanything's input_process), scratch.layer{1..4}_rn
//     (3x3, no bias), refinenet chain (refinenet4 takes ONE argument —
//     no skip, no crop), regression head conv3x3(256->128) -> bilinear 2x
//     (align_corners) -> conv3x3(128->32) -> ReLU -> conv1x1(32->4);
//     FULL input-resolution output, 4ch = xyz | conf_log;
//   * host postprocess: pts3d = unit(v) * expm1(|v|) (depth_mode
//     ('exp', -inf, inf); the norm clip 1e-8 guards only the divisor),
//     conf = 1 + exp(log) (conf_mode ('exp', 1, inf)).
//   * NO pose head: poses come from the out-of-network global-alignment
//     optimizer (cloud_opt/), which is not part of the network and is
//     not ported here.
struct VGGTRuntime::Dust3rImpl final : VGGTRuntime::VGGTImpl {
    int Cd = 0, nhd = 0, dhd = 0;   // decoder dim / heads / head dim
    std::vector<float> host_cos_dec, host_sin_dec;  // {dhd, nhd, P, S}
    ggml_tensor* in_cos_dec = nullptr;
    ggml_tensor* in_sin_dec = nullptr;
    ggml_tensor* out_raw = nullptr; // {W, H, 4, S} concat(head1, head2)

    // CPU dequant staging for the encoder (dust3r names it "enc.N", not
    // "bb." — see the cpu_dequant_prefixes() comment in Impl; encoder
    // staging 0.01314 vs native 0.03234 on the q6_K gate cell)
    std::vector<const char*> cpu_dequant_prefixes() const override {
        return {"enc."};
    }

    // croco RoPE2D rows (freq 100, 0-based (y, x) grid positions, all
    // tokens, head-independent rows): [cy|cy|cx|cx] segment layout, the
    // same one build_rope_rows_vggt emits, so rope_apply_vggt applies it
    // verbatim.
    void build_rope_rows_dust3r(int heads, int dh_l, std::vector<float>& cos,
                                std::vector<float>& sin) const {
        const int half = dh_l / 4;  // 16 frequencies per axis at dh=64
        cos.assign((size_t)dh_l * heads * P * S, 0.0f);
        sin.assign((size_t)dh_l * heads * P * S, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < heads; h++) {
                for (int t = 0; t < P; t++) {
                    const double py = double(t / Wp);   // 0-based (y, x)
                    const double px = double(t % Wp);
                    float* crow =
                        &cos[(((size_t)s * P + t) * heads + h) * dh_l];
                    float* srow =
                        &sin[(((size_t)s * P + t) * heads + h) * dh_l];
                    for (int j = 0; j < half; j++) {
                        // croco get_cos_sin: inv_freq = base^(-2j/D), D = dh/2
                        const double f = std::pow(
                            100.0, -2.0 * j / (double)(half * 2));
                        crow[j] = crow[j + half] = (float)std::cos(py * f);
                        crow[j + 2 * half] = crow[j + 3 * half] =
                            (float)std::cos(px * f);
                        srow[j] = srow[j + half] = (float)std::sin(py * f);
                        srow[j + 2 * half] = srow[j + 3 * half] =
                            (float)std::sin(px * f);
                    }
                }
            }
        }
    }

    // tokens {Ct, P, 1} (p = h*Wp + w) -> conv grid {Wp, Hp, Ct, 1}
    // (same reshape+permute as MapAnythingImpl::tokens_to_grid).
    ggml_tensor* tokens_to_grid_d3(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g =
            ggml_reshape_4d(ctx, x, x->ne[0], Wp, Hp, x->ne[2]);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    // Self-attention with an explicit head count (attention_v binds the
    // ENCODER's nh member; the dust3r decoder runs 12 heads on Cd=768).
    ggml_tensor* self_attn(ggml_context* ctx, ggml_tensor* x, int dim,
                           int heads, const std::string& p,
                           ggml_tensor* cos_rows, ggml_tensor* sin_rows,
                           int T, int B) const {
        const int dh_l = dim / heads;
        ggml_tensor* q = ggml_reshape_4d(
            ctx, lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                          w((p + ".attn.q.bias").c_str())),
            dh_l, heads, T, B);
        ggml_tensor* k = ggml_reshape_4d(
            ctx, lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                          w((p + ".attn.k.bias").c_str())),
            dh_l, heads, T, B);
        ggml_tensor* v = ggml_reshape_4d(
            ctx, lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                          w((p + ".attn.v.bias").c_str())),
            dh_l, heads, T, B);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") {
            dump_node(q, "vg_d3_b0_qraw");
            dump_node(k, "vg_d3_b0_kraw");
        }
#endif
        q = rope_apply_vggt(ctx, q, dh_l, cos_rows, sin_rows);
        k = rope_apply_vggt(ctx, k, dh_l, cos_rows, sin_rows);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") {
            dump_node(q, "vg_d3_b0_qrope");
            dump_node(k, "vg_d3_b0_krope");
        }
#endif
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor* o = attention_out(ctx, q, k, v,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                        w((p + ".attn.proj.bias").c_str()));
    }

    // croco CrossAttention: q = rope(projq(x), qpos); k/v from the
    // (already norm_y'd) memory, k roped by kpos. Both position tables
    // are token-indexed views of the shared (y, x) table.
    ggml_tensor* cross_attention(ggml_context* ctx, ggml_tensor* x,
                                 ggml_tensor* y_mem, const std::string& p,
                                 int heads, ggml_tensor* cos_q,
                                 ggml_tensor* sin_q, ggml_tensor* cos_k,
                                 ggml_tensor* sin_k, int Tq, int Tk,
                                 int B) const {
        const int dh_l = Cd / heads;
        ggml_tensor* q = ggml_reshape_4d(
            ctx, lin(ctx, x, w((p + ".cross_attn.projq.weight").c_str()),
                          w((p + ".cross_attn.projq.bias").c_str())),
            dh_l, heads, Tq, B);
        ggml_tensor* k = ggml_reshape_4d(
            ctx, lin(ctx, y_mem, w((p + ".cross_attn.projk.weight").c_str()),
                          w((p + ".cross_attn.projk.bias").c_str())),
            dh_l, heads, Tk, B);
        ggml_tensor* v = ggml_reshape_4d(
            ctx, lin(ctx, y_mem, w((p + ".cross_attn.projv.weight").c_str()),
                          w((p + ".cross_attn.projv.bias").c_str())),
            dh_l, heads, Tk, B);
        q = rope_apply_vggt(ctx, q, dh_l, cos_q, sin_q);
        k = rope_apply_vggt(ctx, k, dh_l, cos_k, sin_k);
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor* o = attention_out(ctx, q, k, v,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        o = ggml_reshape_3d(ctx, o, Cd, Tq, B);
        return lin(ctx, o, w((p + ".cross_attn.proj.weight").c_str()),
                        w((p + ".cross_attn.proj.bias").c_str()));
    }

    // croco DecoderBlock: x = x + self_attn(ln1(x), xpos);
    // x = x + cross_attn(ln2(x), norm_y(y), xpos, ypos);
    // x = x + mlp(ln3(x)).  No LayerScale, no qk-norm, LN eps 1e-6.
    ggml_tensor* dec_block(ggml_context* ctx, ggml_tensor* x, ggml_tensor* y,
                           const std::string& p, ggml_tensor* cos_rows,
                           ggml_tensor* sin_rows, int T, int B) {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), 1e-6f);
        h = self_attn(ctx, h, Cd, nhd, p, cos_rows, sin_rows, T, B);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") dump_node(h, "vg_d3_b0_selfattn");
#endif
        x = ggml_add(ctx, x, h);
        ggml_tensor* ym = ln(ctx, y, w((p + ".norm_y.weight").c_str()),
                             w((p + ".norm_y.bias").c_str()), 1e-6f);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") dump_node(ym, "vg_d3_b0_ymem");
#endif
        h = ln(ctx, x, w((p + ".norm2.weight").c_str()),
               w((p + ".norm2.bias").c_str()), 1e-6f);
        h = cross_attention(ctx, h, ym, p, nhd, cos_rows, sin_rows,
                            cos_rows, sin_rows, T, T, B);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") dump_node(h, "vg_d3_b0_cross");
#endif
        x = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, x, w((p + ".norm3.weight").c_str()),
                            w((p + ".norm3.bias").c_str()), 1e-6f);
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        return ggml_add(ctx, x, f);
    }

    // dust3r DPT for one side (pfx = "head1" | "head2"); taps are token
    // tensors {Ct, P, 1}.  Four-branch act_postprocess (identical structure
    // to MapAnything's dpt_input_process, official key names), layer_rn,
    // refinenet chain (refinenet4 single-input), regression head with the
    // 2x bilinear BETWEEN conv1 and conv2 (dust3r's own convention).
    ggml_tensor* dpt_head_d3(ggml_context* ctx, const std::string& pfx,
                             ggml_tensor* const* taps) {
        // act_postprocess is a ModuleList (the act_N_postprocess names are
        // only python aliases): keys are {i}.0 conv1x1 and {i}.1 convT4 /
        // convT2 / conv-s2 per branch (verified against the HF safetensors).
        ggml_tensor* tg[4];
        for (int i = 0; i < 4; i++) {
            const std::string p = pfx + ".act_postprocess." + std::to_string(i);
            ggml_tensor* x = tokens_to_grid_d3(ctx, taps[i]);
            x = conv1x1(ctx, p + ".0", x);
            if (i == 0 || i == 1) {
                x = ggml_add(ctx,
                             ggml_conv_transpose_2d_p0(
                                 ctx, w((p + ".1.weight").c_str()), x,
                                 i == 0 ? 4 : 2),
                             bias4(ctx, w((p + ".1.bias").c_str()),
                                   x->ne[2]));
            } else if (i == 3) {
                x = ggml_add(ctx,
                             conv_2d_f32(ctx, w((p + ".1.weight").c_str()),
                                          x, 2, 2, 1, 1, 1, 1),
                             bias4(ctx, w((p + ".1.bias").c_str()),
                                   x->ne[2]));
            }
            x = conv3x3(ctx, pfx + ".scratch.layer" + std::to_string(i + 1) +
                                    "_rn", x, false);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, "vg_d3_" + pfx + "_tap" + std::to_string(i));
#endif
            tg[i] = x;
        }
        ggml_tensor* o = refinenet(ctx, pfx + ".scratch.refinenet4", tg[3],
                                   nullptr, 2 * tg[3]->ne[0],
                                   2 * tg[3]->ne[1]);
        // official DPTOutputAdapter_fix crops refinenet4's output to tap2's
        // grid ([:, :, :H2, :W2]) — mandatory when Hp is ODD (336/16 = 21:
        // 2x upsampling gives 22 vs 21; square 512 was an accidental no-op)
        o = ggml_cont(ctx, ggml_view_4d(ctx, o, tg[2]->ne[0], tg[2]->ne[1],
                                        o->ne[2], o->ne[3],
                                        o->nb[1], o->nb[2], o->nb[3], 0));
        o = refinenet(ctx, pfx + ".scratch.refinenet3", o, tg[2],
                      2 * o->ne[0], 2 * o->ne[1]);
        o = refinenet(ctx, pfx + ".scratch.refinenet2", o, tg[1],
                      2 * o->ne[0], 2 * o->ne[1]);
        o = refinenet(ctx, pfx + ".scratch.refinenet1", o, tg[0],
                      2 * o->ne[0], 2 * o->ne[1]);
        o = conv3x3(ctx, pfx + ".head.0", o, true);
        o = ggml_interpolate(ctx, o, 2 * o->ne[0], 2 * o->ne[1], o->ne[2],
                             o->ne[3],
                             GGML_SCALE_MODE_BILINEAR |
                                 GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = conv3x3(ctx, pfx + ".head.2", o, true);
        o = ggml_relu(ctx, o);
        return conv1x1(ctx, pfx + ".head.4", o);   // {W, H, 4, 1}
    }

    bool build_graph() override {
        if (S != 2) {
            log_error("dust3r is pair-wise: S must be 2, got %d", S);
            return false;
        }
        // the dec_* dims default to 0 in VGGTMeta; a GGUF without the
        // dust3r.dec_* keys fails here instead of running silent garbage
        if (m->meta.dec_embed_dim <= 0 || m->meta.dec_num_heads <= 0 ||
            m->meta.dec_embed_dim % m->meta.dec_num_heads != 0) {
            log_error("dust3r GGUF missing/bad dust3r.dec_embed_dim (%d) / "
                      "dust3r.dec_num_heads (%d)",
                      m->meta.dec_embed_dim, m->meta.dec_num_heads);
            return false;
        }
        Cd = m->meta.dec_embed_dim;
        nhd = m->meta.dec_num_heads;
        dhd = Cd / nhd;
        const size_t kNodes = 80000;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_dust3r();
    }

    bool build_stage1_dust3r() {
        log_info("dust3r: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, P, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, P, S);
        in_cos_dec = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dhd, nhd, P, S);
        in_sin_dec = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dhd, nhd, P, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        ggml_set_input(in_cos_dec);
        ggml_set_input(in_sin_dec);

        // dust3r ImgNorm: (x - 0.5) / 0.5  (mean/std from the GGUF meta)
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);

        // ---- siamese encoder (pair batched, B = S) ----
        ggml_tensor* x =
            ggml_conv_2d(gctx, w("bb_patch.proj.weight"), img,
                         m->meta.patch_size, m->meta.patch_size, 0, 0, 1, 1);
        x = ggml_add(gctx, x, bias4(gctx, w("bb_patch.proj.bias"), C));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_conv");
#endif
        x = ggml_cont(gctx, ggml_permute(gctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(gctx, x, C, P, S);          // {C, P, S}
        for (int i = 0; i < m->meta.depth; i++) {
            x = block_v(gctx, x, "enc." + std::to_string(i), C, false,
                        in_cos_v, in_sin_v, P, S, 1e-6f, false);
            if (i == 0) {
                ggml_set_output(x);
#ifdef MAPGGML_ENABLE_DUMP
                if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_encblk0");
#endif
            }
        }
        x = ln(gctx, x, w("enc_norm.weight"), w("enc_norm.bias"), 1e-6f);
        ggml_set_output(x);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_enc");
#endif

        // ---- decoder entry: per-view projection to Cd (the checkpoint
        // DOES carry decoder_embed.bias — trained, max |b| ≈ 11.3) ----
        ggml_tensor* fboth = lin(gctx, x, w("decoder_embed.weight"),
                                 w("decoder_embed.bias"));   // {Cd, P, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(fboth, "vg_d3_decproj");
#endif
        ggml_tensor* f1 = ggml_cont(gctx, ggml_view_3d(
            gctx, fboth, Cd, P, 1, fboth->nb[1], fboth->nb[2], 0));
        ggml_tensor* f2 = ggml_cont(gctx, ggml_view_3d(
            gctx, fboth, Cd, P, 1, fboth->nb[1], fboth->nb[2],
            (size_t)P * Cd * sizeof(float)));
        // per-view rope table views {dh, heads, P, 1} (slices of the
        // S-length tables; nb[3] steps one view)
        ggml_tensor* cos1 = ggml_view_4d(gctx, in_cos_dec, dhd, nhd, P, 1,
                                         in_cos_dec->nb[1],
                                         in_cos_dec->nb[2],
                                         in_cos_dec->nb[3], 0);
        ggml_tensor* sin1 = ggml_view_4d(gctx, in_sin_dec, dhd, nhd, P, 1,
                                         in_sin_dec->nb[1],
                                         in_sin_dec->nb[2],
                                         in_sin_dec->nb[3], 0);
        ggml_tensor* cos2 = ggml_view_4d(gctx, in_cos_dec, dhd, nhd, P, 1,
                                         in_cos_dec->nb[1],
                                         in_cos_dec->nb[2],
                                         in_cos_dec->nb[3],
                                         (size_t)P * nhd * dhd * sizeof(float));
        ggml_tensor* sin2 = ggml_view_4d(gctx, in_sin_dec, dhd, nhd, P, 1,
                                         in_sin_dec->nb[1],
                                         in_sin_dec->nb[2],
                                         in_sin_dec->nb[3],
                                         (size_t)P * nhd * dhd * sizeof(float));

        // ---- 12 block pairs (BOTH sides read the previous-pair state) ----
        ggml_tensor* tap1[4];
        ggml_tensor* tap2[4];
        // hook 0 = the pre-projection ENCODER feature, sliced per view like
        // every other tap (head1 consumes view1's, head2 view2's); without
        // the slice the S=2 batch dim would leak into the conv grid.
        tap1[0] = ggml_cont(gctx, ggml_view_3d(
            gctx, x, C, P, 1, x->nb[1], x->nb[2], 0));
        tap2[0] = ggml_cont(gctx, ggml_view_3d(
            gctx, x, C, P, 1, x->nb[1], x->nb[2],
            (size_t)P * C * sizeof(float)));
        int nt = 1;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* n1 = dec_block(
                gctx, f1, f2, "dec.0." + std::to_string(i), cos1, sin1,
                P, 1);
            ggml_tensor* n2 = dec_block(
                gctx, f2, f1, "dec.1." + std::to_string(i), cos2, sin2,
                P, 1);
            f1 = n1;
            f2 = n2;
            if (i == 5 || i == 8) {          // hooks 6/9 of decout
                tap1[nt] = f1;
                tap2[nt] = f2;
                nt++;
            }
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 1)
                dump_node(f1, "vg_d3_dec1_" + std::to_string(i));
#endif
        }
        // final norm on both sides (hook 12 tap)
        f1 = ln(gctx, f1, w("dec_norm.weight"), w("dec_norm.bias"), 1e-6f);
        f2 = ln(gctx, f2, w("dec_norm.weight"), w("dec_norm.bias"), 1e-6f);
        tap1[3] = f1;
        tap2[3] = f2;

        // ---- per-side DPT heads -> concat on the view axis ----
        ggml_tensor* raw1 = dpt_head_d3(gctx, "head1", tap1);
        ggml_tensor* raw2 = dpt_head_d3(gctx, "head2", tap2);
        out_raw = ggml_concat(gctx, raw1, raw2, 3);      // {W, H, 4, S}
        ggml_set_output(out_raw);

        graph = ggml_new_graph_custom(gctx, 80000, false);
        ggml_build_forward_expand(graph, out_raw);
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("dust3r: graph allocation failed");
            return false;
        }
log_info("dust3r: graph allocation done, uploading static inputs");
        // static uploads (ggml_set_input only MARKS the tensors — pitfall #2)
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0,
                                3 * sizeof(float));
        build_rope_rows_dust3r(nh, dh, host_cos_v, host_sin_v);
        build_rope_rows_dust3r(nhd, dhd, host_cos_dec, host_sin_dec);
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_dec, host_cos_dec.data(), 0,
                                host_cos_dec.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_dec, host_sin_dec.data(), 0,
                                host_sin_dec.size() * sizeof(float));
        log_info("graph built: %d nodes (dust3r: enc+dec+2 DPT)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        ggml_backend_graph_compute(be.handle, graph);
        out.timing_ms["inference_total"] =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count();
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
#endif
        out.out_h = H;   // dust3r DPT emits the FULL input resolution
        out.out_w = W;
        // {W, H, 4, S} -> (S, H, W, 4), then the official postprocess:
        // pts3d = unit(v) * expm1(|v|), conf = 1 + exp(log)
        std::vector<float> raw((size_t)W * H * 4 * S);
        ggml_backend_tensor_get(out_raw, raw.data(), 0,
                                raw.size() * sizeof(float));
        const size_t npix = (size_t)S * H * W;
        out.local_points.assign(npix * 3, 0.0f);
        out.conf.assign(npix, 0.0f);
        out.depth.assign(npix, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < H; h++) {
                for (int w2 = 0; w2 < W; w2++) {
                    const size_t src = (size_t)w2 + (size_t)W * h +
                                       (size_t)W * H * 4 * s;
                    const size_t o3 = (((size_t)s * H + h) * W + w2) * 3;
                    const float vx = raw[src];
                    const float vy = raw[src + (size_t)W * H];
                    const float vz = raw[src + 2 * (size_t)W * H];
                    const float cl = raw[src + 3 * (size_t)W * H];
                    const float n = std::sqrt(vx * vx + vy * vy + vz * vz);
                    const float nn = n < 1e-8f ? 1e-8f : n;
                    const float sc = std::expm1(n);
                    out.local_points[o3] = vx / nn * sc;
                    out.local_points[o3 + 1] = vy / nn * sc;
                    out.local_points[o3 + 2] = vz / nn * sc;
                    out.conf[(size_t)s * H * W + (size_t)h * W + w2] =
                        1.0f + std::exp(cl);
                    out.depth[(size_t)s * H * W + (size_t)h * W + w2] =
                        out.local_points[o3 + 2];
                }
            }
        }
        // world frame == view1's camera: s0 = head1 pts3d (view1 frame),
        // s1 = head2 pts3d_in_other_view (view2's points, view1 frame)
        out.world_points = out.local_points;
        return true;
    }
};

static RegisterBuilder g_reg_dust3r(
    "dust3r", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Dust3rImpl());
    });

// -----------------------------------------------------------------
// The Pi3X builder (yyfz233/Pi3X, general.architecture="pi3x").
// Images-only build: the multimodal conditioning branch (depth/ray/pose
// injection) is dropped exactly like the official disable_multimodal()
// path — with no conditions the injected embeddings are zero and the
// pose-inject blocks (1,9,17,25,33) are gated off (use_pose_mask.sum()==0).
// Shared with pi3: encoder, freq-100 rope, 36 BlockRope decoder with the
// last-two-concat, TransformerDecoder heads, CameraHead (fc_t/fc_rot(9),
// host SVD orthogonalization).  New per the blueprint: ConvHead (points
// dim_out=[2,1], conf dim_out=[1], per-level uv concat, replicate-pad
// convs, group-norm ResidualConvBlocks) and the metric branch
// (metric_token -> ContextOnlyTransformerDecoder -> exp).
struct VGGTRuntime::Pi3XImpl final : VGGTRuntime::Pi3Impl {
    ggml_tensor* out_metric = nullptr;   // {1,1,1} raw; host applies exp
    ggml_tensor* in_uv[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* in_uv_c[4] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<float> host_uv[4];
    static constexpr int nh_m = 8;     // mtdec dec_num_heads (dh = 64)
    ggml_tensor* in_cos_m = nullptr;
    ggml_tensor* in_sin_m = nullptr;
    std::vector<float> host_cos_m, host_sin_m;

    // metric rope rows: dh=64, nh=8, ONE flattened context row-sequence
    // (token t of view s at row s*Nagg + t); registers keep identity rows.
    void build_rope_rows_metric() {
        const int dh_m = 512 / nh_m;               // 64
        const int half = dh_m / 4;                 // 16 frequencies per axis
        host_cos_m.assign((size_t)dh_m * nh_m * Nagg * S, 0.0f);
        host_sin_m.assign((size_t)dh_m * nh_m * Nagg * S, 0.0f);
        for (int s = 0; s < S; s++)
            for (int t = 0; t < Nagg; t++) {
                double py = 0.0, px = 0.0;
                if (t >= Ncr) {
                    const int i = t - Ncr;
                    py = double(i / Wp) + 1.0;
                    px = double(i % Wp) + 1.0;
                }
                float* crow = &host_cos_m[(((size_t)s * Nagg + t) * nh_m) * dh_m];
                float* srow = &host_sin_m[(((size_t)s * Nagg + t) * nh_m) * dh_m];
                // the table is per-(token, head): ALL nh_m head slots must be
                // filled (previously only head 0 was written, leaving heads
                // 1..7 with zero rows -> their rope output was zero)
                for (int h = 0; h < nh_m; h++) {
                    float* ch = crow + (size_t)h * dh_m;
                    float* sh = srow + (size_t)h * dh_m;
                    for (int j = 0; j < half; j++) {
                        const double f = std::pow(100.0, -2.0 * j / (double)(half * 2));
                        ch[j] = ch[j + half] = (float)std::cos(py * f);
                        ch[j + 2 * half] = ch[j + 3 * half] = (float)std::cos(px * f);
                        sh[j] = sh[j + half] = (float)std::sin(py * f);
                        sh[j + 2 * half] = sh[j + 3 * half] = (float)std::sin(px * f);
                    }
                }
            }
    }

    // tokens {D, P, S} -> grid {Wp, Hp, D, S} (same as MapAnythingImpl's)
    ggml_tensor* tokens_to_grid(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g = ggml_reshape_4d(ctx, x, x->ne[0], Wp, Hp, S);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    // normalized_view_plane_uv (conv_head.py): u = linspace over width,
    // v over height with spans ar/diag and 1/diag.  Table {W, H, 2, 1}.
    static std::vector<float> uv_table(int w, int h, float ar) {
        const float diag = std::sqrt(ar * ar + 1.0f);
        const float sx = ar / diag, sy = 1.0f / diag;
        std::vector<float> t((size_t)w * h * 2);
        // output layout must match the {W,H,2,1} tensor (x fastest, channel
        // slowest): flat = x + W*y + W*H*ch.  The previous (ch-fastest) order
        // scrambled the u/v channels with the pixel coordinates.
        for (int ch = 0; ch < 2; ch++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    t[(size_t)ch * w * h + (size_t)y * w + x] =
                        (ch == 0 ? sx * (2.0f * x - (w - 1)) / w
                                 : sy * (2.0f * y - (h - 1)) / h);
        return t;
    }

    // replicate padding (padding_mode='replicate'): pad 1 ring around
    // {W, H, C, S}.  Rows first (they carry the corners), then columns.
    ggml_tensor* rep_pad2(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], S = x->ne[3];
        auto row = [&](int64_t y) {
            return ggml_view_4d(ctx, x, W, 1, C, S, x->nb[1], x->nb[2],
                                x->nb[3], y * x->nb[1]);
        };
        ggml_tensor* v = ggml_concat(ctx, ggml_concat(ctx, row(0), x, 1),
                                     row(H - 1), 1);            // {W, H+2}
        auto col = [&](ggml_tensor* t, int64_t xx) {
            // x=xx column of t {W,H,C,S}: view_4d has NO nb0 (innermost dim
            // is implicitly contiguous), so the strides are h/c/s = nb1/nb2/nb3
            // and the byte offset xx*nb0 goes LAST.  The previous version
            // passed (nb2, nb3, offset) as (nb1, nb2, nb3) — garbage columns.
            return ggml_view_4d(ctx, t, 1, t->ne[1], t->ne[2], t->ne[3],
                                t->nb[1], t->nb[2], t->nb[3],
                                (size_t)xx * t->nb[0]);
        };
        return ggml_concat(ctx, ggml_concat(ctx, col(v, 0), v, 0),
                           col(v, W - 1), 0);                     // {W+2, H+2}
    }

    // 3x3 conv with replicate padding + bias
    ggml_tensor* conv3x3_rep(ggml_context* ctx, ggml_tensor* x,
                             const std::string& p) {
        ggml_tensor* xp = ggml_cont(ctx, rep_pad2(ctx, x));
        ggml_tensor* o = conv_2d_f32(ctx, w((p + ".weight").c_str()), xp,
                                      1, 1, 0, 0, 1, 1);
        return ggml_add(ctx, o, bias4(ctx, w((p + ".bias").c_str()),
                                     o->ne[2]));
    }

    // ResidualConvBlock (conv_head.py): GN(1,C) -> ReLU -> Conv3x3(C->2C) ->
    // GN(2C/32, 2C) -> ReLU -> Conv3x3(2C->C); residual = skip(x) + layers(x),
    // skip = Identity (in == out for every use here).
    ggml_tensor* res_block_conv(ggml_context* ctx, const std::string& p,
                                ggml_tensor* x, int C) {
        // torch GroupNorm has affine params (weight/bias) — they were
        // silently dropped before, which corrupted every ResConvBlock.
        // Both are per-channel (C,) vectors: reshape to {1,1,C,1} so ggml's
        // ne[0]==1 broadcast applies across W/H/S (same trick as bias4).
        ggml_tensor* a = ggml_group_norm(ctx, x, 1, 1e-5f);
        a = ggml_mul(ctx, a, ggml_reshape_4d(
            ctx, w((p + ".layers.0.weight").c_str()), 1, 1, C, 1));
        a = ggml_add(ctx, a, bias4(ctx, w((p + ".layers.0.bias").c_str()), C));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.2");
        a = ggml_group_norm(ctx, a, C * 2 / 32, 1e-5f);
        // layers.3 affine lives on the HIDDEN channels (dim_times_res_block_hidden=2 -> 2C)
        a = ggml_mul(ctx, a, ggml_reshape_4d(
            ctx, w((p + ".layers.3.weight").c_str()), 1, 1, 2 * C, 1));
        a = ggml_add(ctx, a, bias4(ctx, w((p + ".layers.3.bias").c_str()), 2 * C));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.5");
        return ggml_add(ctx, x, a);
    }

    // ConvHead: tokens {D, Nagg, S} -> slice [5:] -> grid -> 3 upsample
    // levels (uv concat before each; ConvT2 + Conv3x3 + 2 ResBlocks) ->
    // bilinear to (H, W) -> uv concat -> per-dim output blocks
    // {Conv3x3(->32), ReLU, Conv1x1(->dim_out)}.  Returns the per-dim maps.
    std::vector<ggml_tensor*> conv_head(ggml_context* ctx, ggml_tensor* tokens,
                                        const std::string& p,
                                        const int* dim_out, int n_out) {
        ggml_tensor* x = ggml_cont(gctx, ggml_view_3d(
            ctx, tokens, tokens->ne[0], P, S, tokens->nb[1], tokens->nb[2],
            (size_t)Ncr * tokens->ne[0] * sizeof(float)));
        x = tokens_to_grid(ctx, x);                        // {Wp, Hp, D, S}
        const int dims[3] = {Wp, 2 * Wp, 4 * Wp};
        const int dys[3] = {Hp, 2 * Hp, 4 * Hp};
        for (int i = 0; i < 3; i++) {
            x = ggml_concat(ctx, x,
                            ggml_repeat(ctx, in_uv[i],
                                        ggml_new_tensor_4d(
                                            gctx, GGML_TYPE_F32, dims[i],
                                            dys[i], 2, S)), 2);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, p + "_uv" + std::to_string(i));
#endif
            x = ggml_add(
                ctx,
                ggml_conv_transpose_2d_p0(
                    ctx, w((p + ".upsample_blocks." + std::to_string(i) +
                            ".0.0.weight")
                               .c_str()),
                    x, 2),
                bias4(ctx, w((p + ".upsample_blocks." + std::to_string(i) +
                              ".0.0.bias")
                                 .c_str()),
                      w((p + ".upsample_blocks." + std::to_string(i) +
                         ".0.0.bias")
                            .c_str())
                          ->ne[0]));
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, p + "_convt" + std::to_string(i));
#endif
            x = conv3x3_rep(
                ctx, x,
                p + ".upsample_blocks." + std::to_string(i) + ".0.1");
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, p + "_c3" + std::to_string(i));
#endif
            x = res_block_conv(ctx,
                               p + ".upsample_blocks." + std::to_string(i) +
                                   ".1",
                               x, (int)x->ne[2]);
            x = res_block_conv(ctx,
                               p + ".upsample_blocks." + std::to_string(i) +
                                   ".2",
                               x, (int)x->ne[2]);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, p + "_lvl" + std::to_string(i));
#endif
        }
        x = ggml_interpolate(ctx, x, W, H, x->ne[2], x->ne[3],
                             GGML_SCALE_MODE_BILINEAR);
        x = ggml_concat(ctx, x,
                        ggml_repeat(ctx, in_uv[3],
                                    ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
                                                       W, H, 2, S)), 2);
        std::vector<ggml_tensor*> outs;
        for (int j = 0; j < n_out; j++) {
            ggml_tensor* o = conv3x3_rep(
                ctx, x, p + ".output_block." + std::to_string(j) + ".0");
            o = ggml_relu(ctx, o);
            o = ggml_conv_2d(
                ctx, w((p + ".output_block." + std::to_string(j) + ".2.weight")
                           .c_str()),
                o, 1, 1, 0, 0, 1, 1);
            o = ggml_add(ctx, o,
                         bias4(ctx, w((p + ".output_block." +
                                       std::to_string(j) + ".2.bias")
                                          .c_str()),
                               o->ne[2]));
            outs.push_back(o);
        }
        return outs;
    }

    // CrossOnlyBlockRope: x = x + cross_attn(ln(x), ln_y(y), xpos, ypos);
    // x = x + mlp(ln3(x)).  x is the single metric token {512,1,1} (its
    // position is the first register slot, pos 0 -> NO rope rotation on
    // q); the k rope uses the same per-view rope tables flattened to
    // {dh, nh, Nagg*S, 1} (flat order identical: t + Nagg*s).
    ggml_tensor* cross_block(ggml_context* ctx, const std::string& p,
                             ggml_tensor* x, ggml_tensor* y) {
        const int dh_l = 512 / nh_m;   // mtdec heads = 8 -> dh = 64
        const int64_t T = y->ne[1];
        ggml_tensor* q = lin(ctx, ln(ctx, x, w((p + ".norm2.weight").c_str()),
                                    w((p + ".norm2.bias").c_str())),
                             w((p + ".cross_attn.q_proj.weight").c_str()),
                             w((p + ".cross_attn.q_proj.bias").c_str()));
        ggml_tensor* yn = ln(ctx, y, w((p + ".norm_y.weight").c_str()),
                             w((p + ".norm_y.bias").c_str()));
        ggml_tensor* k = lin(ctx, yn, w((p + ".cross_attn.k_proj.weight").c_str()),
                             w((p + ".cross_attn.k_proj.bias").c_str()));
        ggml_tensor* v = lin(ctx, yn, w((p + ".cross_attn.v_proj.weight").c_str()),
                             w((p + ".cross_attn.v_proj.bias").c_str()));
        ggml_tensor* qc = ggml_reshape_4d(ctx, q, dh_l, nh_m, 1, 1);
        ggml_tensor* kc = ggml_reshape_4d(ctx, k, dh_l, nh_m, T, 1);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(k, p + "_kn");   // {512,T*S,1}
#endif
        ggml_tensor* vc = ggml_reshape_4d(ctx, v, dh_l, nh_m, T, 1);
        ggml_tensor* cm = ggml_reshape_4d(ctx, in_cos_m, dh_l, nh_m, T, 1);
        ggml_tensor* sm = ggml_reshape_4d(ctx, in_sin_m, dh_l, nh_m, T, 1);
        kc = rope_apply_vggt(ctx, kc, dh_l, cm, sm);
        qc = ggml_cont(ctx, ggml_permute(ctx, qc, 0, 2, 1, 3));  // {dh,1,nh_m,S}
        kc = ggml_cont(ctx, ggml_permute(ctx, kc, 0, 2, 1, 3));
        vc = ggml_cont(ctx, ggml_permute(ctx, vc, 0, 2, 1, 3));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(qc, p + "_q");             // {dh,1,nh,1} == (1,nh,1,dh)
            dump_node(kc, p + "_kr");            // {dh,T,nh,1}
        }
#endif
        ggml_tensor* o = attention_out(ctx, qc, kc, vc,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        o = ggml_reshape_3d(ctx, o, 512, 1, 1);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(o, p + "_sdpa");
#endif
        o = lin(ctx, o, w((p + ".cross_attn.proj.weight").c_str()),
                w((p + ".cross_attn.proj.bias").c_str()));
        x = ggml_add(ctx, x, o);
        ggml_tensor* h = ln(ctx, x, w((p + ".norm3.weight").c_str()),
                            w((p + ".norm3.bias").c_str()));
        h = ggml_gelu(ctx, lin(ctx, h, w((p + ".mlp.fc1.weight").c_str()),
                               w((p + ".mlp.fc1.bias").c_str())));
        h = lin(ctx, h, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        return ggml_add(ctx, x, h);
    }

    // metric branch: metric_token -> projects_x -> 5 x CrossOnlyBlockRope
    // (context = the last-two-concat decoder tokens) -> Linear(512,1).
    ggml_tensor* metric_branch(ggml_context* ctx, ggml_tensor* hidden2) {
        ggml_tensor* x = lin(ctx, w("mtok"),
                             w("mtdec.projects_x.weight"),
                             w("mtdec.projects_x.bias"));        // {512,1,1}
        ggml_tensor* y = lin(ctx, hidden2, w("mtdec.projects_y.weight"),
                             w("mtdec.projects_y.bias"));        // {512,T,S}
        // flatten the (token, view) axes to one context sequence (the flat
        // order t + Nagg*s matches the rope tables' layout)
        y = ggml_reshape_3d(gctx, y, y->ne[0], y->ne[1] * y->ne[2], 1);
        for (int i = 0; i < 5; i++) {
            x = cross_block(ctx, "mtdec.blocks." + std::to_string(i), x, y);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, "pi3x_mtblk" + std::to_string(i));
#endif
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "pi3x_mtdec_out");
#endif
        // the ContextOnlyTransformerDecoder ends with its own linear_out
        // (512->512) BEFORE the metric head; omitting it gave metric 3.8x
        x = lin(ctx, x, w("mtdec.linear_out.weight"),
                w("mtdec.linear_out.bias"));
        return lin(ctx, x, w("mth.weight"), w("mth.bias"));    // {1,1,1}
    }

    bool build_graph() override {
        prepare_host_inputs_vggt(false, 0.1f);
        const size_t kNodes = 90000;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // static uv tables for the conv heads: level grids and the full
        // resolution; aspect ratio = image w/h (pi3x conv_head convention)
        const int dims[3] = {Wp, 2 * Wp, 4 * Wp};
        const int dys[3] = {Hp, 2 * Hp, 4 * Hp};
        const float ar = (float)W / (float)H;
        for (int i = 0; i < 3; i++) {
            host_uv[i] = uv_table(dims[i], dys[i], ar);
            in_uv[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dims[i],
                                          dys[i], 2, 1);
            ggml_set_input(in_uv[i]);
            in_uv_c[i] = in_uv[i];
        }
        host_uv[3] = uv_table(W, H, ar);
        in_uv[3] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 2, 1);
        ggml_set_input(in_uv[3]);
        in_uv_c[3] = in_uv[3];
        build_rope_rows_metric();
        in_cos_m = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 512 / nh_m, nh_m,
                                      Nagg * S, 1);
        in_sin_m = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 512 / nh_m, nh_m,
                                      Nagg * S, 1);
        ggml_set_input(in_cos_m);
        ggml_set_input(in_sin_m);
        return build_stage1_pi3x();
    }

    bool build_stage1_pi3x() {
        log_info("pi3x: creating graph inputs");
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);

        // ---- encoder + decoder: identical to pi3 (register concat, 36
        // alternating blocks, last-two-concat) ----
        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        ggml_tensor* patches = backbone_vggt(gctx, img);   // {C, P, S}
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(patches, "pi3x_patches");
#endif
        ggml_tensor* reg = w("dec.reg_token");
        ggml_tensor* reg_all = ggml_repeat(
            gctx, ggml_view_3d(gctx, reg, C, 5, 1, reg->nb[1], reg->nb[2], 0),
            ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, 5, S));
        ggml_tensor* tokens = ggml_concat(gctx, reg_all, patches, 1);
        ggml_tensor* h_penult = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* x;
            int T, B;
            if (i % 2 == 0) {
                x = tokens; T = Nagg; B = S;
            } else {
                x = ggml_reshape_3d(gctx, tokens, C, Nagg * S, 1);
                T = Nagg * S; B = 1;
            }
            x = block_v(gctx, x, "dec." + std::to_string(i), C, true,
                        in_cos_v, in_sin_v, T, B);
            if (i % 2 == 1) x = ggml_reshape_3d(gctx, x, C, Nagg, S);
            tokens = x;
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 4)
                dump_node(tokens, ("pi3x_dec" + std::to_string(i)).c_str());
#endif
            if (i == m->meta.aa_depth - 2) h_penult = tokens;
        }
        ggml_tensor* hidden2 = ggml_concat(gctx, h_penult, tokens, 0);
        ggml_set_output(hidden2);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(hidden2, "pi3x_hidden2");
#endif

        // ---- heads ----
        ggml_tensor* pt = transformer_decoder(gctx, hidden2, "pdec", 1024);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(pt, "pi3x_pdec_out");
#endif
        auto pxy_z = conv_head(gctx, pt, "phead", nullptr, 2);
        ggml_tensor* xy = pxy_z[0];                           // {W, H, 2, S}
        ggml_tensor* z = pxy_z[1];                            // {W, H, 1, S}
        ggml_tensor* zc = ggml_exp(
            gctx, ggml_clamp(gctx, z, -1e30f, 15.0f));
        ggml_tensor* xc = ggml_cont(gctx, ggml_view_4d(
            gctx, xy, xy->ne[0], xy->ne[1], 1, S, xy->nb[1], xy->nb[2],
            xy->nb[3], 0));
        ggml_tensor* yc = ggml_cont(gctx, ggml_view_4d(
            gctx, xy, xy->ne[0], xy->ne[1], 1, S, xy->nb[1], xy->nb[2],
            xy->nb[3], xy->nb[2]));
        out_local = ggml_concat(gctx,
                                ggml_concat(gctx, ggml_mul(gctx, xc, zc),
                                            ggml_mul(gctx, yc, zc), 2),
                                zc, 2);                        // {W, H, 3, S}

        ggml_tensor* cf = transformer_decoder(gctx, hidden2, "cdec", 1024);
        auto couts = conv_head(gctx, cf, "chead", nullptr, 1);
        out_confp = couts[0];                                  // {W, H, 1, S}

        ggml_tensor* cm = transformer_decoder(gctx, hidden2, "mdec", 512);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(cm, "pi3x_mdec_out");
#endif
        out_pose_raw = camera_head_pi3(gctx, cm);              // {12, 1, S}

        out_metric = metric_branch(gctx, hidden2);             // {1,1,1}
        ggml_set_output(out_local);
        ggml_set_output(out_confp);
        ggml_set_output(out_pose_raw);
        ggml_set_output(out_metric);

        const size_t kNodesV = 90000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_local);
        ggml_build_forward_expand(graph, out_confp);
        ggml_build_forward_expand(graph, out_pose_raw);
        ggml_build_forward_expand(graph, out_metric);
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("pi3x: graph allocation failed");
            return false;
        }
log_info("pi3x: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        // decoder rope tables: WITHOUT these the decoder attention runs
        // position-free (q_rope all zeros), which silently degrades every
        // block and explodes by hidden2 (the root cause of the pi3x
        // "rot 24.85deg stable" symptom)
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        for (int i = 0; i < 4; i++)
            ggml_backend_tensor_set(in_uv_c[i], host_uv[i].data(), 0,
                                    host_uv[i].size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_m, host_cos_m.data(), 0,
                                host_cos_m.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_m, host_sin_m.data(), 0,
                                host_sin_m.size() * sizeof(float));
        log_info("graph built: %d nodes (pi3x)", ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be.handle, graph);
        out.timing_ms["inference_total"] =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = fopen(dbg_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
        }
#endif
        const int Ho = H, Wo = W;
        auto fetch = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++)
                for (int hh = 0; hh < Ho; hh++)
                    for (int ww = 0; ww < Wo; ww++)
                        for (int c = 0; c < ch; c++)
                            dst[(((size_t)s * Ho + hh) * Wo + ww) * ch + c] =
                                tmp[(size_t)ww + (size_t)Wo * hh +
                                    (size_t)Wo * Ho * c +
                                    (size_t)Wo * Ho * ch * s];
        };
        // metric scale = exp(raw)
        float mraw = 0.0f;
        ggml_backend_tensor_get(out_metric, &mraw, 0, sizeof(float));
        out.metric_scale = std::exp(mraw);

        fetch(out_local, 3, out.local_points);
        for (size_t i = 0; i < out.local_points.size(); i++)
            out.local_points[i] *= out.metric_scale;   // official: local x metric

        fetch(out_confp, 1, out.conf);                 // continuous quality
        // raw camera params -> host SVD orthogonalization + 4x4 poses;
        // translations are converted to metric like the official forward
        out.pose_raw.resize((size_t)12 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)12 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            float pose16[16];
            pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
            pose16[3] *= out.metric_scale;
            pose16[7] *= out.metric_scale;
            pose16[11] *= out.metric_scale;
            for (int i = 0; i < 16; i++)
                out.camera_poses[(size_t)16 * s + i] = pose16[i];
        }
        // global points: camera_poses @ homogenize(local_points) (metric)
        out.world_points.assign((size_t)S * Ho * Wo * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int h = 0; h < Ho; h++) {
                for (int w2 = 0; w2 < Wo; w2++) {
                    const size_t o = (((size_t)s * Ho + h) * Wo + w2) * 3;
                    const float x = out.local_points[o];
                    const float y = out.local_points[o + 1];
                    const float z = out.local_points[o + 2];
                    for (int r = 0; r < 3; r++)
                        out.world_points[o + r] = R[r * 4 + 0] * x +
                                                  R[r * 4 + 1] * y +
                                                  R[r * 4 + 2] * z +
                                                  R[r * 4 + 3];
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_pi3x(
    "pi3x", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi3XImpl());
    });

static RegisterBuilder g_reg_vggt(
    "vggt", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::VGGTImpl());
    });

static RegisterBuilder g_reg_vggt_omega(
    "vggt_omega", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Impl());
    });

// -----------------------------------------------------------------
// The Pi4 builder (yyfz/Pi4, "pi^4: A Foundation Model for 4D Scene
// Geometry and Motion", general.architecture="pi4"). Grounded in the
// official sources (third_party/pi4-src, pi4/models/*.py):
//   * custom encoder (NOT DINOv2): patch_embed conv k16 s16 (3->1024),
//     5 prefix tokens, 18 blocks (LN eps 1e-5, NO qk-norm, residual_scales
//     2xC, GELU-erf MLP 4x); a PERIODIC 2D rotary on patch tokens only
//     (angles 2*pi*coord/periods from the checkpoint buffer, coords
//     (x+0.5,y+0.5)/max(Hp,Wp)*2-1; rotate pairs (i, i+32) -> a single
//     rope_apply(64) with rows [a|a], a = [ay(16)|ax(16)]); blocks 11/17
//     feed norm(patch tokens) concat -> projection Linear(2048->1024);
//   * geometry decoder: per-frame register tokens + 16 steps of
//     [frame_block (grid rope, T=5+P, B=S) | global_block (NO rope,
//     T=S*(5+P), B=1)], each with per-channel TimeGates
//     (Linear128->64->SiLU->Linear64->3072 + 1, per-channel attention /
//     feedforward / output scales) and residual_scales; readout block;
//   * camera head: projects(1024->768) + 2 blocks (grid rope, 12 heads,
//     no qk-norm, no residual_scales) + linear_out -> slice [5:] ->
//     2 CameraResidual (Linear-ReLU x3 + skip) -> token mean -> MLP ->
//     pose Linear(512->12) = [t(3)|rot(9) row-major]; the host reuses
//     pi3_svd_pose verbatim (identical normalize-rows/transposed-SVD
//     formula, verified against pi4.models.heads.camera.forward);
//   * metric head: learnable token + 2 CrossBlocks (cross-attn over ALL
//     patch tokens, q roped at the frame-0 patch-0 position) -> exp;
//   * point head per frame: ConvPyramid over the token grid with
//     aspect-ratio coordinate channels (channels fastest in torch (2,H,W)
//     == ne {W,H,2}), PixelShuffle(2) resamplers, GroupNorm(1) /
//     GroupNorm(C/32) residuals with REPLICATE-padded conv3x3;
//   * depth refiner per frame, 3 iterations: SparseUNet over the 4D grid
//     (row, col, zbin) with zbin = round(log_depth*256) - amin;
//     FlexGEMM semantics pinned to commit b2fadb29:
//       - submanifold conv3x3x3 = standard Conv3d offsets -1..+1 evaluated
//         at active sites only, out-of-grid neighbors contribute zero;
//       - SparsePool3d(2,2,mean) = per output voxel mean over its ACTIVE
//         members only (denominator = member count);
//       - SparseUpsample3d(2, nearest) = each target (skip) coordinate
//         copies its parent (r>>1, c>>1, z>>1).
//     The C++ graph expresses all three with host-computed slot indices +
//     ggml_get_rows (sentinel zero row) + ggml_mul_mat - no new ggml ops,
//     identical code path on CPU/CUDA/Vulkan. Sparse slots are (row, col,
//     z) triples keyed by a direct-address table; z-slot capacity per
//     (row,col) is kRefinerZSlots (8) with a fail-fast host check. The
//     official FlexGEMM builds a dynamic hashmap (unlimited z per cell);
//     8 slots cover real depth fields (logdepth 5% noise splits a pooled
//     cell into at most 3-4 z-bins) while keeping the direct-address
//     table static and graph-shape stable across iterations.
//   * output contract: pi3 family (camera_poses c2w 4x4 row-major via
//     SVD, local_points = [rays*depth | depth] so camera-z = depth,
//     sigmoid conf, world points) + metric scale like mapanything
//     (outputs are METRIC: translations/points x scale, .scale.bin keeps
//     the factor; matches the official save_visualization semantics).
//   * tracking (motion decoder / tracker / motion mask) is phase 2; its
//     weights are dropped by the converter.
struct VGGTRuntime::Pi4Impl : VGGTRuntime::Impl {
    static constexpr int kPrefixEnc = 5;   // encoder prefix tokens / frame
    static constexpr int kPrefixDec = 5;   // decoder register tokens / frame
    static constexpr int kRefinerZSlots = 8;  // z slots per (row,col), pooled levels
    int Nd = 0;                            // decoder tokens per frame (5 + P)
    // --f16-act encoder island: per-build cache of F16-cast small weights
    // (norm/bias/scales/prefix/rope tables). gctx is recreated every
    // iteration, so the cache MUST be cleared at build_main entry — the
    // cast nodes live in the old context. Keyed by the persistent weight
    // tensor pointer (wt entries survive rebuilds).
    mutable std::unordered_map<const ggml_tensor*, ggml_tensor*> w16cache;
    mutable std::unordered_map<const ggml_tensor*, ggml_tensor*> w16scache;
    // lev22 load-time F16 staging of island-only weights (see w16): the
    // tensor itself is retyped to F16 but KEEPS its F32 buffer/data until
    // finalize_f16_weights (those bytes are the cast source).
    mutable std::unordered_set<const ggml_tensor*> f16_staged;
    mutable std::unordered_set<const ggml_tensor*> f16_hw;   // pre-divided by kF16ActScale
    mutable bool weights_final = false;    // set once wbuf is compacted
    // MAPGGML_F16W_VERIFY=2: host snapshot of wbuf after finalize, re-checked
    // after the first inference (weights overwritten at run time?)
    std::vector<uint8_t> f16w_snap;
    std::unordered_map<const ggml_tensor*, size_t> f16w_off;

    // ---- graphs: main (enc+dec+heads) + per-frame point head (A) +
    // per-iteration refiner (B). A/B have their own context/galloc/graph;
    // their inputs live in their own ctx so ggml_backend_tensor_set can
    // refresh them per frame / per iteration.
    ggml_context* actx = nullptr;   // graph A inputs
    ggml_backend_buffer_t abuf = nullptr;
    ggml_gallocr_t agalloc = nullptr;
    ggml_cgraph* graph_a = nullptr;
    ggml_context* bctx = nullptr;   // graph B inputs (indices uploaded per iter)
    ggml_context* bctxg = nullptr;  // graph B compute-graph context
    ggml_backend_buffer_t bbuf = nullptr;
    ggml_gallocr_t bgalloc = nullptr;
    ggml_cgraph* graph_b = nullptr;
    int gb_caps[5] = {-1, -1, -1, -1, -1};  // persistent graph-B capacity per level
    // (survives free_graph_b; rebuilt only when n_alive exceeds capacity, so
    // the shrinking refiner active sets reuse one static graph across iters)

    // graph B is built lazily on the first refiner iteration and rebuilt
    // only when an active set exceeds its capacity (gb_caps); widths are
    // fixed at capacity and unused slots are sentinel-padded on upload.
    void free_graph_b() {
        if (bgalloc) { ggml_gallocr_free(bgalloc); bgalloc = nullptr; }
        if (bbuf) { ggml_backend_buffer_free(bbuf); bbuf = nullptr; }
        if (bctxg) { ggml_free(bctxg); bctxg = nullptr; }
        if (bctx) { ggml_free(bctx); bctx = nullptr; }
        graph_b = nullptr;
        b_zbin0 = nullptr;   // lives in bctx (vk_conv0 kernel input)
        d_lp = d_cf = nullptr;   // lev21 epilogue outputs live in bctxg
        for (int l = 0; l < 5; l++) zero_row_b[l] = nullptr;   // live in bctx
        augcpy = false;
        for (int l = 0; l < 5; l++) aug16_b[l] = nullptr;
        for (int l = 0; l < 4; l++) aug32_b[l] = aug16u_b[l] = aug32u_b[l] = nullptr;
    }

    // main-graph outputs
    ggml_tensor* out_pose_raw4 = nullptr;  // {12, 1, S} raw [t|rot]
    ggml_tensor* out_scale = nullptr;      // {1, 1, 1} exp(scale logits)
    ggml_tensor* out_geom = nullptr;       // {C, P, S} decoder patch tokens
    ggml_tensor* out_motion = nullptr;     // {C, P, S} motion tokens (tracking)
    // ---- tracking head (phase 2): T0 static features + T1 RAFT iteration ----
    // T0: motion tokens -> proj + ConvPyramid(512,256,128,128)->128, images
    // -> RGBEncoder->128, fmap_conv(cat)->64 @ H/2; query-rotate the frame
    // axis, flatten to {64, N} (N = S*h2*w2) and build hidden0. T1: one
    // static iteration graph run 5x (host swaps flow/hidden + recomputes
    // the bilinear-warp gather indices from the current flow).
    ggml_context* t0ictx = nullptr; ggml_context* t0ctx = nullptr;
    ggml_cgraph* graph_t0 = nullptr;
    ggml_backend_buffer_t t0ibuf = nullptr; ggml_gallocr_t t0alloc = nullptr;
    ggml_tensor* t0_mtok = nullptr;    // {C, P, S} motion tokens input
    ggml_tensor* t0_order = nullptr;   // {S} i32 (s+q)%S rotation
    ggml_tensor* t0_feat = nullptr;    // {64, N} rotated flat features
    ggml_tensor* t0_ref = nullptr;     // {64, Npix} reference frame flat
    ggml_tensor* t0_hidden0 = nullptr; // {64, N}
    ggml_context* t1ictx = nullptr; ggml_context* t1ctx = nullptr;
    ggml_cgraph* graph_t1 = nullptr;
    ggml_backend_buffer_t t1ibuf = nullptr; ggml_gallocr_t t1alloc = nullptr;
    ggml_tensor* t1_flow = nullptr;    // {2, N} input flow
    ggml_tensor* t1_hidden = nullptr;  // {64, N} input hidden
    ggml_tensor* t1_widx[4] = {};      // {N} i32 bilinear corner rows
    ggml_tensor* t1_wwgt[4] = {};      // {1, N} bilinear corner weights
    ggml_tensor* t1_feat = nullptr;    // {64, N} static features
    ggml_tensor* t1_ref = nullptr;     // {64, Npix} static reference
    ggml_tensor* t1_pos = nullptr;     // {384, Pt, 1} interpolated pos rows
    ggml_tensor* t1_zero64 = nullptr;  // {64, 1} warp sentinel row
    ggml_tensor* t1_zero2 = nullptr;   // {2, 1} convex sentinel row
    ggml_tensor* t1_cidx[9] = {};      // {N} i32 static 3x3 neighbor rows
    ggml_tensor* t1_hidden_new = nullptr;  // {64, N}
    ggml_tensor* t1_flow_new = nullptr;    // {2, N}
    ggml_tensor* t1_up_flow = nullptr;     // {W, H, 2, S}
    ggml_tensor* t1_up_info = nullptr;     // {W, H, 2, S}
    int h2 = 0, w2 = 0, Npix = 0, Ntot = 0, Pt = 0;  // tracking grid sizes
    int cu_call_idx = 0;  // convex_upsample dump tag (0=flow call, 1=info)
    std::vector<float> trk_feat, trk_ref, trk_hidden, trk_flow;
    std::vector<int32_t> widx[4]; std::vector<float> wwgt[4];
    std::vector<int32_t> cidx[9]; std::vector<float> pos_rows;
#ifdef MAPGGML_ENABLE_DUMP
    // tracking dumps MUST NOT join the main-graph dbg_nodes (those are
    // flushed right after stage 1, before T0/T1 ever compute -> scratch
    // garbage). t0 flushed after the T0 compute, t1 per RAFT iteration.
    mutable std::vector<ggml_tensor*> t0_dbg;
    mutable std::vector<std::string> t0_dbg_names;
    mutable std::vector<ggml_tensor*> t1_dbg;
    mutable std::vector<std::string> t1_dbg_names;
#endif
    // ---- motion mask head (phase 2 p2s7): SINGLE-FRAME static graph ----
    // MotionMask.forward loops frames with batch=1 and zero cross-frame
    // coupling, so one fixed-shape graph (1024x1024 encoder input) runs S
    // times. Layouts: feature maps {W,H,C,1} (ggml conv convention, bytes
    // == torch (1,C,H,W)); Hiera tokens {C,N,1} channel-fastest (bytes ==
    // torch (1,H,W,C)). Window partition/unpartition are STATIC host index
    // tables (get_rows); padded window slots gather the zero row (official
    // pads AFTER norm1, so padding tokens are exact zeros in the softmax).
    ggml_context* mmictx = nullptr; ggml_context* mmctx = nullptr;
    ggml_cgraph* graph_mm = nullptr;
    ggml_backend_buffer_t mmibuf = nullptr; ggml_gallocr_t mmalloc = nullptr;
    ggml_tensor* mm_img = nullptr;    // {1024,1024,3,1} normalized RGB
    ggml_tensor* mm_mtok = nullptr;   // {1024,P,1} motion tokens per frame
    ggml_tensor* mm_pos = nullptr;    // {256,256,96,1} bicubic pos + tile
    ggml_tensor* mm_zero = nullptr;   // {768,1} zero row (padding sentinel)
    ggml_tensor* mm_pa = nullptr;     // partition 256/win8  {65536} i32
    ggml_tensor* mm_pb = nullptr;     // partition 128/win4  {16384}
    ggml_tensor* mm_pc = nullptr;     // partition 64/win14  {4900} pad70
    ggml_tensor* mm_pd = nullptr;     // partition 32/win7   {1225} pad35
    ggml_tensor* mm_ua0 = nullptr;    // unpartition 256/win8 {65536}
    ggml_tensor* mm_ua = nullptr;     // unpartition 128/win4 {16384}
    ggml_tensor* mm_ub = nullptr;     // unpartition 64/win2  {4096}
    ggml_tensor* mm_uc = nullptr;     // unpartition 64/win14 {4096} crop
    ggml_tensor* mm_ud = nullptr;     // unpartition 32/win7  {1024} crop
    ggml_tensor* mm_out = nullptr;    // {W,H,1,1} mask logits
    std::vector<float> mm_pos_rows;
    std::vector<int32_t> mm_pidx[4], mm_uidx[5];
#ifdef MAPGGML_ENABLE_DUMP
    mutable std::vector<ggml_tensor*> mm_dbg;
    mutable std::vector<std::string> mm_dbg_names;
#endif
    // graph A outputs (per frame)
    ggml_tensor* a_rays_ld = nullptr;      // {W, H, 3, 1} [dx, dy, log_depth]
    ggml_tensor* a_conf = nullptr;         // {W, H, 1, 1} raw conf logits
    ggml_tensor* a_cond = nullptr;         // {Wp, Hp, 512, 1} refiner condition
    // lev18a zero-copy (device-resident) hand-offs; only built when zc()
    ggml_tensor* a_cond_t = nullptr;        // {512, Hp*Wp} a_cond, slot-major
    ggml_tensor* a_geom = nullptr;          // {C, P*S} alias of the main graph's out_geom
    ggml_tensor* a_idx = nullptr;           // {P} I32 view slice of a_geom (get_rows)
    std::vector<int> a_idx_host;            // 0..P*S-1, constant
    // graph B output
    ggml_tensor* b_residual = nullptr;     // {1, N0} log-depth residual

    // lev20 device-side geometry glue (dg). Without it the host sits in the
    // refiner loop: per view it reads the point-head planes back, splits
    // them, computes the coarse log-depth (exp -> clamp -> log), uploads ld
    // to the index kernels, reads every iteration's residual back, adds it
    // on the host and re-uploads, then exponentiates into local_points
    // (~9 ms/frame on both GPU backends; the official forward keeps all of
    // that on device, ~0.7 ms). With dg the live log-depth tensor g_ld never
    // leaves the device:
    //   graph A tail  (C0): g_ld = log(clamp_min(exp(plane2), 1e-6))
    //   index kernels      read g_ld / the ray planes of a_rays_ld directly
    //   graph B tail  (C1): g_ld += residual      (official log_depth + res)
    //   graph D             : {4, N0} = pixel-interleaved
    //                        [rx*d*s, ry*d*s, d*s, sigmoid(conf)] per pixel,
    //                        read back ONCE per view (d = exp(g_ld), s = scale)
    // LAYOUT (iron rule #4): g_ld {1, N0}, flat n = w + W*h (pixel index);
    // a_rays_ld {W, H, 3, 1} planes x | y | log_depth, each n-fastest; the
    // {4, N0} readback is pixel-interleaved [x,y,z,conf] at 4n + c;
    // out.local_points takes xyz verbatim (torch (H,W,3) C-order) and
    // out.conf is pixel-major.
    // NUMERICS: exp/log/sigmoid move from libm to the GPU math libs (CUDA
    // expf/logf, Vulkan exp2/log2-based shaders), so log-depth picks up ~1 ulp
    // jitter -> a few pixels land on another z-bin; depth/points/conf are no
    // longer bit-identical to the host path (poses/scale untouched). The
    // gate (not md5) is the acceptance; the host path stays as the control.
    // A device index-path failure mid-frame falls back to the host loop;
    // dg_host_fallback() materializes the host copies first.
    // MAPGGML_NO_DEVGLUE=1 restores the host loop (same-binary A/B ctrl).
    bool dg_on = false;                    // build-time decision (graph shape)
    bool dg_host_fallback(std::vector<float>& ld, std::vector<float>& rx,
                          std::vector<float>& ry,
                          std::vector<float>& raysld,
                          std::vector<float>& confp, int s, VGGTOutputs& out);
    ggml_tensor* g_ld = nullptr;           // {1, N0} live log-depth (actx/abuf)
    ggml_tensor* d_out = nullptr;          // {4, N0} graph-D output
    // lev21 epilogue-in-graph-B: the graph-D math moves to the tail of
    // graph B (rebuilt with it), emitting the two tensors in their FINAL
    // host layouts so the readbacks land straight in VGGTOutputs (no
    // {4,N0} staging buffer, no scatter loop) and graph D -- one graph
    // launch per view, VK ~1.3 ms / CUDA ~0.6 ms of host record+submit for
    // 52 us of GPU work (GGML_VK_PERF_LOGGER) -- is gone entirely.
    //   d_lp {3, N0}: concat(x, y, z, dim 0) of three {1, N0} rows. A
    //     concat along ne0 of single-row tensors is PIXEL-INTERLEAVED
    //     (result[i,n] = src_i[0,n] -> flat 3n + c), i.e. exactly
    //     out.local_points for view s (torch (H,W,3) C-order, n = w + W*h).
    //   d_cf {1, N0}: sigmoid(conf logits), pixel-major == out.conf.
    // The tail runs on EVERY refiner iteration (3x ~50 us of redundant GPU
    // work); only the last iteration's values are read, and they are
    // bit-identical to graph D reading g_ld after graph B: C1 (ld += res)
    // precedes the tail on the same stream. MAPGGML_NO_EPILOG=1 restores
    // graph D (same-binary A/B control).
    ggml_tensor* d_lp = nullptr;           // {3, N0} epilogue output (bctxg)
    ggml_tensor* d_cf = nullptr;          // {1, N0} epilogue output (bctxg)
    bool epi() const {
        static const bool off = getenv("MAPGGML_NO_EPILOG") != nullptr;
        return !off;
    }
    ggml_tensor* dg_alias(ggml_context* ctx, const ggml_tensor* base,
                          int64_t off_bytes) const;
    ggml_tensor* dg_scale(ggml_context* ctx) const;
    void build_epilogue(ggml_context* gc);
    bool build_graph_d();
    bool devglue();
    ggml_context* dctx = nullptr;          // graph-D view tensors (no alloc)
    ggml_context* dctxg = nullptr;        // graph-D compute context
    ggml_gallocr_t dgalloc = nullptr;
    ggml_cgraph* graph_d = nullptr;

    // graph A inputs
    ggml_tensor* a_tok = nullptr;          // {C, P, 1} frame tokens
    ggml_tensor* a_uv[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    // graph B inputs
    ggml_tensor* b_feat = nullptr;         // {3, N0} [dx, dy, log_depth] slots
    ggml_tensor* b_cond = nullptr;         // {Wp, Hp, 512, 1}
    ggml_tensor* b_idx[5];                // submconv im2col neighbor slots {cap*27}
    ggml_tensor* b_zbin0 = nullptr;       // {N0} level-0 z-bins (vk_conv0 input)
    ggml_tensor* b_pool_idx[4][8];         // pool member slots
    ggml_tensor* b_pool_inv[4];            // {1, cap} 1/count per output slot
    ggml_tensor* b_up_idx[4];              // target -> parent slots
    ggml_tensor* b_cond_idx = nullptr;     // bottleneck condition slots
    ggml_tensor* zero_row_b[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    // lev23 sentinel-padded activations (CUDA only, see aug_cpy): f16 conv
    // sources / f32 pool sources per level {C_l, al(l)+1}; the up path's
    // gather source has the NEXT level's width {C_lt, al(lt+1)+1}, so it owns
    // separate buffers (sharing would move the zero row under the other use).
    bool augcpy = false;
    ggml_tensor* aug16_b[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* aug32_b[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* aug16u_b[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* aug32u_b[4] = {nullptr, nullptr, nullptr, nullptr};

    // host scratch for build_refiner_indices (rebuilt per frame per iter).
    // (r, c, z) -> slot lookup: the official FlexGEMM neighbour cache uses
    // a hashmap because the number of distinct z values per (row, col) is
    // data-dependent (depth edges pool into many z-bins). The z domain is
    // nonetheless BOUNDED, so a direct-address table covers every possible
    // cell; a per-build generation stamp replaces both clearing and hashing
    // (measured: the unordered_map version cost ~250 ms/iteration in
    // refiner_host_idx, ~25% of CUDA end-to-end).
    // Level 0 needs no table at all (dense pixel grid, direct bin probe).
    // The per-level z domain is SHRUNK to the actual bin span: level-l z
    // values are level-0 bins >> l, so zdom[l] = (bmax-bmin >> l) + 1
    // covers every reachable cell. Cells beyond it were never addressable
    // (same bounds check), so slot numbering and every lookup stay
    // bit-identical while the table drops from Hl*Wl*1024 (512 MB at
    // level 1 for 512x512) to L3-resident sizes — the random first-touch
    // writes and the 27-neighbor find_slot probes were DRAM/TLB-bound.
    static constexpr int kRefinerZDomain = 1024;  // hard cap (span > e^4)
    struct DACell { uint32_t gen; int slot; };
    std::vector<DACell> da_table[5];   // levels 1-4, sized Hl*Wl*zdom[l]
    int zdom[5] = {0, 0, 0, 0, 0};     // per-level z domain (set per build)
    uint32_t da_gen = 0;
    std::vector<int> slot_r[5], slot_c[5], slot_z[5];   // per-slot coordinates
    std::vector<int> pool_cnt;                          // per-slot member count
    std::vector<int> bins_scratch;
    int host_bmin = 0, host_bmax = 0;  // raw-bin extremes of the last slots build (probe reference)
    int n_alive[5] = {0, 0, 0, 0, 0};
    // host index buffers (filled by build_refiner_indices, uploaded by
    // upload_refiner_indices once graph B has been sized to n_alive)
    std::vector<int> ref_pidx[4][8];     // pool member slots (sentinel = gb_caps[l])
    std::vector<float> ref_pinv[4];      // 1/count per pooled slot
    std::vector<int> ref_conv[5];        // submconv im2col indices [t*27+k] (sentinel = capacity)
    std::vector<int> ref_up[4];          // nearest-upsample parent slots
    std::vector<int> ref_cond;           // bottleneck condition gather
    std::vector<float> ref_feat;         // {3, N0} [rays_x | rays_y | log_depth]
    std::vector<float> host_cond;        // {Wp, Hp, 512} refiner condition (per frame)
    // Host index buffers are pre-padded to capacity by fill_refiner_indices,
    // so upload_refiner_indices is ONE tensor_set per input (each set is a
    // full cudaMemcpyAsync+streamSynchronize round trip).
#ifdef MAP_CUDA_HOSTPIN
    // Page-lock the big per-iteration upload sources in place: pageable
    // cudaMemcpyAsync stages through an internal pinned bounce buffer at
    // ~half DMA bandwidth. Re-registration follows vector reallocation.
    struct PinnedHost {
        void* p = nullptr;
        size_t n = 0;
        void pin(void* data, size_t bytes) {
            if (p == data && n == bytes) return;
            unpin();
            if (cudaHostRegister(data, bytes, cudaHostRegisterDefault) ==
                cudaSuccess) {
                p = data;
                n = bytes;
            }
        }
        void unpin() {
            if (p) cudaHostUnregister(p);
            p = nullptr;
            n = 0;
        }
        ~PinnedHost() { unpin(); }
    };
    PinnedHost pin_conv0, pin_feat;
    // the remaining index sources are pageable by default; pin them too so
    // the batched async upload runs at full DMA bandwidth (no bounce buffer)
    PinnedHost pin_pidx[4][8], pin_pinv[4], pin_convp[4], pin_up[4], pin_cond;
#endif
    // fine-grained host-phase accumulators (reset each run, reported as
    // refiner_idx_* / refiner_fill_* timing keys)
    double ms_up_cond = 0.0;
    double ms_idx_bins = 0.0, ms_idx_lvl0 = 0.0, ms_idx_pool = 0.0;
    double ms_vk_fill = 0.0;  // S5: device fill wall time, summed over iterations
    double ms_fill_pool = 0.0, ms_fill_conv0 = 0.0, ms_fill_convp = 0.0,
           ms_fill_up = 0.0, ms_fill_feat = 0.0;

    // lev13 vk-4: Vulkan level-0 conv indices on device (patch 0014). The
    // upload microbench (tests/upload_vk_bench.cpp) falsified the per-call
    // overhead hypothesis — tensor_set is bandwidth-bound (~10.8 GB/s) —
    // so the lever is BYTES: level 0 is dense, its 27-way probe is a pure
    // function of the 1 MB z-bin array, replacing the 28 MB index upload
    // (53% of the refiner upload traffic) + the host conv0 fill.
    // MAPGGML_NO_VKCONV0=1 restores the host path (same-binary A/B ctrl).
    bool vk_conv0() const {
        static const bool off = getenv("MAPGGML_NO_VKCONV0") != nullptr;
        return be.name.rfind("Vulkan", 0) == 0 && !off;
    }
#ifdef MAP_USE_VULKAN
    // lev14 Gap1 S1 (patch 0016): device-bins shadow probe switch (debug
    // only; the probe inputs live in the vkpool scratch). Same-binary A/B:
    // unset env = production path.
    bool vk_bins_probe() const {
        static const bool on = getenv("MAPGGML_VKBINS_DEBUG") != nullptr;
        return on && be.name.rfind("Vulkan", 0) == 0;
    }
    // run the device bins and compare against bins_scratch/host_bmin/bmax
    void vk_bins_shadow(const std::vector<float>& ld);
    // lev14 Gap1 S2/S3 (patch 0017/0018): device-pool SHADOW probe switch
    // (debug only). Under MAPGGML_VKPOOL_DEBUG=1 the device runs the FULL
    // 4-level pool chain (ggml_vk_refiner_pool_chain, one submit + 2 fences)
    // and the host compares every level's slot coords, n_alive, pool_cnt and
    // the 8 pool member indices slot by slot against the host tables.
    // Zero production footprint: unset env = host path only.
    bool vk_pool_probe() const {
        static const bool on = getenv("MAPGGML_VKPOOL_DEBUG") != nullptr;
        return on && be.name.rfind("Vulkan", 0) == 0;
    }
    // lev14 Gap1 S5: PRODUCTION device-side refiner index build (bins ->
    // 4-level chain -> fill, patches 0016-0019): the host slots / fill /
    // upload phases (~78 ms/frame) are replaced by kernels writing the
    // graph-B index inputs directly; the host receives only two small
    // readbacks per iteration ({bmin, bmax} -> zdom, then 4 x n_alive for the
    // capacity decision). Indices are bit-identical to the host path (S1-S4
    // evidence), so the model output is unchanged. The shadow probes force
    // the host path (they need it as the reference).
    // MAPGGML_NO_VK_IDX=1 restores the host path (A/B ctrl, same binary).
    // A scratch allocation failure latches the host path (vk_scratch).
    bool vk_idx_enabled() {
        static const bool off = getenv("MAPGGML_NO_VK_IDX") != nullptr;
        return be.name.rfind("Vulkan", 0) == 0 && !off && !vkpool.failed &&
               !vk_pool_probe() && !vk_bins_probe();
    }
    // lev21 lever 3 (patch 0021): fuse the two sync points around the bins
    // pass (reducer-init upload + bminmax readback) and the n_all readback
    // into the kernels' own submits. The production slots phase fenced 6x
    // per refiner iteration: [init upload] [bins] [bminmax get] [chain]
    // [n_all get] [fill]; with this ON it is 4: [bins+init+get] [chain+get]
    // [fill] (+ the graph-B compute's own submit). DEFAULT-ON; the kernels,
    // their bytes and the order of every host-visible value are unchanged.
    // MAPGGML_NO_VKFUSE=1 restores the 6-fence protocol (same-binary A/B).
    bool vk_fuse() const {
        static const bool off = getenv("MAPGGML_NO_VKFUSE") != nullptr;
        return !off;
    }
    // dedicated device buffers, allocated ONCE at the hard cap (4 tables of
    // Rh[l]*Rw[l]*1024 I32 = 274 + 69 + 17 + 4 MB at 518x518): NOT graph-B
    // inputs, so a graph-B rebuild never reallocates them (pitfall #22:
    // gen-stamped direct-address tables are allocated once). ld / bins /
    // bminmax live here too (S5): they must survive graph-B rebuilds and exist
    // BEFORE the first build (the slot phase runs first).
    struct VkPoolProbe {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *da[4] = {}, *xyz[4] = {}, *cnt[4] = {}, *pidx[4] = {}, *n[4] = {};
        ggml_tensor *bsum = nullptr, *boff = nullptr, *flags = nullptr;
        ggml_tensor *pcnt = nullptr;  // S4: {N0} shared pool_cnt mirror (chain out)
        // lev18b: the four n[l] counters live in ONE tensor n_all, each in its
        // own 16-byte slot (n[l] = byte offset 16*l; the chain kernel binds
        // every n[l] as a storage buffer, which must be aligned), so run()
        // reads them with ONE readback instead of four fence+staging round
        // trips per refiner iteration.
        ggml_tensor *n_all = nullptr;  // {16} I32 [n0 @0 | n1 @4 | n2 @8 | n3 @12]
        ggml_tensor *ld = nullptr, *bins = nullptr, *bminmax = nullptr;  // S5: {N0} F32 / {N0} I32 / {2} I32
        double ms = 0.0;  // accumulated device wall time (upload+bins+chain+readback)
        double ms_fill = 0.0;  // S4: device fill wall time, summed over iterations
        bool failed = false;   // S5: alloc failed -> stay on the host path
        ~VkPoolProbe() { free(); }
        void free() {
            if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            for (int l = 0; l < 4; l++) da[l] = xyz[l] = cnt[l] = pidx[l] = n[l] = nullptr;
            bsum = boff = flags = pcnt = nullptr;
            ld = bins = bminmax = n_all = nullptr;
        }
        // returns false on allocation failure (caller disables the probe)
        bool ensure(ggml_backend_t backend, int N0, const int64_t cells[4]);
    } vkpool;
    std::vector<int> host_pool_l[4];  // pool_cnt snapshot of every level (right after its pool iteration)
    // S5 shared helpers: allocate the scratch once (false on failure) and
    // fill the chain / fill_io parameter structs from the current state
    bool vk_scratch();
    void vk_chain_params(ggml_vk_refiner_chain_params& cp,
                         ggml_vk_refiner_chain_level (&lv)[4], const int zd[5]);
    void vk_fill_setup(ggml_vk_refiner_fill_io& f);
    // run the device 4-level chain and compare against the host tables
    void vk_pool_shadow(const std::vector<float>& ld);
    // lev14 Gap1 S4 (patch 0019): index-fill SHADOW probe switch (debug only;
    // requires MAPGGML_VKPOOL_DEBUG=1 because it consumes the chain's outputs).
    // Under MAPGGML_VKFILL_DEBUG=1 the device fills the PRODUCTION graph-B
    // index inputs (b_idx / b_pool_idx / b_pool_inv / b_up_idx /
    // b_cond_idx / b_feat) via ggml_vk_refiner_fill; they are read back and
    // compared byte-for-byte with the host fill_refiner_indices arrays, then
    // the regular upload overwrites them (identical bytes if IDENTICAL), so
    // the model output is untouched. Unset env = zero footprint.
    bool vk_fill_probe() const {
        static const bool on = getenv("MAPGGML_VKFILL_DEBUG") != nullptr;
        return on && vk_pool_probe();
    }
    void vk_fill_shadow(const std::vector<float>& ld);
    // S5 production path (see vk_idx_enabled)
    bool vk_refiner_slots(const std::vector<float>& ld);  // bins + chain + readbacks
    bool vk_refiner_bins(const std::vector<float>& ld);   // ld upload -> bins -> zdom
    bool vk_refiner_chain();                             // chain -> n_alive[1..4]
    void vk_refiner_fill();                               // graph-B inputs on device
#endif

#ifdef MAP_USE_CUDA
    // lev6: device-side refiner index build. The host slot/fill/upload phases
    // (~73 ms/frame on CUDA) are replaced by kernels writing the graph-B input
    // tensors directly. Device scratch is allocated once at the hard cap (N0
    // slots / Hl*Wl*1024 cells); the addressed prefix shrinks with zdom.
    // MAPGGML_NO_GPU_IDX=1 restores the host path (A/B ctrl, same binary).
    bool gpu_idx_enabled() const {
        static const bool off = getenv("MAPGGML_NO_GPU_IDX") != nullptr;
        return be.name.rfind("CUDA", 0) == 0 && !off;
    }
    struct GpuIdxScratch {
        bool alloc = false;
        // lev19: device rx/ry hold the current view's planes (see
        // gpu_refiner_slots); cleared when a view writes new rx/ry
        bool xy_valid = false;
        float *ld = nullptr, *rx = nullptr, *ry = nullptr;
        int *bins = nullptr, *pool_cnt = nullptr, *n_alive = nullptr,
            *bminmax = nullptr;
        int *slot_r[5] = {}, *slot_c[5] = {}, *slot_z[5] = {};
        int *da_slot[4] = {};
        int *ft[4] = {}, *ft_keys[4] = {}, *ft_vals[4] = {},
            *ft_count = nullptr;
        void *cub_temp = nullptr;
        size_t cub_temp_bytes = 0;
        void ensure(int N0, const int Hl[5], const int Wl[5]);
        void release();
        ~GpuIdxScratch() { release(); }
    } gidx;
    // phase 1+2: bins + pool, read back zdom + n_alive (host capacity decision)
    bool gpu_refiner_slots(const std::vector<float>& ld,
                           const std::vector<float>& rx,
                           const std::vector<float>& ry);
    // phase 3: fill graph-B index/feature inputs (caps finalized)
    void gpu_refiner_fill();
#endif

    int find_slot(int l, int r, int c, int z) const {
        if (r < 0 || r >= Hl[l] || c < 0 || c >= Wl[l] ||
            z < 0 || z >= zdom[l]) return -1;
        if (l == 0) {
            // dense pixel grid: slot = pixel index iff its bin matches
            // (same semantics as the old level-0 hashmap, no table)
            const int p = r * W + c;
            return slot_z[0][p] == z ? p : -1;
        }
        const DACell& cell =
            da_table[l][((size_t)r * Rw[l] + c) * zdom[l] + z];
        return cell.gen == da_gen ? cell.slot : -1;
    }

    // host tables (rope rows / pyramid coords)
    std::vector<float> host_cos_enc, host_sin_enc;      // {dh, nh, Nenc, S}
    std::vector<float> host_cos_fy, host_sin_fy;        // frame rope y {32, nh, Nd, S}
    std::vector<float> host_cos_fx, host_sin_fx;        // frame rope x
    std::vector<float> host_cos_my, host_sin_my;        // camera rope y {32, 12, Nd, S}
    std::vector<float> host_cos_mx, host_sin_mx;        // camera rope x
    std::vector<float> host_cos_sy, host_sin_sy;        // metric k rope y {32, 12, S*P, 1}
    std::vector<float> host_cos_sx, host_sin_sx;        // metric k rope x
    std::vector<float> host_cos_qy, host_sin_qy;        // metric q rope y {32, 12, 1, 1}
    std::vector<float> host_cos_qx, host_sin_qx;        // metric q rope x
    std::vector<float> host_uv[5];                      // pyramid coords {Wl, Hl, 2}
    double build_ms_a = 0.0, build_ms_b = 0.0;

    // sparse slot geometry (host, rebuilt per frame per iteration)
    int N0 = 0;                          // level-0 slots = H*W
    int Hl[5], Wl[5];                    // grid dims per level (H/2^l)
    int Rh[5], Rw[5];                    // reachable dims per level (ceil(H/2^l))

    // main-graph rope/input tensors (see build_main)
    ggml_tensor* in_cos_enc = nullptr;   // {dh, nh, Nenc, S} periodic rotary
    ggml_tensor* in_sin_enc = nullptr;
    ggml_tensor* in_cos_fy = nullptr;    // decoder grid rope y {32, nh, Nd, S}
    ggml_tensor* in_sin_fy = nullptr;
    ggml_tensor* in_cos_fx = nullptr;
    ggml_tensor* in_sin_fx = nullptr;
    ggml_tensor* in_cos_my = nullptr;    // camera rope y {32, 12, Nd, S}
    ggml_tensor* in_sin_my = nullptr;
    ggml_tensor* in_cos_mx = nullptr;
    ggml_tensor* in_sin_mx = nullptr;
    ggml_tensor* in_cos_sy = nullptr;    // metric k rope y {32, 12, S*P, 1}
    ggml_tensor* in_sin_sy = nullptr;
    ggml_tensor* in_cos_sx = nullptr;
    ggml_tensor* in_sin_sx = nullptr;
    ggml_tensor* in_cos_qy = nullptr;    // metric q rope y {32, 12, 1, 1}
    ggml_tensor* in_sin_qy = nullptr;
    ggml_tensor* in_cos_qx = nullptr;
    ggml_tensor* in_sin_qx = nullptr;
    ggml_tensor* in_one4 = nullptr;      // {1,1,1,1} 1.0f for the TimeGates +1
    ggml_tensor* in_eps4 = nullptr;      // {1,1,1,1} 1e-5f for gn_vk (lev13)

#ifdef MAPGGML_ENABLE_DUMP
    void dump_node(ggml_tensor* t, const std::string& name) const {
        ggml_set_output(t);
        dbg_nodes.push_back(t);
        dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + name + ".bin");
    }
#endif

    // ---------- rope tables ----------
    // Encoder periodic rotary: rows (T, dh) with row = [a | a],
    // a = [sin/cos(ay_j) j<16 | sin/cos(ax_j) j<16],
    // ay = 2*pi*cy/periods[j] with cy = (y+0.5)/max(Hp,Wp)*2-1 and the
    // CHECKPOINT periods buffer (f32; recomputing shifts every angle).
    // Prefix tokens keep identity rows (cos=1, sin=0): pi4 applies the
    // rotary ONLY to the patch tokens (prefix = token_count - hw).
    void build_rope_rows_pi4_encoder(int Hp, int Wp, const float* periods,
                                     std::vector<float>& cos_out,
                                     std::vector<float>& sin_out) {
        const int dh = C / nh;                     // 64
        const int grid = Hp * Wp;
        const int T = kPrefixEnc + grid;
        const double mx = (double)std::max(Hp, Wp);
        cos_out.assign((size_t)T * dh, 0.0f);
        sin_out.assign((size_t)T * dh, 0.0f);
        for (int t = 0; t < T; t++) {
            float* crow = &cos_out[(size_t)t * dh];
            float* srow = &sin_out[(size_t)t * dh];
            if (t < kPrefixEnc) {
                for (int j = 0; j < dh; j++) crow[j] = 1.0f;  // identity
                continue;
            }
            const int pt = t - kPrefixEnc;
            const int py = pt / Wp, px = pt % Wp;
            const double cy = ((double)py + 0.5) / mx * 2.0 - 1.0;
            const double cx = ((double)px + 0.5) / mx * 2.0 - 1.0;
            // a = [ay(16) | ax(16)] tiled twice over dh=64
            for (int j = 0; j < dh / 4; j++) {
                const double ay = 2.0 * M_PI * cy / (double)periods[j];
                const double ax = 2.0 * M_PI * cx / (double)periods[j];
                const double vals[4] = {ay, ax, ay, ax};
                for (int k = 0; k < 4; k++) {
                    crow[j + k * (dh / 4)] = (float)std::cos(vals[k]);
                    srow[j + k * (dh / 4)] = (float)std::sin(vals[k]);
                }
            }
        }
    }

    // Pi4 grid_rope (layers.py): frequencies 100^(-2j/32) (== pi3 rope100),
    // integer positions (+1 base, prefix 5 rows at 0). Per 32-dim HALF the
    // rotate pairs are (i, i+16) with rows [a(16)|a(16)]; the y half (dims
    // 0..31) uses the row coord, the x half (dims 32..63) the col coord.
    // Expressed with two rope_apply(32) calls; table rows are per-token
    // cos/sin of length 32 (tiled), replicated across heads by the caller.
    void build_grid_rope_half(int Hp, int Wp, int prefix_rows, int axis,
                              std::vector<float>& cos_out,
                              std::vector<float>& sin_out) {
        const int h32 = 32;                        // half width (dh 64 / 2)
        const int grid = Hp * Wp;
        const int T = prefix_rows + grid;
        cos_out.assign((size_t)T * h32, 0.0f);
        sin_out.assign((size_t)T * h32, 0.0f);
        for (int t = 0; t < T; t++) {
            const int coord = (t < prefix_rows)
                                  ? 0
                                  : ((axis == 0 ? (t - prefix_rows) / Wp
                                                : (t - prefix_rows) % Wp) + 1);
            float* crow = &cos_out[(size_t)t * h32];
            float* srow = &sin_out[(size_t)t * h32];
            for (int j = 0; j < h32 / 2; j++) {
                const double a = (double)coord * std::pow(100.0, -(double)j / 16.0);
                // [a(16) | a(16)] tiled across the 32-wide half
                crow[j] = crow[j + h32 / 2] = (float)std::cos(a);
                srow[j] = srow[j + h32 / 2] = (float)std::sin(a);
            }
        }
    }

    // Replicate a per-token 32-wide table across the head axis to the
    // {h32, nh, T, B} layout rope_apply consumes (row = (s*nh+t)*nh+h).
    static void spread_heads(int h32, int heads, int T, int B,
                             const std::vector<float>& tok_rows,
                             std::vector<float>& out) {
        out.assign((size_t)h32 * heads * T * B, 0.0f);
        for (int b = 0; b < B; b++)
            for (int t = 0; t < T; t++)
                for (int h = 0; h < heads; h++) {
                    float* dst = &out[(((size_t)b * T + t) * heads + h) * h32];
                    memcpy(dst, &tok_rows[(size_t)t * h32], h32 * sizeof(float));
                }
    }

    // ---------- shared blocks ----------
    // lev17: pi4-only LEAN rotary (the base-class rope_apply stays untouched
    // for the other builders). Same arithmetic, same op order -> bit-identical
    // outputs; only the copies go:
    //   LAYOUT x2d {dh, R} (R = nh*T*B flattened in memory order), row = one
    //   head-row; x1 = dims [0, dh/2), x2 = dims [dh/2, dh) as STRIDED views
    //   (row stride dh*4 bytes, no cont), same for the c1/s1 table halves.
    //   a = x1*c1 - x2*s1 ;  b = x2*c1 + x1*s1 ;  out row = [a | b]
    // The table rows are tiled halves by construction ([a|a], [a|a|a|a]), so
    // the first half equals the second and c1/s1 serve both a and b (the old
    // code also used only c1/s1). rope_apply spent 12 cont + 8 mul + 2 sub +
    // 2 add + 3 concat + 1 cont = 28 submitted nodes per call, ~3200 of the
    // main graph's 6950; this is 7.
    bool lean_rope() const {
        static const bool off = getenv("MAPGGML_NO_LEANROPE") != nullptr;
        return !off;
    }
    // x2d/c2d/s2d: 2-D {dh, R} (views allowed), returns {dh, R} contiguous
    ggml_tensor* rope_half(ggml_context* ctx, ggml_tensor* x2d, int dh,
                           ggml_tensor* c2d, ggml_tensor* s2d) const {
        const int64_t half = dh / 2;
        const int64_t R = x2d->ne[1];
        ggml_tensor* x1 = ggml_view_2d(ctx, x2d, half, R, x2d->nb[1], 0);
        ggml_tensor* x2 = ggml_view_2d(ctx, x2d, half, R, x2d->nb[1],
                                      half * ggml_type_size(x2d->type));
        ggml_tensor* c1 = ggml_view_2d(ctx, c2d, half, R, c2d->nb[1], 0);
        ggml_tensor* s1 = ggml_view_2d(ctx, s2d, half, R, s2d->nb[1], 0);
        // out rows: [x1*c1 - x2*s1 | x2*c1 + x1*s1]
        ggml_tensor* a = ggml_sub(ctx, ggml_mul(ctx, x1, c1),
                                  ggml_mul(ctx, x2, s1));
        ggml_tensor* b = ggml_add(ctx, ggml_mul(ctx, x2, c1),
                                  ggml_mul(ctx, x1, s1));
        return ggml_concat(ctx, a, b, 0);                    // {dh, R} contiguous
    }
    // {dh, nh, T, B} -> {dh, nh, T, B}: the concat output is already
    // contiguous, so the trailing reshape is free (rope_apply cont()'d again)
    ggml_tensor* rope_lean(ggml_context* ctx, ggml_tensor* x, int dh,
                            ggml_tensor* cos_rows, ggml_tensor* sin_rows) const {
        const int64_t R = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, dh, R);
        ggml_tensor* c2d = ggml_reshape_2d(ctx, cos_rows, dh, R);
        ggml_tensor* s2d = ggml_reshape_2d(ctx, sin_rows, dh, R);
        return ggml_reshape_4d(ctx, rope_half(ctx, x2d, dh, c2d, s2d),
                               x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    }
    // grid rope over a {dh=64, nh, T, B} tensor: two rope half-rotations
    // with independent y/x tables, concatenated back on ne0.
    //   x2d {64, R} row = one head-row; h1 = dims [0, 32) (y), h2 = dims
    //   [32, 64) (x) as strided views; table rows are per-token 32-wide.
    ggml_tensor* rope_grid(ggml_context* ctx, ggml_tensor* x,
                           ggml_tensor* cos_y, ggml_tensor* sin_y,
                           ggml_tensor* cos_x, ggml_tensor* sin_x) const {
        const int64_t R = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, x->ne[0], R);
        if (lean_rope()) {
            // lev17: no cont on the half views and none after the concat
            // (the old path copied both halves AND the joined tensor)
            ggml_tensor* cy2 = ggml_reshape_2d(ctx, cos_y, 32, R);
            ggml_tensor* sy2 = ggml_reshape_2d(ctx, sin_y, 32, R);
            ggml_tensor* cx2 = ggml_reshape_2d(ctx, cos_x, 32, R);
            ggml_tensor* sx2 = ggml_reshape_2d(ctx, sin_x, 32, R);
            ggml_tensor* h1 = ggml_view_2d(ctx, x2d, 32, R, x2d->nb[1], 0);
            ggml_tensor* h2 = ggml_view_2d(ctx, x2d, 32, R, x2d->nb[1],
                                          32 * ggml_type_size(x->type));
            ggml_tensor* ry = rope_half(ctx, h1, 32, cy2, sy2);
            ggml_tensor* rx = rope_half(ctx, h2, 32, cx2, sx2);
            return ggml_reshape_4d(ctx, ggml_concat(ctx, ry, rx, 0),
                                   x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
        }
        ggml_tensor* h1 = ggml_cont(ctx, ggml_view_2d(ctx, x2d, 32, R,
                                                      x2d->nb[1], 0));
        ggml_tensor* h2 = ggml_cont(ctx, ggml_view_2d(ctx, x2d, 32, R,
                                                      x2d->nb[1],
                                                      32 * ggml_type_size(x->type)));
        ggml_tensor* cy2 = ggml_reshape_2d(ctx, cos_y, 32, R);
        ggml_tensor* sy2 = ggml_reshape_2d(ctx, sin_y, 32, R);
        ggml_tensor* cx2 = ggml_reshape_2d(ctx, cos_x, 32, R);
        ggml_tensor* sx2 = ggml_reshape_2d(ctx, sin_x, 32, R);
        ggml_tensor* ry = rope_apply(ctx, h1, 32, cy2, sy2);
        ggml_tensor* rx = rope_apply(ctx, h2, 32, cx2, sx2);
        ggml_tensor* o = ggml_concat(ctx, ry, rx, 0);          // {64, R}
        return ggml_cont(ctx, ggml_reshape_4d(ctx, o, x->ne[0], x->ne[1],
                                              x->ne[2], x->ne[3]));
    }

    // Pi4 Attention: fused qkv (converter splits), optional qk-norm
    // (LayerNorm(dh) eps 1e-5), rope, sdpa, proj. Two rope flavors:
    //  - cos64 != null: encoder periodic rotary, ONE rope_apply(dh) pass
    //    (rotate pairs (i, i+dh/2), rows [a|a] tiled);
    //  - cos_y != null: decoder grid rope, two rope_apply(32) halves with
    //    independent y/x tables (pairs (i, i+16) per half).
    ggml_tensor* attention4(ggml_context* ctx, ggml_tensor* x, int dim,
                            int heads, const std::string& p,
                            bool qk_norm, ggml_tensor* cos64,
                            ggml_tensor* sin64, ggml_tensor* cos_y,
                            ggml_tensor* sin_y, ggml_tensor* cos_x,
                            ggml_tensor* sin_x, int T, int B) const {
        const int dh_l = dim / heads;
        ggml_tensor* q = lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                             w((p + ".attn.q.bias").c_str()));
        ggml_tensor* k = lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                             w((p + ".attn.k.bias").c_str()));
        ggml_tensor* v = lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                             w((p + ".attn.v.bias").c_str()));
        q = ggml_reshape_4d(ctx, q, dh_l, heads, T, B);
        k = ggml_reshape_4d(ctx, k, dh_l, heads, T, B);
        v = ggml_reshape_4d(ctx, v, dh_l, heads, T, B);
        if (qk_norm) {
            q = ln(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                   w((p + ".attn.q_norm.bias").c_str()), 1e-5f);
            k = ln(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                   w((p + ".attn.k_norm.bias").c_str()), 1e-5f);
        }
        if (cos64) {
            // lev17: lean rotary when enabled, the base rope_apply otherwise
            q = lean_rope() ? rope_lean(ctx, q, dh_l, cos64, sin64)
                            : rope_apply(ctx, q, dh_l, cos64, sin64);
            k = lean_rope() ? rope_lean(ctx, k, dh_l, cos64, sin64)
                            : rope_apply(ctx, k, dh_l, cos64, sin64);
        } else if (cos_y) {
            q = rope_grid(ctx, q, cos_y, sin_y, cos_x, sin_x);
            k = rope_grid(ctx, k, cos_y, sin_y, cos_x, sin_x);
        }
        // lev16: K/V F16 before the transpose copy (halves its read+write).
        // Vulkan keeps the F32 decoder (dec16 is CUDA-only), so this path
        // fed flash F32 K/V: coopmat2 flash is 2.5-2.8x slower on F32 K/V
        // than F16 (fa_bench, T=1029 B=2: 289 vs 98 us; T=2058: 543 vs 160;
        // the production perf-logger read 289/543). Accumulation is f16 in
        // both cases (op_params prec stays default), so only the K/V
        // mantissa changes -- the CUDA dec16 island already rounds the whole
        // stream to F16 and the official runs attention under bf16 autocast.
        if (attn16() && k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx, k, GGML_TYPE_F16);
            v = ggml_cast(ctx, v, GGML_TYPE_F16);
        }
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor* o = attention_out(ctx, q, k, v,
                                       1.0f / std::sqrt((float)dh_l),
                                       f32_attn());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                   w((p + ".attn.proj.bias").c_str()));
    }

    // Pi4 Block: norm1 -> attn -> [*residual_scales[0]] -> [*attention_scale]
    // -> +; norm2 -> mlp(GELU 4x) -> [*residual_scales[1]] -> [*output_scale].
    // gates = {3072, 1, 1} graph node (TimeGates output + 1), nullptr for
    // scale-free calls; with_scales = false for the camera-head blocks
    // (Block(768, 12) default: scaled=False).
    ggml_tensor* block4(ggml_context* ctx, ggml_tensor* x, const std::string& p,
                        int dim, int heads, bool qk_norm, ggml_tensor* cos64,
                        ggml_tensor* sin64, ggml_tensor* cos_y,
                        ggml_tensor* sin_y, ggml_tensor* cos_x,
                        ggml_tensor* sin_x, int T, int B, ggml_tensor* gates,
                        bool with_scales, ggml_tensor* const* mod = nullptr,
                        float eps = 1e-5f) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), eps);
        // official Block modulation (pi4 MotionDecoder): per-token affine
        // on the normed inputs, (1+m0)*ln1+m1 / (1+m2)*ln2+m3; mod[0]/[2]
        // arrive pre-added with 1 (spatial_condition). Same-shape mul/add.
        if (mod) h = ggml_add(ctx, ggml_mul(ctx, h, mod[0]), mod[1]);
        h = attention4(ctx, h, dim, heads, p, qk_norm, cos64, sin64, cos_y,
                       sin_y, cos_x, sin_x, T, B);
        if (with_scales) {
            ggml_tensor* scw = w((p + ".residual_scales").c_str());
            ggml_tensor* sc0 = ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                            scw->nb[2], 0);
            h = ggml_mul(ctx, h, sc0);
        }
        // official Block: features = features + attention_scale * attn_out
        // (the gate scales the RESIDUAL TERM, not the running sum)
        if (gates) {
            ggml_tensor* gs = ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                           gates->nb[2], 0);
            h = ggml_mul(ctx, h, gs);              // attention_scale
        }
        ggml_tensor* x1 = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, x1, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()), eps);
        if (mod) f = ggml_add(ctx, ggml_mul(ctx, f, mod[2]), mod[3]);
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        if (with_scales) {
            ggml_tensor* scw = w((p + ".residual_scales").c_str());
            ggml_tensor* sc1 = ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                            scw->nb[2], dim * sizeof(float));
            f = ggml_mul(ctx, f, sc1);
        }
        if (gates) {
            ggml_tensor* gff = ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                            gates->nb[2], dim * sizeof(float));
            f = ggml_mul(ctx, f, gff);             // feedforward_scale
        }
        ggml_tensor* x2 = ggml_add(ctx, x1, f);
        if (gates) {
            // output_scale wraps the WHOLE block output (outside the residual)
            ggml_tensor* go = ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                           gates->nb[2], 2 * dim * sizeof(float));
            x2 = ggml_mul(ctx, x2, go);
        }
        return x2;
    }

    // TimeGates: encoding[step] -> Linear128->64 -> SiLU -> Linear64->3072
    // -> +1 -> {3072, 1, 1}. All frames/batches share one step's gates.
    ggml_tensor* time_gates(ggml_context* ctx, const std::string& p,
                            int step, int steps, ggml_tensor* one) const {
        (void)steps;
        ggml_tensor* enc = w((p + ".encoding").c_str());   // gguf ne {128, steps}
        ggml_tensor* row = ggml_view_3d(ctx, enc, 128, 1, 1, enc->nb[1],
                                        enc->nb[2], (size_t)step * 128 * sizeof(float));
        ggml_tensor* g = lin(ctx, row, w((p + ".proj.0.weight").c_str()),
                             w((p + ".proj.0.bias").c_str()));
        g = ggml_silu(ctx, g);
        g = lin(ctx, g, w((p + ".proj.2.weight").c_str()),
                w((p + ".proj.2.bias").c_str()));
        return ggml_add(ctx, g, one);
    }

    // ---- --f16-act encoder island (CUDA patch 0005 / Vulkan patch 0006
    // norm f16; every other island op — f16 binary broadcast, concat,
    // repeat, gelu_erf, flash-attn Q-f32/KV-f16, cpy casts — is natively
    // supported on both backends) ----
    // Activations stay F16 across the whole 24-block encoder stack: one
    // cast in after patch_embed, one cast out after enc.projection. Unlike
    // the per-call F16-activation lin() experiment (measured SLOWER: the
    // casts outweighed the matmul gain), the island has NO per-call
    // activation casts — small weights are cast once per build (w16) and
    // the big matmuls run f16xf16 tensor cores. The decoder/heads stay F32.
    bool f16a() const {
        return opts.f16_activations &&
               (be.name.rfind("CUDA", 0) == 0 ||
                be.name.rfind("Vulkan", 0) == 0);
    }
    // phead 3x3 conv F16-weight path (lev5): under --f16-act the conv3x3_rep
    // weight is cast to F16 (w16) so conv_2d_p16 takes its im2col-F16-output
    // + f16 tensor-core mul_mat branch instead of conv_2d_f32. The 3x3
    // im2col expands the activation 9x; writing it F16 halves that gather
    // traffic (nsys: im2col_kernel<float> ~22 ms/run was the phead's biggest
    // single kernel) and the GEMM runs tensor cores. lev10: CUDA im2col
    // also READS F16 (patch 0011, i2c16 below); Vulkan still reads F32.
    // MAPGGML_NO_CONV16=1 disables it (A/B ctrl,
    // same binary). Default (non-f16-act) path stays F32 end-to-end.
    bool conv16() const {
        static const bool off = getenv("MAPGGML_NO_CONV16") != nullptr;
        return f16a() && !off;
    }
    // lev10: CUDA im2col accepts F16 input (patch 0011) — the phead island
    // no longer exits at the im2col boundary: the F16->F32 cast before
    // every 3x3/1x1 gather is deleted (f16src->f16dst is a pure half copy,
    // microbench BIT-EXACT vs cast+im2col; saves the ~1.8 ms/frame boundary
    // cast kernels + halves the im2col read traffic). lev13 vk-2: Vulkan
    // im2col reads F16 too (patch 0013, same value identity). 
    // MAPGGML_NO_I2C16=1 restores the cast path (same-binary A/B control;
    // pair with MAPGGML_NO_GNMB=1 for the full lev9 control identity).
    bool i2c16() const {
        static const bool off = getenv("MAPGGML_NO_I2C16") != nullptr;
        return !off && (be.name.rfind("CUDA", 0) == 0 ||
                        be.name.rfind("Vulkan", 0) == 0);
    }
    // lev8 geometry-decoder F16 island (CUDA-only, DEFAULT-ON, same-binary
    // A/B via MAPGGML_NO_DEC16=1). Unlike the encoder highway (per-channel
    // max 129739 -> kF16ActScale), the decoder residual stream is tame:
    // all-16-step probe on kart 512x512 S=2 measured per-channel max
    // p50 <= 0.99 / global max 5.74 (2026-11-24, /tmp/dec16_probe) — the
    // time gates (~1) and residual_scales bound the stream, so NO highway
    // scale is needed: plain w16/lin16 (no w16s folding), entry cast
    // F32->F16, exit cast F16->F32, no rescale. Vulkan keeps the F32
    // decoder (its encoder island already measured flat/negative, §5.10).
    // The f32 WEIGHT tier also keeps the F32 decoder: it is the
    // fp32-faithful precision tier with the tightest tracks_3d floor —
    // the island's ~1e-2 depth perturbation flips chaotic tracks there
    // (max 3.49 > 2.6) while the f16/q8_0 floors absorb it (gate
    // 2026-11-24: 8/9 with only CUDA-f32 failing; tier guard -> 9/9).
    bool dec16() const {
        static const bool off = getenv("MAPGGML_NO_DEC16") != nullptr;
        // vkdec16 experiment: opt-in F16 decoder island on Vulkan (default
        // OFF until its gate/latency verdict is in).
        static const bool vk_on = getenv("MAPGGML_VK_DEC16") != nullptr;
        return !off && m->meta.dtype != "f32" &&
               (be.name.rfind("CUDA", 0) == 0 ||
                (vk_on && be.name.rfind("Vulkan", 0) == 0));
    }
    // lev18a: keep the frame hand-offs on device instead of routing them
    // through the host (DEFAULT-ON, same-binary A/B via MAPGGML_NO_ZEROCOPY=1).
    // Both are pure copies, so the outputs are bit-identical:
    //  - graph A gathers its frame tokens straight out of the main graph's
    //    out_geom (a_geom alias + get_rows) instead of 8.4 MB readback + 2 x
    //    4.2 MB upload; a_geom's address is CONSTANT (CUDA graph replay keys
    //    on pointer identity, ggml_cuda_graph_update_required), the view is
    //    selected by the a_idx contents re-uploaded per frame.
    //  - graph A emits a_cond_t in the slot-major layout graph B gathers by
    //    (b_cond is a cross-graph view); no 2 MB readback + host transpose +
    //    2 MB upload per frame.
    bool zc() const {
        static const bool off = getenv("MAPGGML_NO_ZEROCOPY") != nullptr;
        return !off;
    }
    // lev18b: OpenMP over the element-wise host loops of run() (sigmoid / log
    // clamps / exp->points / world points; ~4.7 ms serial). DEFAULT-ON,
    // same-binary A/B via MAPGGML_NO_OMPGLUE=1 (the `if` clause makes the
    // region run serially). Bit-exact: no cross-element dependence.
    bool omp_glue() const {
        static const bool off = getenv("MAPGGML_NO_OMPGLUE") != nullptr;
        return !off;
    }
    // lev16 F16 K/V for the F32 attention path (Vulkan-only, DEFAULT-ON,
    // same-binary A/B via MAPGGML_NO_ATTN16=1). CUDA is untouched: with
    // dec16 on, attention4 only serves the camera head and metric head.
    // The f32 WEIGHT tier keeps F32 K/V (fp32-faithful tier, same guard as
    // dec16).
    bool attn16() const {
        static const bool off = getenv("MAPGGML_NO_ATTN16") != nullptr;
        return !off && be.name.rfind("Vulkan", 0) == 0 &&
               m->meta.dtype != "f32";
    }
    // lev9 point-head F16 island (CUDA-only, DEFAULT-ON, same-binary A/B
    // via MAPGGML_NO_PH16=1). The WHOLE graph A stream (points pyramid +
    // confidence head + feature projector) runs F16: GN/affine/ReLU, the
    // pad_replicate concat/view chains, pixel_shuffle2's ~5 full-tensor
    // copies, and the conv output permute+cont all halve their traffic;
    // the 3x3/1x1 GEMMs move to f16 tensor cores (nsys 2026-11-24:
    // phead 31.55 ms/frame = GN 11.31 + im2col 9.62 + F32 GEMM 5.8 +
    // concat/cpy 3.4). Outlier probe FIRST (AGENTS #25): all 17 pyramid
    // taps on kart 512x512 S=2 measured per-channel max p50 <= 3.75 /
    // global max 11.55 (/tmp/ph16_probe) — tame, so s=1 like dec16: plain
    // w16, no highway folding. lev10: CUDA im2col reads F16 directly
    // (patch 0011), so the island no longer exits at the im2col boundary;
    // it exits at the three graph outputs (host reads F32). The f32 WEIGHT
    // tier keeps F32 (tightest tracks floor,
    // same guard as dec16); CPU keeps its existing path. lev13 vk-2:
    // Vulkan joins (patch 0013 im2col-f16-src + gn_vk F16 support); its
    // outlier profile is the same graph/weights as CUDA's probe (max
    // 11.55, tame). NO_PH16 ctrl stays same-binary.
    // SCOPE: the tracking graphs t0/t1 reuse these conv helpers on F32
    // streams — a_ph16 is set ONLY while build_graph_a constructs its
    // graph, so the island never leaks into them.
    bool a_ph16 = false;
    bool ph16() const {
        static const bool off = getenv("MAPGGML_NO_PH16") != nullptr;
        return a_ph16 && !off &&
               (be.name.rfind("CUDA", 0) == 0 ||
                be.name.rfind("Vulkan", 0) == 0) &&
               m->meta.dtype != "f32";
    }
    // The pi4 encoder residual stream carries DINOv2-style outlier
    // channels: measured per-channel max p50 1.3 / p99 4030 / max 129739
    // (probe 2026-11-23) — 2x the F16 max 65504, so raw F16 activations
    // overflow at block 0 (inf -> NaN). Fix: only the residual HIGHWAY
    // runs scaled (x/s, s = 4 power of two -> exact; outlier 129739/4 =
    // 32435 fits with 2x headroom). Every branch starts with LayerNorm,
    // which is exactly scale-invariant, so all branch math (ln weights,
    // biases, rope, flash scale, gelu, residual_scales) stays in the TRUE
    // domain; each branch output is divided by s before the residual add
    // — folded into the branch-final linear's weight AND bias (w16s;
    // power-of-two division is exact in F16, and CUDA scale.cu only takes
    // F32 anyway, so weight folding also saves two scale kernels/block).
    // The intermediate enc.norm taps leave the scaled domain naturally
    // (LN renormalizes), so enc.projection needs no exit rescale. F16 is
    // floating point: a power-of-two global scale is precision-neutral
    // except values driven into the subnormal range (< ~2.4e-4 here).
    static constexpr float kF16ActScale = 4.0f;
    // lev22: island-only weights are staged F16 at LOAD time instead of
    // being re-cast by in-graph nodes on every inference. Before: w16/w16s
    // built one CPY node per weight (w16s: SCALE + CPY) INTO the graph, so
    // each inference re-converted the whole encoder + geometry-decoder stack
    // (nsys 2026-11-27, teaser 512 S=2: cpy_scalar_contiguous 12.96 ms/run
    // over 825 launches, of which the weight casts are ~6 ms). Now the
    // first w16()/w16s() call on such a weight retypes the tensor itself to
    // F16 (same ne) and returns it — zero graph nodes. finalize_f16_weights
    // (end of init, after every graph is built) uploads the F16 data ONCE
    // via a device cast graph built from the SAME cpy / scale+cpy ops over
    // the old F32 bytes: bit-identical by construction, on every backend.
    // SCOPE (is_island_weight): only weights whose every consumer is an
    // island helper. phead conv weights stay on the in-graph cast — the
    // tracking graphs reuse them on F32 streams, where an F16 weight would
    // change the F32 GEMM's numerics. Side benefit: the f16 tier's F32
    // staging copy disappears (VRAM back to the gguf size); CUDA q8_0 keeps
    // its dequant but stores F16. CUDA only: CPU has no island, and on
    // Vulkan the default path has no island either (the lever only fires
    // under --f16-act), where it saved 1.3 ms/frame (-0.6%) against ~81 ms
    // of load (a host round trip for the non-staged moves), so Vulkan keeps
    // the in-graph cast; any tier. MAPGGML_NO_F16W=1 is the same-binary
    // control arm.
    bool stage16_ok() const {
        static const bool off = getenv("MAPGGML_NO_F16W") != nullptr;
        return !off && !weights_final && be.name.rfind("CUDA", 0) == 0;
    }
    // ggml_mul_mat ALWAYS returns F32 (ggml.c), so every island GEMM used to
    // pay TWO output-sized passes: cuBLAS (F16 compute) wrote an F16 temp,
    // to_fp32_cuda converted it into the F32 dst, and lin16 cast it back to
    // F16 (nsys 2026-11-27 after lev22a: cpy_scalar_contiguous 6.15 ms +
    // convert_unary 1.98 ms per run). Patch 0022 lets cuBLAS write an F16
    // dst directly; the result tensor is retyped F16 BEFORE allocation (the
    // gallocr sizes nodes at alloc time), so both passes disappear. F16xF16
    // CUDA GEMMs only (compute type == dst type is the patch's contract);
    // Vulkan/CPU keep the cast. Bit-identical: the old path was
    // fp16(f32(f16_result)). MAPGGML_NO_MM16=1 is the same-binary ctrl.
    bool mm16() const {
        static const bool off = getenv("MAPGGML_NO_MM16") != nullptr;
        return !off && be.name.rfind("CUDA", 0) == 0;
    }
    // a F16xF16 mul_mat whose result is F16 (preconditions: both F16)
    ggml_tensor* mul_mat_f16(ggml_context* ctx, ggml_tensor* a,
                             ggml_tensor* b) const {
        ggml_tensor* r = ggml_mul_mat(ctx, a, b);
        if (mm16()) retype_f16(r);
        return r;
    }
    static void retype_f16(ggml_tensor* t) {
        t->type = GGML_TYPE_F16;
        t->nb[0] = sizeof(ggml_fp16_t);
        t->nb[1] = t->nb[0] * t->ne[0];
        t->nb[2] = t->nb[1] * t->ne[1];
        t->nb[3] = t->nb[2] * t->ne[2];
    }
    static bool starts_with(const char* s, const char* p) {
        return strncmp(s, p, strlen(p)) == 0;
    }
    // encoder blocks (incl. their highway proj/fc2), the enc.norm taps and
    // the geometry decoder blocks — all consumed through block4_16 / ln16 /
    // lin16 only, and only while their island is on (enc16 / dec16).
    static bool is_island_weight(const char* name) {
        return starts_with(name, "enc.blocks.") ||
               starts_with(name, "enc.norm.") ||
               starts_with(name, "gdec.frame_block.") ||
               starts_with(name, "gdec.global_block.") ||
               starts_with(name, "gdec.readout.");
    }
    // retype t to F16 in place. buffer/data MUST stay set (pointing at
    // the old F32 bytes): the graph's ggml_gallocr_alloc_graph at the end of
    // the build allocates any leaf with data==NULL into ITS pool, and the
    // weight would end up with a pool buffer but a wbuf address (Vulkan
    // --f16-act: every output wrong while a same-path readback verified
    // clean). No compute runs before finalize, so the mismatched type is
    // never read.
    void stage_f16(ggml_tensor* t, bool hw) const {
        if (f16_staged.insert(t).second) {
            retype_f16(t);
            if (hw) f16_hw.insert(t);
            return;
        }
        // a tensor fetched both plain and pre-divided cannot be served from
        // one F16 copy — must never happen (lin16 picks one per tensor)
        if (hw != (f16_hw.count(t) != 0)) {
            log_error("pi4: weight %s used both plain and highway", t->name);
        }
    }
    ggml_tensor* w16(ggml_context* ctx, ggml_tensor* t) const {
        if (t->type == GGML_TYPE_F16 && !f16_hw.count(t)) return t;
        if (t->type == GGML_TYPE_F32 && stage16_ok() &&
            is_island_weight(t->name)) {
            stage_f16(t, false);
            return t;
        }
        auto it = w16cache.find(t);
        if (it != w16cache.end()) return it->second;
        // quantized weights (q8_0 tier): dequant to F32 first — Vulkan's
        // cpy has no quant->f16 pipeline (CUDA does; the two-step is
        // value-identical there: dequant f32 then round to f16).
        ggml_tensor* t32 = ggml_is_quantized(t->type)
                               ? ggml_cast(ctx, t, GGML_TYPE_F32) : t;
        ggml_tensor* c = ggml_cast(ctx, t32, GGML_TYPE_F16);
        w16cache.emplace(t, c);
        return c;
    }
    // F16 cast of t pre-divided by kF16ActScale (exact: power of two).
    // Scale in F32 first — CUDA scale.cu asserts src0 is F32.
    ggml_tensor* w16s(ggml_context* ctx, ggml_tensor* t) const {
        if (t->type == GGML_TYPE_F16 && f16_hw.count(t)) return t;
        if (t->type == GGML_TYPE_F32 && stage16_ok() &&
            is_island_weight(t->name)) {
            stage_f16(t, true);
            return t;
        }
        auto it = w16scache.find(t);
        if (it != w16scache.end()) return it->second;
        ggml_tensor* t32 = t->type == GGML_TYPE_F32
                               ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
        ggml_tensor* c = ggml_cast(
            ctx, ggml_scale(ctx, t32, 1.0f / kF16ActScale), GGML_TYPE_F16);
        w16scache.emplace(t, c);
        return c;
    }
    ggml_tensor* ln16(ggml_context* ctx, ggml_tensor* x, ggml_tensor* nw,
                      ggml_tensor* nb, float eps = kEpsLN) const {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps),
                                      w16(ctx, nw)), w16(ctx, nb));
    }
    // highway=true folds 1/kF16ActScale into weight+bias so the output
    // lands directly in the scaled highway domain (branch-final linears).
    ggml_tensor* lin16(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w_,
                       ggml_tensor* b, bool highway = false) const {
        // x is F16 here; weights are F16 in the gguf (f16 tier) or cast
        // once (f32 tier). f16xf16 mul_mat -> tensor cores. ggml_mul_mat
        // ALWAYS returns F32 (even for f16xf16), so cast the result back
        // to F16 once per lin — the island's only per-call activation
        // cast besides the flash-attn output (both are output-sized, not
        // input-sized like the failed per-call-input-cast experiment).
        ggml_tensor* w16_ = highway ? w16s(ctx, w_) : w16(ctx, w_);
        const int64_t kn = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2 = ggml_reshape_2d(ctx, x, x->ne[0], kn);
        // F16 result directly on CUDA (patch 0022), else cast F32 -> F16
        ggml_tensor* r = mul_mat_f16(ctx, w16_, x2);
        if (r->type != GGML_TYPE_F16) r = ggml_cast(ctx, r, GGML_TYPE_F16);
        ggml_tensor* out = ggml_reshape_4d(ctx, r, w16_->ne[1], x->ne[1],
                                           x->ne[2], x->ne[3]);
        if (b) {
            out = ggml_add(ctx, out, ggml_reshape_4d(
                ctx, highway ? w16s(ctx, b) : w16(ctx, b),
                w16_->ne[1], 1, 1, 1));
        }
        return out;
    }
    // attention4 with F16 activations; flash_attn_ext returns F32, so the
    // proj input is cast back once per attention (the only island-internal
    // activation cast; K/V were F16 inside flash anyway). Encoder flavor:
    // qk_norm=false, cos64 periodic rope. Decoder flavor (lev8): qk_norm
    // (LN(dh) eps 1e-5 on q/k) + grid rope (cos_y != null) or no rope
    // (global blocks). highway folds 1/kF16ActScale into the proj w/b —
    // TRUE for the encoder's scaled highway, FALSE for the decoder (s=1).
    ggml_tensor* attention4_16(ggml_context* ctx, ggml_tensor* x, int dim,
                               int heads, const std::string& p,
                               ggml_tensor* cos64, ggml_tensor* sin64,
                               int T, int B, bool qk_norm = false,
                               ggml_tensor* cos_y = nullptr,
                               ggml_tensor* sin_y = nullptr,
                               ggml_tensor* cos_x = nullptr,
                               ggml_tensor* sin_x = nullptr,
                               bool highway = true) const {
        const int dh_l = dim / heads;
        ggml_tensor* q = lin16(ctx, x, w((p + ".attn.q.weight").c_str()),
                               w((p + ".attn.q.bias").c_str()));
        ggml_tensor* k = lin16(ctx, x, w((p + ".attn.k.weight").c_str()),
                               w((p + ".attn.k.bias").c_str()));
        ggml_tensor* v = lin16(ctx, x, w((p + ".attn.v.weight").c_str()),
                               w((p + ".attn.v.bias").c_str()));
        q = ggml_reshape_4d(ctx, q, dh_l, heads, T, B);
        k = ggml_reshape_4d(ctx, k, dh_l, heads, T, B);
        v = ggml_reshape_4d(ctx, v, dh_l, heads, T, B);
        if (qk_norm) {
            q = ln16(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                     w((p + ".attn.q_norm.bias").c_str()), 1e-5f);
            k = ln16(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                     w((p + ".attn.k_norm.bias").c_str()), 1e-5f);
        }
        if (cos64) {
            q = lean_rope() ? rope_lean(ctx, q, dh_l, cos64, sin64)
                            : rope_apply(ctx, q, dh_l, cos64, sin64);
            k = lean_rope() ? rope_lean(ctx, k, dh_l, cos64, sin64)
                            : rope_apply(ctx, k, dh_l, cos64, sin64);
        } else if (cos_y) {
            q = rope_grid(ctx, q, cos_y, sin_y, cos_x, sin_x);
            k = rope_grid(ctx, k, cos_y, sin_y, cos_x, sin_x);
        }
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        // flash_attn requires F32 Q (fattn-common.cuh assert); K/V stay
        // F16 — the kernels use them natively (the F32 path converts
        // internally anyway, so the island saves that conversion).
        q = ggml_cast(ctx, q, GGML_TYPE_F32);
        ggml_tensor* o = ggml_flash_attn_ext(ctx, q, k, v, nullptr,
                                             1.0f / std::sqrt((float)dh_l),
                                             0.0f, 0.0f);
        o = ggml_cast(ctx, o, GGML_TYPE_F16);
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        // proj weight/bias carry 1/s when highway (encoder); the decoder
        // runs s=1 and takes the plain cast
        return lin16(ctx, o, w((p + ".attn.proj.weight").c_str()),
                     w((p + ".attn.proj.bias").c_str()), highway);
    }
    // block4 encoder flavor (qk_norm=false, cos64 rope, residual_scales
    // on both branches, no gates/mod) with F16 activations end-to-end.
    // lev8 decoder flavor: qk_norm=true, grid rope or none, gates = the
    // F16-cast TimeGates {3072,1,1} (dimensionless ~1 factors — they
    // commute with any highway scale; the decoder runs s=1 anyway).
    ggml_tensor* block4_16(ggml_context* ctx, ggml_tensor* x,
                           const std::string& p, int dim, int heads,
                           ggml_tensor* cos64, ggml_tensor* sin64,
                           int T, int B, float eps = 1e-5f,
                           bool qk_norm = false,
                           ggml_tensor* cos_y = nullptr,
                           ggml_tensor* sin_y = nullptr,
                           ggml_tensor* cos_x = nullptr,
                           ggml_tensor* sin_x = nullptr,
                           ggml_tensor* gates = nullptr,
                           bool highway = true) const {
        ggml_tensor* h = ln16(ctx, x, w((p + ".norm1.weight").c_str()),
                              w((p + ".norm1.bias").c_str()), eps);
        h = attention4_16(ctx, h, dim, heads, p, cos64, sin64, T, B,
                          qk_norm, cos_y, sin_y, cos_x, sin_x, highway);
        ggml_tensor* scw = w16(ctx, w((p + ".residual_scales").c_str()));
        ggml_tensor* sc0 = ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                        scw->nb[2], 0);
        h = ggml_mul(ctx, h, sc0);
        if (gates) {
            ggml_tensor* gs = ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                           gates->nb[2], 0);
            h = ggml_mul(ctx, h, gs);              // attention_scale
        }
        ggml_tensor* x1 = ggml_add(ctx, x, h);
        ggml_tensor* f = ln16(ctx, x1, w((p + ".norm2.weight").c_str()),
                              w((p + ".norm2.bias").c_str()), eps);
        f = lin16(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                  w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        // fc2 weight/bias carry 1/s when highway (encoder); decoder s=1
        f = lin16(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                  w((p + ".mlp.fc2.bias").c_str()), highway);
        ggml_tensor* sc1 = ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                        scw->nb[2],
                                        dim * ggml_type_size(scw->type));
        f = ggml_mul(ctx, f, sc1);
        if (gates) {
            ggml_tensor* gff = ggml_view_3d(ctx, gates, dim, 1, 1,
                                            gates->nb[1], gates->nb[2],
                                            dim * ggml_type_size(gates->type));
            f = ggml_mul(ctx, f, gff);             // feedforward_scale
        }
        ggml_tensor* x2 = ggml_add(ctx, x1, f);
        if (gates) {
            // output_scale wraps the WHOLE block output (outside the
            // residual) — dimensionless, so the highway domain survives
            ggml_tensor* go = ggml_view_3d(ctx, gates, dim, 1, 1,
                                           gates->nb[1], gates->nb[2],
                                           2 * dim * ggml_type_size(gates->type));
            x2 = ggml_mul(ctx, x2, go);
        }
        return x2;
    }

    // SpatialCondition (official decoder.py): LN(geometry, eps 1e-5) ->
    // Linear 1024->256 + time_encoding[step] -> Linear 64->256 (broadcast
    // over the token axis) -> SiLU -> Linear 256->4096 -> chunk(4, -1).
    // mod[0]/mod[2] are returned as (1 + scale) so block4 applies the
    // official (1+m)*ln(x)+b with one mul + one add. geometry {C, T, B}.
    void spatial_condition(ggml_context* ctx, ggml_tensor* geometry,
                           const std::string& p, int step,
                           ggml_tensor* mod[4]) const {
        const int64_t T = geometry->ne[1], B = geometry->ne[2];
        ggml_tensor* g = ln(ctx, geometry,
                            w((p + ".geometry.0.weight").c_str()),
                            w((p + ".geometry.0.bias").c_str()), 1e-5f);
        g = lin(ctx, g, w((p + ".geometry.1.weight").c_str()),
                w((p + ".geometry.1.bias").c_str()));          // {256, T, B}
        ggml_tensor* enc = w((p + ".time_encoding").c_str());  // {64, steps}
        ggml_tensor* row = ggml_view_3d(ctx, enc, 64, 1, 1, enc->nb[1],
                                        enc->nb[2],
                                        (size_t)step * 64 * sizeof(float));
        ggml_tensor* t = lin(ctx, row, w((p + ".time.weight").c_str()),
                             w((p + ".time.bias").c_str()));   // {256, 1, 1}
        g = ggml_silu(ctx, ggml_add(ctx, g, t));
        g = lin(ctx, g, w((p + ".output.1.weight").c_str()),
                w((p + ".output.1.bias").c_str()));            // {4096, T, B}
        for (int i = 0; i < 4; i++)
            mod[i] = ggml_view_3d(ctx, g, 1024, T, B, g->nb[1], g->nb[2],
                                  (size_t)i * 1024 * sizeof(float));
        mod[0] = ggml_add(ctx, mod[0], in_one4);
        mod[2] = ggml_add(ctx, mod[2], in_one4);
    }

    // REPLICATE-padded conv3x3: manual 1-px edge replication (ggml conv2d
    // zero-pads), then a stride-1 zero-pad-free conv.
    ggml_tensor* pad_replicate(ggml_context* ctx, ggml_tensor* x) const {
        // x {W, H, Cc, N} -> {W+2, H+2, Cc, N} (edges replicate, corners too)
        const int64_t W4 = x->ne[0], H4 = x->ne[1];
        ggml_tensor* left = ggml_cont(ctx, ggml_view_4d(
            ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor* right = ggml_cont(ctx, ggml_view_4d(
            ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3],
            (W4 - 1) * x->nb[0]));
        ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0),
                                       right, 0);             // {W+2, H, Cc, N}
        ggml_tensor* top = ggml_cont(ctx, ggml_view_4d(
            ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3], mid->nb[1], mid->nb[2],
            mid->nb[3], 0));
        ggml_tensor* bot = ggml_cont(ctx, ggml_view_4d(
            ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3], mid->nb[1], mid->nb[2],
            mid->nb[3], (size_t)(H4 - 1) * mid->nb[1]));
        return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
    }

    // im2col+GEMM conv with the im2col dst matched to the weight type on
    // CUDA/Vulkan: with F16 weights the mul_mat consumes f16-rounded
    // activations ANYWAY (it casts the F32 im2col to f16 internally), so
    // gathering straight into F16 is value-identical at the GEMM input
    // while halving the im2col write traffic and deleting the lossless
    // f16->f32->f16 round trip (same pathology patch 0004 fixed for the
    // refiner deep gather). Both backends' im2col kernels take F32 input
    // and round float->half on store, exactly like the mul_mat cast.
    // F32 weights (f32 tier / CUDA q8_0 dequant staging) and CPU keep the
    // base F32 path. Activations/GN stay F32 — no island type rules apply.
    ggml_tensor* conv_2d_p16(ggml_context* ctx, ggml_tensor* w_,
                             ggml_tensor* in, int s0, int s1, int p0,
                             int p1, int d0 = 1, int d1 = 1,
                             ggml_type out_type = GGML_TYPE_F32) const {
        const bool gpu = be.name.rfind("CUDA", 0) == 0 ||
                         be.name.rfind("Vulkan", 0) == 0;
        if (!gpu || w_->type != GGML_TYPE_F16)
            return conv_2d_f32(ctx, w_, in, s0, s1, p0, p1, d0, d1);
        // im2col boundary: CUDA reads F16 directly (patch 0011, i2c16);
        // Vulkan's kernel still reads F32 only
        if (in->type == GGML_TYPE_F16 && !i2c16())
            in = ggml_cast(ctx, in, GGML_TYPE_F32);
        ggml_tensor* im2col = ggml_im2col(ctx, w_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F16);
        ggml_tensor* r = mul_mat_f16(
            ctx,
            ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                            im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, w_,
                            w_->ne[0] * w_->ne[1] * w_->ne[2], w_->ne[3]));
        // lev22: F16 GEMM output on CUDA (patch 0022) -> no output cast
        if (out_type == GGML_TYPE_F32 && r->type == GGML_TYPE_F16)
            r = ggml_cast(ctx, r, GGML_TYPE_F32);
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                            im2col->ne[3], w_->ne[3]);
        // lev9: cast the OUTPUT before the permute+cont so the full-tensor
        // copy runs F16 (output-sized casts are cheap — AGENTS #24a)
        if (out_type != GGML_TYPE_F32 && r->type != out_type)
            r = ggml_cast(ctx, r, out_type);
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    ggml_tensor* conv3x3_rep(ggml_context* ctx, ggml_tensor* x,
                             const std::string& p) const {
        ggml_tensor* xp = pad_replicate(ctx, x);
        // CUDA im2col takes F16 input directly (patch 0011); Vulkan's
        // kernel still reads F32 only — its phead f16 island exits here
        if (xp->type == GGML_TYPE_F16 && !i2c16()) {
            xp = ggml_cast(ctx, xp, GGML_TYPE_F32);
        }
        // lev5: F16 weight -> conv_2d_p16 im2col-F16-output + f16 GEMM
        // (halves the 9x im2col write traffic; activation already F32).
        // lev9: ph16 also takes the F16-weight path and keeps the OUTPUT
        // F16 (the permute+cont copy halves; the stream stays in-island).
        ggml_tensor* wt = w((p + ".weight").c_str());
        if (conv16() || ph16()) wt = w16(ctx, wt);
        ggml_tensor* r = conv_2d_p16(ctx, wt, xp, 1, 1, 0, 0, 1, 1,
                                     ph16() ? GGML_TYPE_F16 : GGML_TYPE_F32);
        ggml_tensor* b = w((p + ".bias").c_str());
        if (r->type == GGML_TYPE_F16) b = w16(ctx, b);
        return ggml_add(ctx, r, bias4(ctx, b, r->ne[2]));
    }

    // lev13 vk-1: Vulkan group_norm runs ONE workgroup per group
    // (group_norm.comp); at groups=1 the phead's finest taps reduce
    // 262144 elements on a single block (perf logger: 18 GN calls =
    // 32 ms/frame, ~1.8 ms each — the CUDA twin of this was the lev10
    // GN-mb fix, patch 0011). Builder-side decomposition, NO ggml patch:
    // reshape each group to a {B, R} row (B = power-of-two chunk count)
    // and tree-reduce with log2(R) parallel ADDs (view_2d halves), then
    // mean/var via E[x^2]-mean^2 (f32 accum, same single-pass formula as
    // the CUDA mb kernel) and broadcast-normalize. Every ADD is a
    // full-grid elementwise kernel -> occupancy instead of one block.
    // pi4-only (conv_residual); pi3x's res_block_conv stays untouched.
    // MAPGGML_NO_GNVK=1 restores ggml_group_norm (same-binary A/B ctrl).
    ggml_tensor* gn_vk(ggml_context* ctx, ggml_tensor* x, int n_groups,
                       float eps) const {
        static const bool off = getenv("MAPGGML_NO_GNVK") != nullptr;
        const int64_t n = ggml_nelements(x);
        // the halving tree needs n/S to be a power of two (odd R would
        // drop the remainder row); non-pow2 shapes fall back.
        const int64_t npf = n / (x->ne[3] > 0 ? x->ne[3] : 1);
        if (off || be.name.rfind("Vulkan", 0) != 0 || n_groups != 1 ||
            n < 8192 || eps != 1e-5f || (npf & (npf - 1)) != 0 ||
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16))
            return ggml_group_norm(ctx, x, n_groups, eps);
        // lev13 vk-2: F16 island input — the tree ALWAYS reduces in F32
        // (ggml_add returns F32 anyway); the stats cast back to the input
        // type for the final normalize, mirroring the CUDA f16 GN shader
        // (f32 accumulation, half store — patch 0005/0011 semantics).
        const bool h = x->type == GGML_TYPE_F16;
        ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
        if (h) xc = ggml_cast(ctx, xc, GGML_TYPE_F32);
        // power-of-two chunk count B <= 4096; R = n/(B*S) tree-reduced
        // to 1 PER FRAME — the S axis is carried through every view so
        // the stats stay {1,1,S} (GN(1,C) normalizes each frame's whole
        // tensor independently; collapsing S would mix the frames).
        const int64_t S = x->ne[3];
        int64_t B = 1;
        while (B * 2 <= n / S && B < 4096) B *= 2;
        const int64_t R = n / (B * S);
        auto tree_sum = [&](ggml_tensor* t) {
            ggml_tensor* s = ggml_reshape_3d(ctx, t, B, R, S);
            for (int64_t r = R; r > 1; r /= 2) {
                ggml_tensor* v = ggml_view_3d(ctx, s, B, r / 2, S,
                    s->nb[1], s->nb[2], 0);
                ggml_tensor* u = ggml_view_3d(ctx, s, B, r / 2, S,
                    s->nb[1], s->nb[2], (r / 2) * s->nb[1]);
                s = ggml_add(ctx, v, u);
            }
            // s = {B,1,S} chunk partials -> reduce B to ONE row/frame
            s = ggml_reshape_3d(ctx, s, 1, B, S);
            for (int64_t b = B; b > 1; b /= 2) {
                ggml_tensor* v = ggml_view_3d(ctx, s, 1, b / 2, S,
                    s->nb[1], s->nb[2], 0);
                ggml_tensor* u = ggml_view_3d(ctx, s, 1, b / 2, S,
                    s->nb[1], s->nb[2], (b / 2) * s->nb[1]);
                s = ggml_add(ctx, v, u);
            }
            return s;   // {1,1,S}: per-frame total sum, f32
        };
        ggml_tensor* sum = tree_sum(xc);
        ggml_tensor* sq = ggml_mul(ctx, xc, xc);
        ggml_tensor* sumsq = tree_sum(sq);
        ggml_tensor* mean = ggml_scale(ctx, sum, 1.0f / (float)(n / S));
        // var = E[x^2] - mean^2 (f32; the CUDA mb kernel's formula)
        ggml_tensor* var = ggml_sub(ctx,
            ggml_scale(ctx, sumsq, 1.0f / (float)(n / S)),
            ggml_mul(ctx, mean, mean));
        // this ggml has no rsqrt/add_scalar: 1/sqrt(var+eps) via the
        // in_eps4 constant input (created+uploaded per graph, in_one4
        // pattern); {1,1,1,1} broadcasts over the {1,1,1,S} stats.
        // numerator 1.0 derived from eps*1e5 (in_one4 belongs to the
        // MAIN graph's buffer — cross-graph refs are forbidden).
        ggml_tensor* one = ggml_scale(ctx, in_eps4, 1.0e5f);
        // ggml_div requires can_repeat(denom, numer). Broadcast the 1.0
        // numerator to the stats' {1,1,1,S} with REPEAT — reshape cannot
        // grow a 1-element tensor (graph A is S=1 so it slipped through;
        // t0's motion branch is S=2 and asserted). Denominator shaped 4D
        // too so can_repeat holds dim-by-dim.
        ggml_tensor* denom = ggml_reshape_4d(ctx,
            ggml_sqrt(ctx, ggml_add(ctx, var, in_eps4)), 1, 1, 1, S);
        ggml_tensor* scale = ggml_div(ctx,
            ggml_repeat(ctx, one, denom), denom);
        // {1,1,S} per-frame stats -> {1,1,1,S} broadcast over {W,H,C,S}
        mean = ggml_reshape_4d(ctx, mean, 1, 1, 1, S);
        scale = ggml_reshape_4d(ctx, scale, 1, 1, 1, S);
        if (h) {
            mean = ggml_cast(ctx, mean, GGML_TYPE_F16);
            scale = ggml_cast(ctx, scale, GGML_TYPE_F16);
        }
        return ggml_mul(ctx, ggml_sub(ctx, x, mean), scale);
    }

    // Pi4 ConvResidual (layers.py): GN(1,C)+affine -> ReLU -> conv3x3(rep)
    // -> GN(C/32,C)+affine -> ReLU -> conv3x3(rep); residual add.
    // Under --f16-act on CUDA/Vulkan the GN/affine/ReLU/pad chain runs as
    // an F16 island (GN is the phead's dominant op: ~1.8 ms/call f32 on
    // Vulkan, f32 accumulation inside the shader on both backends — CUDA
    // patch 0005 / Vulkan patch 0008). On CUDA the island no longer exits
    // at the im2col boundary (patch 0011 reads F16); Vulkan still exits
    // there and at the residual add. Under ph16
    // (lev9, CUDA default) the residual HIGHWAY stays F16 too — x arrives
    // F16 and the exit cast is skipped (probe: global max 11.55, s=1).
    ggml_tensor* conv_residual(ggml_context* ctx, ggml_tensor* x,
                               const std::string& p) const {
        const int64_t Cc = x->ne[2];
        const bool isl = f16a() || ph16();
        ggml_tensor* xi = (isl && x->type != GGML_TYPE_F16)
                              ? ggml_cast(ctx, x, GGML_TYPE_F16) : x;
        auto gnw = [&](const char* n) {
            ggml_tensor* t = w(n);
            return isl ? w16(ctx, t) : t;
        };
        ggml_tensor* a = gn_vk(ctx, xi, 1, 1e-5f);
        a = ggml_mul(ctx, a, ggml_reshape_4d(
            ctx, gnw((p + ".layers.0.weight").c_str()), 1, 1, Cc, 1));
        a = ggml_add(ctx, a, bias4(ctx, gnw((p + ".layers.0.bias").c_str()), Cc));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.2");
        if (isl && a->type != GGML_TYPE_F16)
            a = ggml_cast(ctx, a, GGML_TYPE_F16);
        a = gn_vk(ctx, a, Cc / 32, 1e-5f);
        a = ggml_mul(ctx, a, ggml_reshape_4d(
            ctx, gnw((p + ".layers.3.weight").c_str()), 1, 1, Cc, 1));
        a = ggml_add(ctx, a, bias4(ctx, gnw((p + ".layers.3.bias").c_str()), Cc));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.5");
        if (isl && !ph16()) a = ggml_cast(ctx, a, GGML_TYPE_F32);
        return ggml_add(ctx, x, a);
    }

    // Multi-channel PixelShuffle(2): {W, H, 4*Co, N} -> {2W, 2H, Co, N}.
    // The existing pixel_shuffle helper only handles ONE output channel
    // (c2 == r*r, the pi3 LinearPts3d case). Here the channel dim is
    // co*4 + i*2 + j (i = y phase, j = x phase), so the spatial interleave
    // is built from 4 phase-group views + reshape/permute pairs:
    //   x-interleave: cat(g_i0,g_i1,0) reshaped {W,2,H,Co} (j = addr/W % 2)
    //                 then permute (j fastest) -> [g0(0),g1(0),g0(1),...]
    //   y-interleave: same trick on rows -> [r=2y'+i]
    ggml_tensor* pixel_shuffle2(ggml_context* ctx, ggml_tensor* a) const {
        const int64_t W4 = a->ne[0], H4 = a->ne[1];
        const int64_t Co = a->ne[2] / 4;
        const int64_t N = a->ne[3];
        ggml_tensor* g[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                // torch PixelShuffle(2): out[c, y, x] = in[c*4 + (y%2)*2 + x%2,
                // y/2, x/2] — the phase plane for output channel c lives at
                // input channels {c*4 + phase} (c-major), i.e. a stride-4
                // view over ne2 (NOT a contiguous phase*Co block).
                g[i][j] = ggml_cont(ctx, ggml_view_4d(
                    ctx, a, W4, H4, Co, N, a->nb[1], a->nb[2] * 4, a->nb[3],
                    (size_t)(i * 2 + j) * a->nb[2]));
        ggml_tensor* xc[2];
        for (int i = 0; i < 2; i++) {
            ggml_tensor* u = ggml_reshape_4d(ctx,
                ggml_concat(ctx, g[i][0], g[i][1], 0), W4, 2, H4, Co);
            xc[i] = ggml_cont(ctx, ggml_reshape_4d(
                ctx, ggml_cont(ctx, ggml_permute(ctx, u, 1, 0, 2, 3)),
                2 * W4, H4, Co, N));
        }
        ggml_tensor* v = ggml_reshape_4d(ctx,
            ggml_concat(ctx, xc[0], xc[1], 1), 2 * W4, H4, 2, Co);
        return ggml_cont(ctx, ggml_reshape_4d(
            ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)),
            2 * W4, 2 * H4, Co, N));
    }

    // upsample_block: conv3x3(in->4*out, rep-pad) -> PixelShuffle(2) ->
    // conv3x3(out->out, rep-pad).
    ggml_tensor* resampler(ggml_context* ctx, ggml_tensor* x,
                           const std::string& p) const {
        ggml_tensor* a = conv3x3_rep(ctx, x, p + ".0");
        a = pixel_shuffle2(ctx, ggml_cont(ctx, a));
        return conv3x3_rep(ctx, a, p + ".2");
    }

    ggml_tensor* conv1x1_p(ggml_context* ctx, ggml_tensor* x,
                           const std::string& p) const {
        // lev9: ph16 takes the F16-weight + F16-output path; conv_2d_p16
        // casts the F16 activation to F32 at the im2col boundary itself.
        ggml_tensor* wt = w((p + ".weight").c_str());
        if (ph16()) wt = w16(ctx, wt);
        ggml_tensor* r = conv_2d_p16(ctx, wt, x, 1, 1, 0, 0, 1, 1,
                                     ph16() ? GGML_TYPE_F16 : GGML_TYPE_F32);
        ggml_tensor* b = w((p + ".bias").c_str());
        if (r->type == GGML_TYPE_F16) b = w16(ctx, b);
        return ggml_add(ctx, r, bias4(ctx, b, r->ne[2]));
    }

    bool init(const GGUFModel& model, Backend be_, int s, int h, int w,
              const RuntimeOptions& opts_) override;
    // opt into CUDA dequant staging (see the hook comment in Impl): pi4's
    // deep stack + massive activations chaotically amplify MMQ's q8_1
    // activation-quantization noise on degenerate inputs. The CPU side is
    // covered by cpu_dequant_prefixes() (Hiera encoder = "enc.blocks"; NOT
    // "enc.", which would also stage the encoder->decoder projection).
    bool dequant_quant_on_cuda() const override { return true; }
    // 2026-12-08: stage EVERY quantized prefix EXCEPT the scale head.
    // Prefix attribution on the kart gate frames (q8_0 CUDA, 512x512 S=2,
    // --tracking, vs the /tmp/mapggml/ref/pi4_kart_trk torch ref, torch scale
    // 4.978844) splits the 366 quantized tensors in two:
    //   prefix staged            scale rel   local_points med_rel
    //   none (native int8)        0.00497     0.00907
    //   enc.blocks (108)          0.00497     0.00907   (md5-identical to none)
    //   trk.head (108)            0.00497     0.00907   (md5-identical to none)
    //   mmask.encoder (64)        0.00497     0.00907   (md5-identical to none)
    //   mhead. (23)               0.00497     0.00907   (md5-identical to none)
    //   mdec. (22)                0.00497     0.00907   (md5-identical to none)
    //   enc.projection (1)        0.00497     0.00907   (md5-identical to none)
    //   ref.network (11)          0.00497     0.00907   (geometry differs only)
    //   gdec. (22)                0.00468     0.00944
    //   shead. (7)                0.00765     0.01036   <-- the only regression
    //   ALL quantized (366)       0.00682     0.01042
    // (1) 326 of the 366 are numerically INERT: every weight consumed through
    //     w16()/w16s() ends up as f16(dequant(q8_0)) either way — staged F32 it
    //     is retyped at load (finalize_f16_weights), left quantized it is
    //     dequantized+cast by an in-graph node. Staging them therefore only
    //     moves WHERE the cast happens (245 island weights / 1 MB -> 371 /
    //     529 MB at load), which is why `none` is the SLOWEST variant
    //     (172.3 ms) while being bit-identical to `enc.blocks` (165.1 ms).
    // (2) Only ref.network / gdec. / shead. are numerically active, and the
    //     scale is fully determined by {gdec., shead.}: this list's scale
    //     equals the gdec.-only value exactly.
    // The floor is the q8_0 WEIGHT error, not the arithmetic: --f32-accuracy
    // (every Q8_0 weight dequantized per call, TF32 off = the exact-F32
    // evaluation of the q8_0 model) is the WORST variant on these frames
    // (scale 0.00894, lp 0.01199) while the f32 weight tier reaches 0.00041.
    // So the 0.005-0.009 band is the q8_0 weights themselves and the staging
    // variants only shuffle it; `shead.` staged being worse than `shead.` in
    // int8 is not a precision effect that can be reasoned about, which is why
    // the choice is empirical.
    // Shipping this list gives kart scale 0.00468 / lp 0.00945 / p50 161.5 ms /
    // buffer 1.96 GB against the old all-staged 0.00682 / 0.01042 / 160.8 ms /
    // 2.00 GB and the CPU cell's 0.00501 — i.e. the CPU scale floor (slightly
    // better) at the same speed. The teaser identical-frame pair (OOD) moves
    // the other way: 0.00912 all-staged -> 0.01586 here, still better than
    // that pair's CPU cell (0.02225). MAPGGML_CUDA_DEQUANT_PREFIXES overrides
    // this list for A/B runs.
    std::vector<const char*> cuda_dequant_prefixes() const override {
        return {"trk.head", "enc.blocks", "mmask.encoder", "ref.network",
                "mhead.", "gdec.", "mdec.", "enc.projection"};
    }
    std::vector<const char*> cpu_dequant_prefixes() const override {
        return {"enc.blocks"};
    }
    bool build_main();
    // lev22: after every graph is built, replace the in-graph weight casts
    // retyped by w16() with load-time F16 data (see w16)
    bool finalize_f16_weights();
    bool build_graph_a();
    bool build_graph_b();
    bool run(const float* imgs, VGGTOutputs& out) override;

    // sparse-refiner helpers (defined out-of-line below)
    // submanifold conv3x3x3 via 27 get_rows + strided (C,C)-slice mul_mats
    ggml_tensor* submconv(ggml_context* ctx, ggml_tensor* x, int level,
                          const std::string& p);
    ~Pi4Impl() override;
    // SparseResidual body: silu(LN(x, eps 1e-6)) -> conv -> silu -> conv -> +x
    ggml_tensor* residual_body(ggml_context* ctx, ggml_tensor* x, int level,
                               const std::string& p);
    // lev23: x {C, cap} + the sentinel zero row as a cpy straight into the
    // first cap rows of the persistent `full` {C, cap+1} (whose last row is
    // zero for the lifetime of graph B). Replaces cast + ggml_concat.
    ggml_tensor* aug_cpy(ggml_context* ctx, ggml_tensor* x, ggml_tensor* full);
    // the per-level f16 conv source {kCh[level], al(level)+1}, created on
    // first use (inside build_graph_b, before bbuf is allocated)
    ggml_tensor* aug16(int level);
    // host phase 1: rebuild per-level active sets from the current
    // log-depth field (pure host compute, no backend writes). Must run
    // BEFORE the capacity decision so n_alive[] is known.
    bool build_refiner_slots(const std::vector<float>& log_depth);
    // host phase 2: fill neighbor/pool/upsample indices + features. Must
    // run AFTER graph B's capacity is finalized: missing-neighbor
    // sentinels address the zero row at index gb_caps[l].
    bool fill_refiner_indices(const std::vector<float>& log_depth,
                              const std::vector<float>& rays_x,
                              const std::vector<float>& rays_y);
    // upload the host index buffers into graph B's input tensors
    void upload_refiner_indices();
    // b_cond is frame-invariant across the 3 refiner iterations: transpose
    // + upload once per frame (and again whenever graph B is rebuilt)
    void upload_cond();
    // tracking (phase 2): static graphs built once at init (fixed shapes),
    // run_tracker drives the 5-iteration RAFT loop after the motion tokens
    // are read out of the main graph.
    bool build_graph_t0();
    bool build_graph_t1();
    bool run_tracker(VGGTOutputs& out);
    // bilinear warp gather indices/weights from the current flow (host);
    // align_corners=True cancels warp()'s grid normalization, so sampling
    // happens at pixel coords (x+fx, y+fy) with ZERO padding outside.
    void fill_warp_indices();
    // convex-upsample static 3x3 neighbor rows + bicubic pos-embed rows
    void build_trk_static_tables();
    // Keys A=-0.75 bicubic kernel, non-antialias (same kernel as Pi3Impl's
    // cubic_w_nonaa, verified 2.4e-7 vs F.interpolate(antialias=False))
    static float cubic_w_nonaa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.25f * at - 2.25f) * at * at + 1.0f;
        if (at < 2.0f)
            return ((-0.75f * at + 3.75f) * at - 6.0f) * at + 3.0f;
        return 0.0f;
    }
    ggml_tensor* rgb_residual(ggml_context* ctx, ggml_tensor* x,
                              const std::string& p, int k, int stride);
    // N-aware PixelShuffle(2): the shared pixel_shuffle2 folds the batch
    // into Co (reshape targets drop ne3) and only works at N=1; the
    // tracking pyramid/convex upsample run batched over S frames.
    ggml_tensor* pixel_shuffle2n(ggml_context* ctx, ggml_tensor* a) const;
    ggml_tensor* convex_upsample(ggml_context* ctx, ggml_tensor* field,
                                 ggml_tensor* weights);
    // motion mask (p2s7): static tables + single-frame Hiera graph + host
    // driver (per-frame 1024 resize/upload, sigmoid readout, lift_tracks)
    void build_mm_static_tables();
    bool build_graph_mm();
    bool run_mmask(const float* imgs, VGGTOutputs& out);
    // one Hiera block: x {W,H,C,1} -> {Ho,Ho,odim,1}; win=0 = global attn
    ggml_tensor* hiera_block(ggml_context* ctx, ggml_tensor* x, int idx,
                             int dim, int odim, int nheads, int win, bool ds,
                             ggml_tensor* pidx, ggml_tensor* uidx, int Ho);
};

// -----------------------------------------------------------------
// Pi4Impl implementation (out-of-line: the struct above is the header part).

VGGTRuntime::Pi4Impl::~Pi4Impl() {
    free_graph_b();
    if (agalloc) { ggml_gallocr_free(agalloc); agalloc = nullptr; }
    if (abuf) { ggml_backend_buffer_free(abuf); abuf = nullptr; }
    if (actx) { ggml_free(actx); actx = nullptr; }
    if (dgalloc) { ggml_gallocr_free(dgalloc); dgalloc = nullptr; }   // lev20 graph D
    if (dctxg) { ggml_free(dctxg); dctxg = nullptr; }
    if (dctx) { ggml_free(dctx); dctx = nullptr; }
    if (t0alloc) ggml_gallocr_free(t0alloc);
    if (t0ibuf) ggml_backend_buffer_free(t0ibuf);
    if (t0ctx) ggml_free(t0ctx);
    if (t0ictx) ggml_free(t0ictx);
    if (t1alloc) ggml_gallocr_free(t1alloc);
    if (t1ibuf) ggml_backend_buffer_free(t1ibuf);
    if (t1ctx) ggml_free(t1ctx);
    if (t1ictx) ggml_free(t1ictx);
    if (mmalloc) ggml_gallocr_free(mmalloc);
    if (mmibuf) ggml_backend_buffer_free(mmibuf);
    if (mmctx) ggml_free(mmctx);
    if (mmictx) ggml_free(mmictx);
}

bool VGGTRuntime::Pi4Impl::finalize_f16_weights() {
    weights_final = true;
    if (f16_staged.empty() || !wbuf) return true;
    const auto t0 = std::chrono::steady_clock::now();
    ggml_backend_buffer_t old = wbuf;
    // (1) shadow every weight over its OLD bytes. The staged set is
    //     shadowed as F32 over its pre-retype location (cast source).
    //     Weights are plain contiguous ggml_new_tensor products, so a fresh
    //     tensor with the same ne/type reproduces the old byte layout.
    //     The shadow keeps the weight's OWN buffer instead of wbuf: a backend
    //     may cap one buffer's size (Vulkan: 1 GiB), making wbuf a ggml
    //     multi-buffer whose outer context is not a backend buffer context.
    ggml_context* sctx = ggml_init(
        {ggml_tensor_overhead() * wt.size() + (1u << 10), nullptr, true});
    if (!sctx) return false;
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> plan;  // (shadow, dst)
    plan.reserve(wt.size());
    for (const auto& [name, t] : wt) {
        const bool staged = f16_staged.count(t) != 0;
        ggml_tensor* s = ggml_new_tensor(
            sctx, staged ? GGML_TYPE_F32 : t->type, 4, t->ne);
        s->buffer = t->buffer;
        s->data = t->data;
        plan.emplace_back(s, t);
    }
    // (2) drop the old buffer, allocate wbuf again honoring final types
    //     (ggml_backend_alloc_ctx_tensors only touches data==NULL tensors
    //     and ggml_backend_tensor_alloc asserts on a pre-set buffer)
    for (const auto& [name, t] : wt) {
        t->buffer = nullptr;
        t->data = nullptr;
    }
    wbuf = ggml_backend_alloc_ctx_tensors(wctx, be.handle);
    if (!wbuf) {
        for (const auto& [s, t] : plan) {
            t->buffer = s->buffer;
            t->data = s->data;
        }
        wbuf = old;
        ggml_free(sctx);
        return false;
    }
    // (3) ONE graph of cpy / scale+cpy nodes reads the shadows — the same
    //     ops the removed in-graph casts ran, so the F16 bytes are the same
    ggml_context* cctx = nullptr;
    ggml_gallocr_t cg = nullptr;
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> casts;
    size_t bytes16 = 0;
    const size_t kN = f16_staged.size() * 2 + 8;
    cctx = ggml_init({ggml_tensor_overhead() * kN +
                          ggml_graph_overhead_custom(kN, false),
                      nullptr, true});
    bool ok = cctx != nullptr;
    if (ok) {
        for (const auto& [s, t] : plan) {
            if (!f16_staged.count(t)) continue;
            ggml_tensor* x = f16_hw.count(t)
                                 ? ggml_scale(cctx, s, 1.0f / kF16ActScale)
                                 : s;
            ggml_tensor* c = ggml_cast(cctx, x, GGML_TYPE_F16);
            ggml_set_output(c);
            casts.emplace_back(c, t);
            bytes16 += ggml_nbytes(c);
        }
        ggml_cgraph* graph = ggml_new_graph_custom(cctx, (size_t)kN, false);
        for (const auto& [c, t] : casts) ggml_build_forward_expand(graph, c);
        cg = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        ok = ggml_gallocr_alloc_graph(cg, graph);
        for (int i = 0; ok && i < ggml_graph_n_nodes(graph); i++) {
            ggml_tensor* n = ggml_graph_node(graph, i);
            ok = n->buffer != nullptr &&
                 (n->src[0] == nullptr || n->src[0]->buffer != nullptr);
            if (!ok) {
                log_error("pi4: cast graph node %d (%s) has an unallocated "
                          "buffer", i, ggml_op_desc(n));
            }
        }
        if (ok) {
            ggml_backend_graph_compute(be.handle, graph);
            ggml_backend_synchronize(be.handle);
        }
    }
    if (!ok) {
        log_error("pi4: F16 weight staging cast graph failed");
    } else {
        // (4) move every other weight into its new slot (device copy on
        //     CUDA; a backend without buffer copy_tensor would host round
        //     trip), then (5) rebind the weight views
        for (const auto& [s, t] : plan) {
            if (!f16_staged.count(t)) ggml_backend_tensor_copy(s, t);
        }
        for (const auto& [c, t] : casts) ggml_backend_tensor_copy(c, t);
        if (getenv("MAPGGML_F16W_VERIFY")) {
            // diagnostic: read every weight back. non-staged ones must equal
            // their old bytes (tests the move); staged ones must equal the
            // host f32->f16 of their old bytes (tests the cast graph)
            size_t bad_move = 0, bad_cast = 0, n_cast = 0;
            for (const auto& [s, t] : plan) {
                const size_t nb = ggml_nbytes(t);
                std::vector<uint8_t> got(nb);
                ggml_backend_tensor_get(t, got.data(), 0, nb);
                if (!f16_staged.count(t)) {
                    std::vector<uint8_t> ref(nb);
                    ggml_backend_tensor_get(s, ref.data(), 0, nb);
                    if (memcmp(ref.data(), got.data(), nb)) bad_move++;
                } else {
                    const size_t n = ggml_nelements(t);
                    std::vector<float> ref(n);
                    ggml_backend_tensor_get(s, ref.data(), 0, n * sizeof(float));
                    if (f16_hw.count(t)) for (auto& v : ref) v /= kF16ActScale;
                    const auto* h = reinterpret_cast<const ggml_fp16_t*>(got.data());
                    for (size_t i = 0; i < n; i++) {
                        n_cast++;
                        if (ggml_fp16_to_fp32(h[i]) != ref[i]) bad_cast++;
                    }
                }
            }
            log_info("pi4: F16W verify: bad_move=%zu bad_cast=%zu/%zu",
                     bad_move, bad_cast, n_cast);
            if (getenv("MAPGGML_F16W_VERIFY")[0] == '2') {
                for (const auto& [s, t] : plan) {
                    const size_t nb = ggml_nbytes(t);
                    f16w_off[t] = f16w_snap.size();
                    f16w_snap.resize(f16w_snap.size() + nb);
                    ggml_backend_tensor_get(t, f16w_snap.data() + f16w_off[t], 0, nb);
                }
            }
        }
        // (5) every graph node VIEWING a weight (residual_scales /
        //     register_tokens views, ...) captured the old wbuf address at
        //     ggml_gallocr_alloc_graph time, and gallocr only re-inits a view
        //     whose buffer is NULL — rebind them to the new addresses
        for (ggml_cgraph* g : {graph, graph_a, graph_b, graph_d, graph_t0,
                               graph_t1, graph_mm}) {
            if (!g) continue;
            for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
                ggml_tensor* n = ggml_graph_node(g, i);
                if (n->view_src && n->buffer) {
                    n->buffer = nullptr;
                    ggml_backend_view_init(n);
                }
            }
        }
        log_info("pi4: %zu island weights staged F16 (%.0f MB) in %.0f ms",
                 casts.size(), bytes16 / 1e6,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count());
    }
    if (cg) ggml_gallocr_free(cg);
    if (cctx) ggml_free(cctx);
    ggml_free(sctx);
    ggml_backend_buffer_free(old);
    return ok;
}

bool VGGTRuntime::Pi4Impl::init(const GGUFModel& model, Backend be_, int s,
                                int h, int w, const RuntimeOptions& opts_) {
    m = &model;
    be = be_;
    S = s;
    H = h;
    W = w;
    opts = opts_;
    C = m->meta.embed_dim;
    nh = m->meta.num_heads;
    dh = C / nh;
    Hp = H / m->meta.patch_size;
    Wp = W / m->meta.patch_size;
    P = Hp * Wp;
    Nd = kPrefixDec + P;
    N0 = H * W;
    for (int l = 0; l < 5; l++) {
        Hl[l] = H >> l;
        Wl[l] = W >> l;
        // REACHABLE dims compound: child coord = parent coord >> 1, so an odd
        // parent dim leaves child coords one past the Hl grid (518 -> 259 ->
        // 130 -> 65 -> 33 vs Hl 259 -> 129 -> 64 -> 32). The direct-address
        // table is indexed by reachable dims (lev14 S3 fix: a Wl pitch aliased
        // those cells into the next row on odd grids). == Hl/Wl for 512.
        Rh[l] = l == 0 ? H : (Rh[l - 1] + 1) / 2;
        Rw[l] = l == 0 ? W : (Rw[l - 1] + 1) / 2;
    }
    log_info("pi4: S=%d %dx%d patches %dx%d dec_tokens=%d (refiner slots "
             "are data-dependent, rebuilt per iteration)",
             S, W, H, Wp, Hp, Nd);
    // host scratch for the sparse refiner (level-0 rows + level-0 slot
    // coordinates; pooled levels grow per iteration)
    slot_r[0].resize(N0);
    slot_c[0].resize(N0);
    slot_z[0].resize(N0);
    pool_cnt.resize(N0);
    bins_scratch.resize(N0);

    const auto t0 = std::chrono::steady_clock::now();
    if (!stage_weights()) return false;

    // ---- host rope tables ----
    // encoder periodic rotary (checkpoint periods buffer, f32)
    const HostTensor* periods_ht = m->tensor("enc.periods");
    if (!periods_ht) {
        log_error("pi4: enc.periods buffer missing from GGUF");
        return false;
    }
    std::vector<float> periods(16);
    {
        // buffer stored f32 (converter keeps buffers F32)
        memcpy(periods.data(), periods_ht->data.data(), 16 * sizeof(float));
    }
    std::vector<float> enc_rows_cos, enc_rows_sin;
    build_rope_rows_pi4_encoder(Hp, Wp, periods.data(), enc_rows_cos, enc_rows_sin);
    const int Nenc = kPrefixEnc + P;
    spread_heads(dh, nh, Nenc, S, enc_rows_cos, host_cos_enc);
    spread_heads(dh, nh, Nenc, S, enc_rows_sin, host_sin_enc);
    // decoder grid rope (y/x halves)
    std::vector<float> fy, fxs, fy_s, fx_s;
    build_grid_rope_half(Hp, Wp, kPrefixDec, 0, fy, fy_s);
    build_grid_rope_half(Hp, Wp, kPrefixDec, 1, fxs, fx_s);
    spread_heads(32, nh, Nd, S, fy, host_cos_fy);
    spread_heads(32, nh, Nd, S, fy_s, host_sin_fy);
    spread_heads(32, nh, Nd, S, fxs, host_cos_fx);
    spread_heads(32, nh, Nd, S, fx_s, host_sin_fx);
    // camera head grid rope (12 heads, same positions)
    spread_heads(32, 12, Nd, S, fy, host_cos_my);
    spread_heads(32, 12, Nd, S, fy_s, host_sin_my);
    spread_heads(32, 12, Nd, S, fxs, host_cos_mx);
    spread_heads(32, 12, Nd, S, fx_s, host_sin_mx);
    // metric head: k/v over ALL patch tokens (B=1 frame-major flatten),
    // q roped at the frame-0 patch-0 position (row 1, col 1)
    std::vector<float> sy, sy_s, sx, sx_s;
    build_grid_rope_half(Hp, Wp, kPrefixDec, 0, sy, sy_s);   // reused: +1 base rows
    build_grid_rope_half(Hp, Wp, kPrefixDec, 1, sx, sx_s);
    // k rows: flatten (s, p) — row t = s*P + p keeps the (row+1, col+1) coords
    {
        std::vector<float> ky((size_t)S * P * 32), ky_s((size_t)S * P * 32);
        std::vector<float> kx((size_t)S * P * 32), kx_s((size_t)S * P * 32);
        for (int s2 = 0; s2 < S; s2++)
            for (int p2 = 0; p2 < P; p2++) {
                const int t = kPrefixDec + p2;   // patch row in the (5+P) table
                memcpy(&ky[((size_t)s2 * P + p2) * 32], &sy[(size_t)t * 32], 32 * sizeof(float));
                memcpy(&ky_s[((size_t)s2 * P + p2) * 32], &sy_s[(size_t)t * 32], 32 * sizeof(float));
                memcpy(&kx[((size_t)s2 * P + p2) * 32], &sx[(size_t)t * 32], 32 * sizeof(float));
                memcpy(&kx_s[((size_t)s2 * P + p2) * 32], &sx_s[(size_t)t * 32], 32 * sizeof(float));
            }
        spread_heads(32, 12, S * P, 1, ky, host_cos_sy);
        spread_heads(32, 12, S * P, 1, ky_s, host_sin_sy);
        spread_heads(32, 12, S * P, 1, kx, host_cos_sx);
        spread_heads(32, 12, S * P, 1, kx_s, host_sin_sx);
    }
    // q row = frame-0 patch-0 position (row 1, col 1)
    {
        std::vector<float> qy(32), qy_s(32), qx(32), qx_s(32);
        for (int j = 0; j < 16; j++) {
            const double a = std::pow(100.0, -(double)j / 16.0);  // coord 1
            qy[j] = qy[j + 16] = (float)std::cos(a);
            qy_s[j] = qy_s[j + 16] = (float)std::sin(a);
            qx[j] = qx[j + 16] = (float)std::cos(a);
            qx_s[j] = qx_s[j + 16] = (float)std::sin(a);
        }
        spread_heads(32, 12, 1, 1, qy, host_cos_qy);
        spread_heads(32, 12, 1, 1, qy_s, host_sin_qy);
        spread_heads(32, 12, 1, 1, qx, host_cos_qx);
        spread_heads(32, 12, 1, 1, qx_s, host_sin_qx);
    }
    // pyramid coordinate tables (aspect-ratio spans, channels fastest:
    // torch (2, Hl, Wl) -> ne {Wl, Hl, 2})
    {
        const double ar = (double)Wp / (double)Hp;
        const double den = std::sqrt(ar * ar + 1.0);
        const double span_h = ar / den, span_v = 1.0 / den;
        for (int l = 0; l < 5; l++) {
            const int wl = Wp << l, hl = Hp << l;
            host_uv[l].assign((size_t)wl * hl * 2, 0.0f);
            for (int yy = 0; yy < hl; yy++)
                for (int xx = 0; xx < wl; xx++) {
                    // torch linspace(-span*(N-1)/N, +span*(N-1)/N, N)
                    const double ux = -span_h * (wl - 1) / wl +
                        2.0 * span_h * (wl - 1) / wl * ((double)xx / (double)(wl - 1));
                    const double uy = -span_v * (hl - 1) / hl +
                        2.0 * span_v * (hl - 1) / hl * ((double)yy / (double)(hl - 1));
                    // ggml ne {wl, hl, 2}: addr = x + wl*y + wl*hl*ch
                    // (channel SLOWEST — torch (2, Hl, Wl) C-order)
                    host_uv[l][(size_t)xx + (size_t)wl * yy] = (float)ux;
                    host_uv[l][(size_t)xx + (size_t)wl * yy + (size_t)wl * hl] = (float)uy;
                }
        }
    }

    if (!build_main()) return false;
    const auto t1 = std::chrono::steady_clock::now();
    if (!build_graph_a()) return false;
    const auto t2 = std::chrono::steady_clock::now();
    if (dg_on && !epi() && !build_graph_d()) return false;   // lev20 epilogue graph
    // (lev21: with the epilogue in graph B's tail there is no graph D)
    // graph B is NOT built here: its tensor widths follow the data-dependent
    // refiner active sets (n_alive), so it is (re)built per iteration in
    // run() whenever the active-set sizes change.
    if (opts.tracking) {
        // tracking grids are FIXED by the input resolution: static T0/T1
        // graphs are built once here and reused across the 5 RAFT iters.
        h2 = H / 2; w2 = W / 2; Npix = h2 * w2; Ntot = S * Npix;
        Pt = (h2 / 4) * (w2 / 4);
        build_trk_static_tables();
        if (!build_graph_t0()) return false;
        if (!build_graph_t1()) return false;
        build_mm_static_tables();
        if (!build_graph_mm()) return false;
    }
    // every w16()/w16s() call of every graph has happened: freeze the
    // weight types and upload (a later call — graph B rebuilds — falls back
    // to the in-graph cast, so nothing is ever left without data)
    if (!finalize_f16_weights()) return false;
    build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    build_ms_a = std::chrono::duration<double, std::milli>(t2 - t1).count();
    build_ms_b = 0.0;
    return true;
}

bool VGGTRuntime::Pi4Impl::build_main() {
    // w16cache cast nodes live in gctx, which is recreated below — drop
    // stale entries from the previous build (weight keys stay valid).
    w16cache.clear();
    w16scache.clear();
    // static inputs get their OWN backend buffer (gallocr would recycle them)
    ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
    if (!ictx) return false;
    in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
    ggml_set_input(in_images);
    in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
    in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
    const int Nenc = kPrefixEnc + P;
    in_cos_enc = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nenc, S);
    in_sin_enc = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nenc, S);
    ggml_set_input(in_cos_enc);
    ggml_set_input(in_sin_enc);
    in_cos_fy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, nh, Nd, S);
    in_sin_fy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, nh, Nd, S);
    in_cos_fx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, nh, Nd, S);
    in_sin_fx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, nh, Nd, S);
    ggml_set_input(in_cos_fy); ggml_set_input(in_sin_fy);
    ggml_set_input(in_cos_fx); ggml_set_input(in_sin_fx);
    in_cos_my = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, Nd, S);
    in_sin_my = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, Nd, S);
    in_cos_mx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, Nd, S);
    in_sin_mx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, Nd, S);
    ggml_set_input(in_cos_my); ggml_set_input(in_sin_my);
    ggml_set_input(in_cos_mx); ggml_set_input(in_sin_mx);
    in_cos_sy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, S * P, 1);
    in_sin_sy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, S * P, 1);
    in_cos_sx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, S * P, 1);
    in_sin_sx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, S * P, 1);
    ggml_set_input(in_cos_sy); ggml_set_input(in_sin_sy);
    ggml_set_input(in_cos_sx); ggml_set_input(in_sin_sx);
    in_cos_qy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, 1, 1);
    in_sin_qy = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, 1, 1);
    in_cos_qx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, 1, 1);
    in_sin_qx = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 32, 12, 1, 1);
    ggml_set_input(in_cos_qy); ggml_set_input(in_sin_qy);
    ggml_set_input(in_cos_qx); ggml_set_input(in_sin_qx);
    in_one4 = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_set_input(in_one4);

    const size_t kNodes = 40000;
    ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                            ggml_graph_overhead_custom(kNodes, false),
                        nullptr, true};
    gctx = ggml_init(gp);
    if (!gctx) return false;

    // ---- encoder ----
    ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
    ggml_tensor* x = conv_2d_f32(gctx, w("enc.patch_embed.weight"), img,
                                 m->meta.patch_size, m->meta.patch_size, 0, 0);
    x = ggml_add(gctx, x, bias4(gctx, w("enc.patch_embed.bias"), C));
    x = ggml_cont(gctx, ggml_permute(gctx, x, 1, 2, 0, 3));   // {C, Wp, Hp, S}
    x = ggml_reshape_3d(gctx, x, C, P, S);                    // {C, P, S}
    // --f16-act island entry: patch_embed stays F32 (the input IS the
    // image); the token highway runs F16 at 1/kF16ActScale (outlier
    // channels overflow raw F16 — see kF16ActScale comment).
    // lev11 NEGATIVE (reverted): a default-on encoder island (decoupled
    // from f16a()) saves ~5 ms stage1 but the f16 depth perturbation
    // spreads points into more refiner voxels -> graph B rebuilds every
    // iteration + bigger submconv = +18..78 ms stage3, NET NEGATIVE.
    // lev12-D REVERSED that verdict (2026-11-24, §5.18): with the current
    // MONOTONIC gb_caps (max(old, alive*1.1+1)) the churn no longer
    // reproduces — GB_TRACE shows ONE rebuild on kart AND teaser, enc16
    // on/off n_alive within 0.2%, stage3 flat. The lev11 churn was a
    // property of the then-current capacity policy, not of the island.
    // Same-load 5-round A/B: geo p50 214.9 -> 203.0 ms (−11.9, 4/5 rounds
    // on-wins), stage1 −6 ms stable. So the island is now DEFAULT-ON on
    // CUDA non-f32 weights (dec16/ph16 pattern); MAPGGML_NO_ENC16=1 is
    // the same-binary A/B ctrl. The f32 WEIGHT tier keeps F32 (tightest
    // tracks floor, same guard as dec16); CPU/Vulkan keep their paths.
    static const bool no_enc16 = getenv("MAPGGML_NO_ENC16") != nullptr;
    const bool enc16 = f16a() ||
        (!no_enc16 && be.name.rfind("CUDA", 0) == 0 &&
         m->meta.dtype != "f32");
    if (enc16) x = ggml_cast(gctx, ggml_scale(gctx, x, 1.0f / kF16ActScale),
                             GGML_TYPE_F16);
    ggml_tensor* pre = ggml_repeat(gctx, w("enc.prefix_tokens"),
                                   ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C,
                                                      kPrefixEnc, S));
    if (enc16) pre = ggml_cast(gctx,
        ggml_scale(gctx, pre, 1.0f / kF16ActScale), GGML_TYPE_F16);
    x = ggml_concat(gctx, pre, x, 1);                         // {C, Nenc, S}
    // rope tables are F32 static inputs; the island needs F16 copies
    // (cast once per build, shared by all 18 blocks via the cache).
    ggml_tensor* cos_enc = in_cos_enc;
    ggml_tensor* sin_enc = in_sin_enc;
    if (enc16) {
        cos_enc = w16(gctx, in_cos_enc);
        sin_enc = w16(gctx, in_sin_enc);
    }
    ggml_tensor* inter1 = nullptr, *inter2 = nullptr;
    for (int i = 0; i < m->meta.depth; i++) {
        if (enc16) {
            x = block4_16(gctx, x, "enc.blocks." + std::to_string(i), C, nh,
                          cos_enc, sin_enc, Nenc, S);
        } else {
            x = block4(gctx, x, "enc.blocks." + std::to_string(i), C, nh, false,
                       in_cos_enc, in_sin_enc, nullptr, nullptr, nullptr, nullptr,
                       Nenc, S, nullptr, true);
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && (i == 0 || i == 11 || i == 17))
            dump_node(x, "p4_enc_blk" + std::to_string(i));
#endif
        if (i == 11 || i == 17) {
            // intermediate: final norm over ALL tokens, then patch slice
            ggml_tensor* t = enc16
                ? ln16(gctx, x, w("enc.norm.weight"), w("enc.norm.bias"), 1e-5f)
                : ln(gctx, x, w("enc.norm.weight"), w("enc.norm.bias"), 1e-5f);
            t = ggml_view_3d(gctx, t, C, P, S, t->nb[1], t->nb[2],
                             (size_t)kPrefixEnc * C * ggml_type_size(t->type));
            t = ggml_cont(gctx, t);
            if (i == 11) inter1 = t; else inter2 = t;
        }
    }
    ggml_tensor* enc_cat = ggml_concat(gctx, inter1, inter2, 0);  // {2048, P, S}
    ggml_tensor* enc_out = enc16
        ? lin16(gctx, enc_cat, w("enc.projection.weight"),
                w("enc.projection.bias"))
        : lin(gctx, enc_cat, w("enc.projection.weight"),
              w("enc.projection.bias"));                   // {C, P, S}
    // no exit rescale: the enc.norm taps already left the scaled highway
    // domain (LN is scale-invariant), so enc_out is in the true domain.
    if (enc16) enc_out = ggml_cast(gctx, enc_out, GGML_TYPE_F32);  // island exit
    ggml_set_output(enc_out);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) dump_node(enc_out, "p4_enc_out");
#endif

    // ---- geometry decoder ----
    ggml_tensor* reg = w("gdec.register_tokens");               // gguf ne {C, 5, 1}
    ggml_tensor* reg_all = ggml_repeat(
        gctx, ggml_view_3d(gctx, reg, C, kPrefixDec, 1, reg->nb[1], reg->nb[2], 0),
        ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, kPrefixDec, S));
    ggml_tensor* features = ggml_concat(gctx, reg_all, enc_out, 1);  // {C, Nd, S}
    // torch also returns `initial` (the pre-decoder tokens) for the phase-2
    // motion decoder; the geometry path never reads it back.
    [[maybe_unused]] ggml_tensor* initial = features;
    // lev8 island entry: the F32 concat stays `initial` (motion decoder /
    // camera head read F32); the geometry loop runs on its own F16 copy.
    // s=1 — the all-step probe measured global max 5.74 (see dec16()).
    const bool d16 = dec16();
    ggml_tensor *cos_fy = in_cos_fy, *sin_fy = in_sin_fy,
                *cos_fx = in_cos_fx, *sin_fx = in_sin_fx;
    if (d16) {
        features = ggml_cast(gctx, features, GGML_TYPE_F16);
        cos_fy = w16(gctx, in_cos_fy); sin_fy = w16(gctx, in_sin_fy);
        cos_fx = w16(gctx, in_cos_fx); sin_fx = w16(gctx, in_sin_fx);
    }
    for (int step = 0; step < m->meta.aa_depth; step++) {
        ggml_tensor* fg = time_gates(gctx, "gdec.frame_gates", step,
                                     m->meta.aa_depth, in_one4);
        if (d16) {
            features = block4_16(gctx, features, "gdec.frame_block", C, nh,
                                 nullptr, nullptr, Nd, S, 1e-5f, true,
                                 cos_fy, sin_fy, cos_fx, sin_fx,
                                 ggml_cast(gctx, fg, GGML_TYPE_F16), false);
        } else {
            features = block4(gctx, features, "gdec.frame_block", C, nh, true,
                              nullptr, nullptr, in_cos_fy, in_sin_fy, in_cos_fx,
                              in_sin_fx, Nd, S, fg, true);
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && step == 0)
            dump_node(d16 ? ggml_cast(gctx, features, GGML_TYPE_F32) : features,
                      "p4_dec_step0_frame");
#endif
        ggml_tensor* xg = ggml_reshape_3d(gctx, features, C, Nd * S, 1);
        ggml_tensor* gg = time_gates(gctx, "gdec.global_gates", step,
                                     m->meta.aa_depth, in_one4);
        if (d16) {
            xg = block4_16(gctx, xg, "gdec.global_block", C, nh,
                           nullptr, nullptr, Nd * S, 1, 1e-5f, true,
                           nullptr, nullptr, nullptr, nullptr,
                           ggml_cast(gctx, gg, GGML_TYPE_F16), false);
        } else {
            xg = block4(gctx, xg, "gdec.global_block", C, nh, true, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, Nd * S, 1,
                        gg, true);
        }
        features = ggml_cont(gctx, ggml_reshape_3d(gctx, xg, C, Nd, S));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && step == 0)
            dump_node(d16 ? ggml_cast(gctx, features, GGML_TYPE_F32) : features,
                      "p4_dec_step0_global");
#endif
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && step == 0)
            dump_node(d16 ? ggml_cast(gctx, features, GGML_TYPE_F32) : features,
                      "p4_dec_step0");   // legacy name
#endif
    }
    if (d16) {
        features = block4_16(gctx, features, "gdec.readout", C, nh,
                             nullptr, nullptr, Nd, S, 1e-5f, true,
                             cos_fy, sin_fy, cos_fx, sin_fx, nullptr, false);
        // island exit: the readout output is the raw residual stream (no
        // LN tap to leave the domain) — cast back for the F32 consumers
        // (out_geom / camera head / motion spatial_condition); s=1, no
        // rescale needed.
        features = ggml_cast(gctx, features, GGML_TYPE_F32);
    } else {
        features = block4(gctx, features, "gdec.readout", C, nh, true, nullptr,
                          nullptr, in_cos_fy, in_sin_fy, in_cos_fx, in_sin_fx,
                          Nd, S, nullptr, true);
    }
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) dump_node(features, "p4_readout_out");
#endif
    // ---- motion decoder (tracking only; official MotionDecoder) ----
    // Starts from the geometry decoder's INITIAL tokens (register+encoder
    // concat, `initial` above), runs motion_steps frame/global steps where
    // each block is conditioned on the geometry READOUT features via
    // SpatialCondition, then a rope readout. The geometry path is untouched
    // when opts.tracking is off (existing gates stay bit-identical).
    if (opts.tracking) {
        ggml_tensor* mf = initial;
        for (int step = 0; step < m->meta.motion_steps; step++) {
            ggml_tensor* fmod[4];
            spatial_condition(gctx, features, "mdec.frame_condition",
                              step, fmod);
            ggml_tensor* fg = time_gates(gctx, "mdec.frame_gates", step,
                                         m->meta.motion_steps, in_one4);
            mf = block4(gctx, mf, "mdec.frame_block", C, nh, true,
                        nullptr, nullptr, in_cos_fy, in_sin_fy, in_cos_fx,
                        in_sin_fx, Nd, S, fg, true, fmod);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && step == 0)
                dump_node(mf, "p4_mdec_step0_frame");
#endif
            ggml_tensor* xg = ggml_reshape_3d(gctx, mf, C, Nd * S, 1);
            ggml_tensor* ggeom = ggml_reshape_3d(gctx, features, C, Nd * S, 1);
            ggml_tensor* gmod[4];
            spatial_condition(gctx, ggeom, "mdec.global_condition",
                              step, gmod);
            ggml_tensor* gg = time_gates(gctx, "mdec.global_gates", step,
                                         m->meta.motion_steps, in_one4);
            xg = block4(gctx, xg, "mdec.global_block", C, nh, true, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        Nd * S, 1, gg, true, gmod);
            mf = ggml_cont(gctx, ggml_reshape_3d(gctx, xg, C, Nd, S));
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && step == 0)
                dump_node(mf, "p4_mdec_step0_global");
#endif
        }
        mf = block4(gctx, mf, "mdec.readout", C, nh, true, nullptr, nullptr,
                    in_cos_fy, in_sin_fy, in_cos_fx, in_sin_fx, Nd, S,
                    nullptr, true);
        // official downstream takes motion[:, 5:] (drop the 5 registers)
        ggml_tensor* mp = ggml_view_3d(gctx, mf, C, P, S, mf->nb[1],
                                       mf->nb[2],
                                       (size_t)kPrefixDec * C * sizeof(float));
        out_motion = ggml_cont(gctx, mp);                    // {C, P, S}
        ggml_set_output(out_motion);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(out_motion, "p4_motion_out");
#endif
    }
    ggml_tensor* geom = ggml_view_3d(gctx, features, C, P, S, features->nb[1],
                                     features->nb[2],
                                     (size_t)kPrefixDec * C * sizeof(float));
    out_geom = ggml_cont(gctx, geom);                          // {C, P, S}
    ggml_set_output(out_geom);

    // ---- camera head (B = S frame-decomposed) ----
    ggml_tensor* f = lin(gctx, features, w("mhead.projects.weight"),
                         w("mhead.projects.bias"));            // {768, Nd, S}
    for (int b = 0; b < m->meta.head_depth; b++) {
        f = block4(gctx, f, "mhead.blocks." + std::to_string(b), 768, 12,
                   false, nullptr, nullptr, in_cos_my, in_sin_my, in_cos_mx,
                   in_sin_mx, Nd, S, nullptr, false);
    }
    f = lin(gctx, f, w("mhead.linear_out.weight"),
            w("mhead.linear_out.bias"));                       // {512, Nd, S}
    f = ggml_cont(gctx, ggml_view_3d(gctx, f, 512, P, S, f->nb[1], f->nb[2],
                                     (size_t)kPrefixDec * 512 * sizeof(float)));
    for (int b = 0; b < 2; b++) {
        const std::string p = "mhead.res_conv." + std::to_string(b) + ".res_conv";
        ggml_tensor* r = ggml_relu(gctx, lin(gctx, f, w((p + "1.weight").c_str()),
                                             w((p + "1.bias").c_str())));
        r = ggml_relu(gctx, lin(gctx, r, w((p + "2.weight").c_str()),
                                w((p + "2.bias").c_str())));
        r = ggml_relu(gctx, lin(gctx, r, w((p + "3.weight").c_str()),
                                w((p + "3.bias").c_str())));
        f = ggml_add(gctx, f, r);
    }
    // token mean over the (Wp, Hp) grid
    f = ggml_reshape_4d(gctx, f, 512, Wp, Hp, S);
    f = ggml_cont(gctx, ggml_permute(gctx, f, 2, 0, 1, 3));    // {Wp, Hp, 512, S}
    f = ggml_pool_2d(gctx, f, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f, 0.0f);
    f = ggml_reshape_3d(gctx, f, 512, 1, S);
    f = ggml_relu(gctx, lin(gctx, f, w("mhead.more_mlps.0.weight"),
                            w("mhead.more_mlps.0.bias")));
    f = ggml_relu(gctx, lin(gctx, f, w("mhead.more_mlps.2.weight"),
                            w("mhead.more_mlps.2.bias")));
    out_pose_raw4 = lin(gctx, f, w("mhead.pose.weight"),
                        w("mhead.pose.bias"));                 // {12, 1, S}
    ggml_set_output(out_pose_raw4);

    // ---- metric head (scale token cross-attends ALL patch tokens) ----
    ggml_tensor* ctx_all = ggml_reshape_3d(gctx, out_geom, C, P * S, 1);
    ggml_tensor* context = lin(gctx, ctx_all, w("shead.projects_y.weight"),
                               w("shead.projects_y.bias"));    // {768, S*P, 1}
    ggml_tensor* tok = w("shead.token");                       // gguf ne {C, 1, 1}
    ggml_tensor* q = lin(gctx, tok, w("shead.projects_x.weight"),
                         w("shead.projects_x.bias"));          // {768, 1, 1}
    for (int b = 0; b < 2; b++) {
        const std::string p = "shead.blocks." + std::to_string(b);
        ggml_tensor* qn = ln(gctx, q, w((p + ".norm2.weight").c_str()),
                             w((p + ".norm2.bias").c_str()), 1e-6f);
        ggml_tensor* cn = ln(gctx, context, w((p + ".norm_y.weight").c_str()),
                             w((p + ".norm_y.bias").c_str()), 1e-6f);
        ggml_tensor* qq = lin(gctx, qn, w((p + ".cross_attn.q_proj.weight").c_str()),
                              w((p + ".cross_attn.q_proj.bias").c_str()));
        ggml_tensor* kk = lin(gctx, cn, w((p + ".cross_attn.k_proj.weight").c_str()),
                              w((p + ".cross_attn.k_proj.bias").c_str()));
        ggml_tensor* vv = lin(gctx, cn, w((p + ".cross_attn.v_proj.weight").c_str()),
                              w((p + ".cross_attn.v_proj.bias").c_str()));
        qq = ggml_reshape_4d(gctx, qq, 64, 12, 1, 1);
        kk = ggml_reshape_4d(gctx, kk, 64, 12, S * P, 1);
        vv = ggml_reshape_4d(gctx, vv, 64, 12, S * P, 1);
        qq = rope_grid(gctx, qq, in_cos_qy, in_sin_qy, in_cos_qx, in_sin_qx);
        kk = rope_grid(gctx, kk, in_cos_sy, in_sin_sy, in_cos_sx, in_sin_sx);
        qq = ggml_cont(gctx, ggml_permute(gctx, qq, 0, 2, 1, 3));
        kk = ggml_cont(gctx, ggml_permute(gctx, kk, 0, 2, 1, 3));
        vv = ggml_cont(gctx, ggml_permute(gctx, vv, 0, 2, 1, 3));
        ggml_tensor* att = attention_out(gctx, qq, kk, vv, 1.0f / 8.0f,
                                         f32_attn());
        att = ggml_reshape_3d(gctx, att, 768, 1, 1);
        att = lin(gctx, att, w((p + ".cross_attn.proj.weight").c_str()),
                  w((p + ".cross_attn.proj.bias").c_str()));
        q = ggml_add(gctx, q, att);
        ggml_tensor* m = ln(gctx, q, w((p + ".norm3.weight").c_str()),
                            w((p + ".norm3.bias").c_str()), 1e-6f);
        m = lin(gctx, m, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
        m = ggml_gelu_erf(gctx, m);
        m = lin(gctx, m, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        q = ggml_add(gctx, q, m);
    }
    ggml_tensor* sraw = lin(gctx, q, w("shead.output.weight"),
                            w("shead.output.bias"));           // {1, 1, 1}
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) dump_node(sraw, "p4_scale_logit");
#endif
    out_scale = ggml_exp(gctx, sraw);
    ggml_set_output(out_scale);

    graph = ggml_new_graph_custom(gctx, kNodes, false);
    ggml_build_forward_expand(graph, out_geom);
    ggml_build_forward_expand(graph, out_pose_raw4);
    ggml_build_forward_expand(graph, out_scale);
    if (out_motion) ggml_build_forward_expand(graph, out_motion);
#ifdef MAPGGML_ENABLE_DUMP
    for (size_t i = 0; i < dbg_nodes.size(); i++)
        ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
    galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
    if (!ibuf) return false;
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        log_error("pi4: main graph allocation failed");
        return false;
    }
    // same graph-shape debugging switch as the base Impl (pi4 owns its own
    // build_main, so the base-class dump never saw this graph)
    if (!opts.dot_path.empty())
        ggml_graph_dump_dot(graph, nullptr, opts.dot_path.c_str());
    ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
    ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
    float one = 1.0f;
    ggml_backend_tensor_set(in_one4, &one, 0, sizeof(float));
    ggml_backend_tensor_set(in_cos_enc, host_cos_enc.data(), 0,
                            host_cos_enc.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_enc, host_sin_enc.data(), 0,
                            host_sin_enc.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_fy, host_cos_fy.data(), 0,
                            host_cos_fy.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_fy, host_sin_fy.data(), 0,
                            host_sin_fy.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_fx, host_cos_fx.data(), 0,
                            host_cos_fx.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_fx, host_sin_fx.data(), 0,
                            host_sin_fx.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_my, host_cos_my.data(), 0,
                            host_cos_my.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_my, host_sin_my.data(), 0,
                            host_sin_my.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_mx, host_cos_mx.data(), 0,
                            host_cos_mx.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_mx, host_sin_mx.data(), 0,
                            host_sin_mx.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_sy, host_cos_sy.data(), 0,
                            host_cos_sy.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_sy, host_sin_sy.data(), 0,
                            host_sin_sy.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_sx, host_cos_sx.data(), 0,
                            host_cos_sx.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_sx, host_sin_sx.data(), 0,
                            host_sin_sx.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_qy, host_cos_qy.data(), 0,
                            host_cos_qy.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_qy, host_sin_qy.data(), 0,
                            host_sin_qy.size() * sizeof(float));
    ggml_backend_tensor_set(in_cos_qx, host_cos_qx.data(), 0,
                            host_cos_qx.size() * sizeof(float));
    ggml_backend_tensor_set(in_sin_qx, host_sin_qx.data(), 0,
                            host_sin_qx.size() * sizeof(float));
    log_info("pi4: main graph built (%d nodes)", ggml_graph_n_nodes(graph));
    return true;
}

// -----------------------------------------------------------------
// Graph A (per frame): point head conv pyramid + confidence head + refiner
// condition. Inputs: the frame's decoder patch tokens; static: the five
// coordinate-channel tables.
bool VGGTRuntime::Pi4Impl::build_graph_a() {
    actx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
    if (!actx) return false;
    in_eps4 = ggml_new_tensor_4d(actx, GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_set_input(in_eps4);
    dg_on = devglue();   // lev20: decided once, fixes the graph-A/B/D shapes
    if (dg_on) {
        // the live log-depth: written by graph A (C0) and graph B (C1) through
        // views, read by the refiner index kernels and graph D. A plain
        // tensor of actx/abuf, i.e. external to every gallocr (KV-cache style)
        g_ld = ggml_new_tensor_2d(actx, GGML_TYPE_F32, 1, N0);
    }
    if (zc()) {
        // lev18a: a_geom aliases the main graph's out_geom {C, P, S} on
        // device; the frame slice is a get_rows below.
        a_geom = ggml_new_tensor_2d(actx, GGML_TYPE_F32, C, P * S);
        ggml_set_input(a_geom);
        a_idx = ggml_new_tensor_1d(actx, GGML_TYPE_I32, P);
        ggml_set_input(a_idx);
    } else {
        a_tok = ggml_new_tensor_3d(actx, GGML_TYPE_F32, C, P, 1);
        ggml_set_input(a_tok);
    }
    for (int l = 0; l < 5; l++) {
        const int wl = Wp << l, hl = Hp << l;
        a_uv[l] = ggml_new_tensor_4d(actx, GGML_TYPE_F32, wl, hl, 2, 1);
        ggml_set_input(a_uv[l]);
    }

    const size_t kNodesA = 4096;
    ggml_init_params gp{ggml_tensor_overhead() * kNodesA +
                            ggml_graph_overhead_custom(kNodesA, false),
                        nullptr, true};
    ggml_context* gc = ggml_init(gp);
    if (!gc) return false;
    a_ph16 = true;   // ph16 island scope: graph A construction only

    // base token grid: {C, P, 1} -> {Wp, Hp, C, 1} (p = y*Wp + x fastest)
    // lev9 ph16: the whole graph A stream runs F16 — cast the tokens at
    // entry (before the permute+cont, halving that copy too) and the static
    // uv tables once (w16 cache); the three outputs cast back to F32 for
    // the host reads below.
    const bool p16 = ph16();
    // lev18a: get_rows(a_geom {C, P*S}, a_idx = s*P + [0..P)) is a pure row
    // copy, so tok_in carries the same {C, P, 1} bytes the host a_tok upload did
    ggml_tensor* tok_in = zc() ? ggml_get_rows(gc, a_geom, a_idx) : a_tok;
    if (p16) tok_in = ggml_cast(gc, tok_in, GGML_TYPE_F16);
    auto uv = [&](int l) {
        return p16 ? w16(gc, a_uv[l]) : a_uv[l];
    };
    ggml_tensor* base = ggml_cont(gc, ggml_permute(gc, tok_in, 1, 0, 2, 3));
    base = ggml_reshape_4d(gc, base, Wp, Hp, C, 1);
    ggml_tensor* l0 = ggml_concat(gc, base, uv(0), 2);   // {Wp, Hp, C+2, 1}

    // ConvPyramid(points). NOTE: res_blocks are ModuleList(Sequential(ConvResidual))
    // so the keys carry the extra ".0" (res_blocks.N.0.layers.X).
    ggml_tensor* x = conv1x1_p(gc, l0, "phead.points.input_blocks.0");
    x = conv_residual(gc, x, "phead.points.res_blocks.0.0");
    ggml_tensor* prefix512 = x;
    for (int l = 1; l < 5; l++) {
        x = resampler(gc, x, "phead.points.resamplers." + std::to_string(l - 1));
        x = ggml_add(gc, x, conv1x1_p(gc, uv(l),
                        "phead.points.input_blocks." + std::to_string(l)));
        x = conv_residual(gc, x,
                          "phead.points.res_blocks." + std::to_string(l) + ".0");
    }
    a_rays_ld = conv1x1_p(gc, x, "phead.points.output");   // {W, H, 3, 1}
    if (p16) a_rays_ld = ggml_cast(gc, a_rays_ld, GGML_TYPE_F32);
    ggml_set_output(a_rays_ld);

    // ConfidenceHead: prefix(512) + pyramid[1..4] skip connections. The
    // official loop runs index 0..3: resamplers[index] + input_blocks[index]
    // consuming pyramid[index + 1] (i.e. a_uv[l+1] here), then
    // res_blocks[index] — the ModuleList(Sequential(...)) wrapping adds the
    // extra ".0" to the residual keys.
    ggml_tensor* c = prefix512;
    for (int l = 0; l < 4; l++) {
        c = resampler(gc, c,
                      "phead.confidence.resamplers." + std::to_string(l));
        c = ggml_add(gc, c, conv1x1_p(gc, uv(l + 1),
                        "phead.confidence.input_blocks." + std::to_string(l)));
        c = conv_residual(gc, c,
                          "phead.confidence.res_blocks." + std::to_string(l) + ".0");
    }
    a_conf = conv1x1_p(gc, c, "phead.confidence.output");  // {W, H, 1, 1}
    if (p16) a_conf = ggml_cast(gc, a_conf, GGML_TYPE_F32);
    ggml_set_output(a_conf);

    // DepthRefiner feature_projector (conv1x1 1026->1024 GELU conv1x1 ->512)
    ggml_tensor* cd = conv1x1_p(gc, l0, "ref.feature_projector.0");
    cd = ggml_gelu_erf(gc, cd);
    a_cond = conv1x1_p(gc, cd, "ref.feature_projector.2"); // {Wp, Hp, 512, 1}
    if (p16) a_cond = ggml_cast(gc, a_cond, GGML_TYPE_F32);
    if (!zc()) ggml_set_output(a_cond);
    if (zc()) {
        // lev18a: also emit the SLOT-MAJOR layout graph B gathers by, so the
        // condition never round-trips through the host. LAYOUT (iron rule #4):
        //   a_cond   = {Wp, Hp, 512, 1} contiguous, flat x + Wp*y + Wp*Hp*ch
        //              ([ch][y][x], x fastest)
        //   a_cond_t = {512, Hp*Wp} row-major, flat ch + 512*t, t = y*Wp + x
        //              ([t][ch], ch fastest)
        // reshape {T,1,512} (strides 4, 4, Wp*Hp*4) -> permute(2,0,1,3) -> cont
        // reproduces upload_cond's c2[t*512+ch] = host_cond[ch*Hp*Wp + t]
        // value for value (a pure transpose of the same floats).
        a_cond_t = ggml_cont(
            gc, ggml_permute(
                   gc, ggml_reshape_3d(gc, a_cond, Wp * Hp, 1, 512),
                   2, 0, 1, 3));
        ggml_set_output(a_cond_t);
        // run() hands graph B this tensor; it is already the gather layout
        a_cond = a_cond_t;
    }
    ggml_tensor* a_coarse = nullptr;
    if (dg_on) {
        // lev20 C0: the official coarse depth exp().clamp_min(1e-6).log()
        // computed where the plane already is. LAYOUT: a_rays_ld
        // {W,H,3,1} = planes x | y | log_depth, each n = w + W*h fastest,
        // so plane 2 is the byte range [2*N0*4, 3*N0*4) as a {1, N0} row
        // (same flat layout as b_residual and g_ld). clamp(min, FLT_MAX) is
        // clamp_min here: exp() is never > FLT_MAX for finite inputs, so
        // in-range values pass through untouched.
        ggml_tensor* ldraw = ggml_view_2d(gc, a_rays_ld, 1, N0, sizeof(float),
                                          (size_t)2 * N0 * sizeof(float));
        ggml_tensor* e = ggml_exp(gc, ldraw);
        e = ggml_clamp(gc, e, 1e-6f, 3.402823466e38f);
        a_coarse = ggml_cpy(gc, ggml_log(gc, e),
                            ggml_view_2d(gc, g_ld, 1, N0, sizeof(float), 0));
    }

    graph_a = ggml_new_graph_custom(gc, kNodesA, false);
    ggml_build_forward_expand(graph_a, a_rays_ld);
    ggml_build_forward_expand(graph_a, a_conf);
    ggml_build_forward_expand(graph_a, a_cond);
    if (dg_on) ggml_build_forward_expand(graph_a, a_coarse);
    agalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    if (zc()) {
        // external (never gallocr-owned) leaf: its data lives in the MAIN
        // graph's buffer; pitfall #16 applies only to buffers gallocr reuses
        if (!out_geom || !out_geom->data) {
            log_error("pi4: lev18a needs an allocated out_geom");
            return false;
        }
        if (ggml_backend_tensor_alloc(out_geom->buffer, a_geom, out_geom->data) !=
            GGML_STATUS_SUCCESS) {
            log_error("pi4: a_geom alias allocation failed");
            return false;
        }
        a_idx_host.resize((size_t)P * S);
        for (int i = 0; i < P * S; i++) a_idx_host[(size_t)i] = i;
    }
    abuf = ggml_backend_alloc_ctx_tensors(actx, be.handle);
    a_ph16 = false;
    if (!abuf) return false;
    if (!ggml_gallocr_alloc_graph(agalloc, graph_a)) {
        log_error("pi4: graph A allocation failed");
        return false;
    }
    for (int l = 0; l < 5; l++)
        ggml_backend_tensor_set(a_uv[l], host_uv[l].data(), 0,
                                host_uv[l].size() * sizeof(float));
    float epsv = 1e-5f;
    ggml_backend_tensor_set(in_eps4, &epsv, 0, sizeof(float));
    log_info("pi4: graph A built (%d nodes)", ggml_graph_n_nodes(graph_a));
    return true;
}

// -----------------------------------------------------------------
// Graph B (per frame per iteration): SparseUNet over the 4D (row, col,
// zbin) grid. All connectivity is data-dependent and computed on the host
// (build_refiner_indices); the graph consumes fixed-capacity index inputs
// with a sentinel zero row appended to every gathered feature.
bool VGGTRuntime::Pi4Impl::build_graph_b() {
    static const int kCh[5] = {32, 64, 128, 256, 512};
    // active-set widths follow n_alive[] (computed by build_refiner_indices
    // right before this call); level 0 is always fully dense (H*W slots)
    auto al = [&](int l) { return l == 0 ? N0 : (int64_t)gb_caps[l]; };
    bctx = ggml_init({ggml_tensor_overhead() * 256, nullptr, true});
    if (!bctx) return false;
    b_feat = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 3, N0);
    ggml_set_input(b_feat);
    if (!zc()) {
        b_cond = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 512, Hp * Wp);
        ggml_set_input(b_cond);
    }
    for (int l = 0; l < 5; l++) {
        b_idx[l] = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(l) * 27);
        ggml_set_input(b_idx[l]);
    }
#ifdef MAP_USE_VULKAN
    // lev14 Gap1 S5: the bins / chain inputs (ld, bins, bminmax) live in the
    // dedicated vkpool buffer, not in bctx (they must survive graph-B
    // rebuilds and exist before the first build).
    if (vk_conv0()) {
        b_zbin0 = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, N0);
        ggml_set_input(b_zbin0);
    }
#endif
    for (int l = 0; l < 4; l++) {
        for (int k = 0; k < 8; k++) {
            b_pool_idx[l][k] = ggml_new_tensor_1d(bctx, GGML_TYPE_I32,
                                                  al(l + 1));
            ggml_set_input(b_pool_idx[l][k]);
        }
        b_pool_inv[l] = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 1, al(l + 1));
        ggml_set_input(b_pool_inv[l]);
        // up-path index i targets level lt = 3 - i (up_stages.i /
        // upsample_blocks.i live at level lt)
        b_up_idx[l] = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(3 - l));
        ggml_set_input(b_up_idx[l]);
    }
    b_cond_idx = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(4));
    ggml_set_input(b_cond_idx);
    // sentinel zero rows for every level's channel width. lev20: created in
    // bctx (the ctx buffer, external to bgalloc), NOT in the graph context.
    // A graph-context tensor is allocated by the gallocr and FREED after its
    // last in-graph consumer (pitfall #16: the INPUT flag only orders the
    // allocation, it does not pin the bytes) -- a later small tensor then
    // lands on the same block and the "zero" row is garbage from the next
    // compute on. EVIDENCE (teaser 512x512 S=2 f16, CUDA, dg A/B): the first
    // compute after the build was clean, every later one read stale rows,
    // so the output depended on the run index (run 2 vs 1 mean|d| 0.20) and
    // on the gallocr plan (dg's two extra graph-B nodes moved the block
    // reuse: depth mean -2.4%, local_points med_rel vs torch 0.017 vs 0.010,
    // gate max 8.2 > 6.8). Pinning the five h[] tensors with set_output
    // made every run and both modes agree (med 0.0071) -- that plan simply
    // never reused the zbuf blocks. With the rows in bctx the gallocr skips
    // them (data already set) on every backend.
    ggml_tensor* zbuf[5];
    for (int l = 0; l < 5; l++) {
        zbuf[l] = ggml_new_tensor_3d(bctx, GGML_TYPE_F32, kCh[l], 1, 1);
        ggml_set_input(zbuf[l]);   // uploaded as zeros once (with bbuf below)
        zero_row_b[l] = zbuf[l];
    }

    const size_t kNodesB = 8192;
    ggml_init_params gp{ggml_tensor_overhead() * kNodesB +
                            ggml_graph_overhead_custom(kNodesB, false),
                        nullptr, true};
    ggml_context* gc = ggml_init(gp);
    if (!gc) return false;

    // lev23 (CUDA): graph_b exists from here because aug_cpy appends its
    // cpy nodes to it directly -- the gather reads `full`, an input leaf, so
    // nothing on the b_residual chain would otherwise keep the cpy on the
    // main chain (pitfall #8). The final expand below adds the rest.
    augcpy = getenv("MAPGGML_NO_AUGCPY") == nullptr &&
             be.name.rfind("CUDA", 0) == 0;
    graph_b = ggml_new_graph_custom(gc, kNodesB, false);
    // pool/up gather source: x padded with the zero row, in x's own type.
    // `full` is the level's persistent buffer, created on first use.
    auto pad = [&](ggml_tensor* x, int l, ggml_tensor** full) -> ggml_tensor* {
        if (!augcpy) return ggml_concat(gc, x, zbuf[l], 1);   // {C, cap+1}
        if (!*full) {
            *full = ggml_new_tensor_2d(bctx, x->type, x->ne[0], x->ne[1] + 1);
            ggml_set_input(*full);
        }
        return aug_cpy(gc, x, *full);
    };

    // level 0 features: input_proj on ALL slots (every pixel is active)
    ggml_tensor* h[5];
    h[0] = lin(gc, b_feat, w("ref.network.input_proj.weight"),
               w("ref.network.input_proj.bias"));            // {32, N0}

    // down path: 4 stages of residual + pool + linear
    ggml_tensor* skip[4];
    for (int l = 0; l < 4; l++) {
        h[l] = residual_body(gc, h[l], l,
                             "ref.network.down_stages." + std::to_string(l) + ".0");
        skip[l] = h[l];
        // sparse pool (2,2,mean): sum of 8 gathered members x 1/count
        ggml_tensor* aug = pad(h[l], l, h[l]->type == GGML_TYPE_F16
                                            ? &aug16_b[l] : &aug32_b[l]);  // {C, cap+1}
        ggml_tensor* psum = nullptr;
#ifdef MAP_USE_CUDA
        // lev24 (patch 0003): on CUDA the 8 x get_rows + 7 x add chain is one
        // fused kernel over (aug, the 8 index inputs) -- the same strictly
        // left-to-right f32 sum, bit-identical, but it no longer materializes
        // 8 x {C, cap} F32 temporaries per pool. MAPGGML_NO_POOLFUSE=1 restores
        // the chain (same-binary control arm). Vulkan/CPU keep the chain.
        static const bool no_poolfuse = getenv("MAPGGML_NO_POOLFUSE") != nullptr;
        if (be.name.rfind("CUDA", 0) == 0 && !no_poolfuse) {
            ggml_tensor* args[9] = { aug,
                                     b_pool_idx[l][0], b_pool_idx[l][1],
                                     b_pool_idx[l][2], b_pool_idx[l][3],
                                     b_pool_idx[l][4], b_pool_idx[l][5],
                                     b_pool_idx[l][6], b_pool_idx[l][7] };
            psum = ggml_custom_4d(gc, GGML_TYPE_F32, aug->ne[0],
                                  b_pool_idx[l][0]->ne[0], 1, 1, args, 9,
                                  ggml_cuda_refiner_pool_fun, 1, nullptr);
        } else
#endif
        {
            for (int k = 0; k < 8; k++) {
                ggml_tensor* g = ggml_get_rows(gc, aug, b_pool_idx[l][k]);
                psum = (k == 0) ? g : ggml_add(gc, psum, g);
            }
        }
        ggml_tensor* pmean = ggml_mul(gc, psum, b_pool_inv[l]);
        h[l + 1] = lin(gc, pmean,
                       w(("ref.network.downsample_blocks." + std::to_string(l) +
                          ".linear.weight").c_str()),
                       w(("ref.network.downsample_blocks." + std::to_string(l) +
                          ".linear.bias").c_str()));
    }
    h[4] = residual_body(gc, h[4], 4, "ref.network.down_stages.4.0");

    // bottleneck: condition gather + fuse + residual
    ggml_tensor* b_cond_src = b_cond;
    if (zc()) {
        // lev18a: cross-graph read of graph A's a_cond_t output. Same layout
        // as the b_cond upload: {512, Hp*Wp} row-major, flat ch + 512*t.
        // lev20: an ALIAS LEAF, NOT ggml_view_2d (same reason as graph D). A
        // view's src[0] is a_cond_t and the graph visitor walks its history,
        // so graph B carried the whole DepthRefiner feature_projector chain
        // (GET_ROWS l0, concat uv, im2col, MUL_MAT, GELU, im2col, MUL_MAT,
        // permute/cont: 24 nodes f32 / 37 f16) and RE-RAN it on every one of
        // the 6 refiner iterations, writing through the stale graph-A data
        // pointers into graph A's buffer. EVIDENCE (teaser 512x512 S=2, CUDA,
        // f32 weights, dg): a_rays_ld / a_conf were valid right after graph A
        // and garbage after the first graph-B compute; 25 graph-B nodes held
        // a_conf's own buffer object, the 4 MB im2col CONT sat exactly over
        // a_rays_ld (the block was free after its last graph-A consumer and
        // reused by the output in graph A's plan; re-executing the early node
        // overwrote it). dg OFF never saw it because it reads the planes
        // BEFORE graph B; f16 only missed it by plan luck. dg requires graph
        // A to be allocated already (graph B is built lazily in run()), so
        // the address is final here; a plain leaf needs no gallocr block.
        if (a_cond_t->data) {
            b_cond_src = ggml_new_tensor_2d(gc, GGML_TYPE_F32, 512, Hp * Wp);
            b_cond_src->data = a_cond_t->data;
            b_cond_src->buffer = a_cond_t->buffer;
        } else {
            // unreachable in production; keeps an unallocated a_cond_t
            // working instead of binding a null pointer
            b_cond_src = ggml_view_2d(gc, a_cond_t, 512, Hp * Wp,
                                      (size_t)512 * sizeof(float), 0);
        }
    }
    ggml_tensor* cond_g = ggml_get_rows(gc, b_cond_src, b_cond_idx);  // {512, cap4}
    ggml_tensor* fused = ggml_concat(gc, h[4], cond_g, 0);        // {1024, cap4}
    fused = lin(gc, fused, w("ref.network.fuse_proj.0.weight"),
                w("ref.network.fuse_proj.0.bias"));
    fused = ggml_silu(gc, fused);
    fused = lin(gc, fused, w("ref.network.fuse_proj.2.weight"),
                w("ref.network.fuse_proj.2.bias"));               // {512, cap4}
    h[4] = residual_body(gc, fused, 4, "ref.network.bottleneck_stage.0");

    // up path: linear -> nearest upsample to skip coords -> + skip -> residual
    for (int i = 0; i < 4; i++) {
        const int lt = 3 - i, ls = lt + 1;
        ggml_tensor* hu = lin(gc, h[ls],
                              w(("ref.network.upsample_blocks." + std::to_string(i) +
                                 ".linear.weight").c_str()),
                              w(("ref.network.upsample_blocks." + std::to_string(i) +
                                 ".linear.bias").c_str()));     // {C_lt, cap_ls}
        ggml_tensor* aug = pad(hu, lt, hu->type == GGML_TYPE_F16
                                       ? &aug16u_b[lt] : &aug32u_b[lt]);
        ggml_tensor* hg = ggml_get_rows(gc, aug, b_up_idx[i]);  // {C_lt, cap_lt}
        ggml_tensor* hh = ggml_add(gc, skip[lt], hg);
        h[lt] = residual_body(gc, hh, lt,
                              "ref.network.up_stages." + std::to_string(i) + ".0");
    }
    b_residual = lin(gc, h[0], w("ref.network.out_proj.weight"),
                     w("ref.network.out_proj.bias"));           // {1, N0}
    ggml_set_output(b_residual);

    ggml_build_forward_expand(graph_b, b_residual);
    if (dg_on) {
        // lev20 C1: log_depth = log_depth + residual (official, same op
        // order), written straight into g_ld. The read view and the write
        // view are two tensors over the same {1, N0} bytes; graph B never
        // reads g_ld before this node (its ld input is b_feat, filled by the
        // index kernels ahead of the compute), so the add completes on the
        // stream before the copy overwrites it. Rebuilt with graph B since
        // it references b_residual.
        ggml_tensor* ld_in = ggml_view_2d(gc, g_ld, 1, N0, sizeof(float), 0);
        ggml_tensor* ld_out = ggml_view_2d(gc, g_ld, 1, N0, sizeof(float), 0);
        ggml_build_forward_expand(graph_b,
            ggml_cpy(gc, ggml_add(gc, ld_in, b_residual), ld_out));
        if (epi()) {   // lev21: final-layout epilogue on graph B's tail
            build_epilogue(gc);
            ggml_build_forward_expand(graph_b, d_lp);
            ggml_build_forward_expand(graph_b, d_cf);
        }
    }
    bctxg = gc;
    bgalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    bbuf = ggml_backend_alloc_ctx_tensors(bctx, be.handle);
    if (!bbuf) return false;
    if (!ggml_gallocr_alloc_graph(bgalloc, graph_b)) {
        log_error("pi4: graph B allocation failed");
        return false;
    }
    for (int l = 0; l < 5; l++) {
        std::vector<float> z(kCh[l], 0.0f);
        ggml_backend_tensor_set(zbuf[l], z.data(), 0, kCh[l] * sizeof(float));
    }
    // lev23: only the sentinel row (the last one) needs zeroing -- every
    // other row is overwritten by its cpy before the first gather reads it.
    if (augcpy) {
        auto zrow = [](ggml_tensor* t) {
            if (!t) return;
            const size_t es = ggml_element_size(t);
            ggml_backend_tensor_memset(t, 0, (size_t)(t->ne[1] - 1) * t->ne[0] * es,
                                       (size_t)t->ne[0] * es);
        };
        for (int l = 0; l < 5; l++) {
            zrow(aug16_b[l]);
            if (l < 4) {
                zrow(aug32_b[l]);
                zrow(aug16u_b[l]);
                zrow(aug32u_b[l]);
            }
        }
    }
    log_info("pi4: graph B built (%d nodes%s)", ggml_graph_n_nodes(graph_b),
             (dg_on && epi()) ? " + lev21 epilogue" : "");
    return true;
}

// lev20: is the device-side geometry glue available for this runtime?
// Requirements: zero-copy hand-offs (zc), a GPU index path (CUDA patch 0009 /
// Vulkan patches 0016-0019) and no dump (the dumps read the host copies).
// Decided once in build_graph_a, BEFORE any graph exists, so the graph
// shapes are fixed for the lifetime of the runtime.
bool VGGTRuntime::Pi4Impl::devglue() {
    // runtime (not compile-time) dump guard: the dump hooks read the host
    // copies; a dump build that is not dumping keeps the device glue
    // (build-cuda has always been configured with MAPGGML_ENABLE_DUMP=ON)
    if (MAP_DUMP_ACTIVE()) return false;
    static const bool off = getenv("MAPGGML_NO_DEVGLUE") != nullptr;
    if (off || !zc()) return false;
    if (be.name.rfind("CUDA", 0) == 0) {
#ifdef MAP_USE_CUDA
        return gpu_idx_enabled();
#else
        return false;
#endif
    }
    if (be.name.rfind("Vulkan", 0) == 0) {
#ifdef MAP_USE_VULKAN
        // vk_scratch() allocates the pool tables up front: with the glue there
        // is no later lazy allocation point before the first bins call
        return vk_idx_enabled() && vk_scratch();
#else
        return false;
#endif
    }
    return false;
}

// lev20 graph D: the per-view epilogue, once per view after the 3 refiner
// iterations. Official (host loop it replaces):
//     dpt = exp(log_depth);  points = [rays * dpt * scale | dpt * scale];
//     conf  = sigmoid(confidence logits)
// LAYOUT: inputs are {1, N0} alias leaves over the graph-A planes and g_ld
// (n = w + W*h fastest); d_out = concat(x, y, z, cf, dim 0) = {4, N0}, i.e.
// PIXEL-interleaved [x_n, y_n, z_n, c_n] at flat 4n + c (ne0 fastest; a
// concat along ne0 of four {1, N0} rows stacks them along ne0, NOT
// plane-major -- the first read used the plane-major guess and produced
// garbage conf values of ~21). Read back with ONE tensor_get. Mul order
// matches the host loop ((r*d)*s); only the exp/sigmoid implementations
// differ (GPU math libs vs libm).
bool VGGTRuntime::Pi4Impl::build_graph_d() {
    dctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    dctxg = ggml_init({ggml_tensor_overhead() * 32 +
                           ggml_graph_overhead_custom(32, false),
                       nullptr, true});
    if (!dctx || !dctxg) return false;
    // Alias leaves over graph-A/main-graph outputs. NOT ggml_view_*: a view's
    // src[0] is the base tensor, and the graph visitor follows src into the
    // base's history (the whole point head behind a_rays_ld -> the 32-slot
    // graph's hash set overflowed: ggml.c GGML_HASHSET_FULL assert). A plain
    // tensor with data/buffer pointing at the same storage is a leaf for the
    // visitor, and gallocr skips tensors that already have data.
    ggml_tensor* ld = dg_alias(dctxg, g_ld, 0);
    ggml_tensor* rx = dg_alias(dctxg, a_rays_ld, 0);              // x plane
    ggml_tensor* ry = dg_alias(dctxg, a_rays_ld, (int64_t)N0 * 4);  // y plane
    ggml_tensor* cl = dg_alias(dctxg, a_conf, 0);
    ggml_tensor* sc = dg_scale(dctxg);                          // {1} metric scale
    ggml_context* gc = dctxg;
    ggml_tensor* d = ggml_exp(gc, ld);
    ggml_tensor* x = ggml_mul(gc, ggml_mul(gc, rx, d), sc);
    ggml_tensor* y = ggml_mul(gc, ggml_mul(gc, ry, d), sc);
    ggml_tensor* z = ggml_mul(gc, d, sc);
    ggml_tensor* cf = ggml_sigmoid(gc, cl);
    d_out = ggml_concat(gc, ggml_concat(gc, ggml_concat(gc, x, y, 0), z, 0),
                        cf, 0);                                // {4, N0}
    ggml_set_output(d_out);
    graph_d = ggml_new_graph_custom(gc, 32, false);
    ggml_build_forward_expand(graph_d, d_out);
    dgalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    if (!ggml_gallocr_alloc_graph(dgalloc, graph_d)) {
        log_error("pi4: graph D allocation failed");
        return false;
    }
    log_info("pi4: graph D built (%d nodes)", ggml_graph_n_nodes(graph_d));
    return true;
}

// Alias leaf: a plain {1, N0} 2-D tensor whose data/buffer point at `base`'s
// storage (see build_graph_d for why a view is not usable here). It MUST
// stay 2-D with ne0 == 1: ggml_concat along dim 0 of two {1, N0} tensors is
// the pixel-interleaved {2, N0} packing (result[i, n] = src_i[0, n]); the
// same concat on 1-D {N0} tensors would give the plane-major {2N0}.
ggml_tensor* VGGTRuntime::Pi4Impl::dg_alias(ggml_context* ctx,
                                           const ggml_tensor* base,
                                           int64_t off_bytes) const {
    ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N0);
    t->data = (char*)base->data + off_bytes;
    t->buffer = base->buffer;
    return t;
}

// {1} alias leaf over the main graph's out_scale.
ggml_tensor* VGGTRuntime::Pi4Impl::dg_scale(ggml_context* ctx) const {
    ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    t->data = out_scale->data;
    t->buffer = out_scale->buffer;
    return t;
}

// lev21: the graph-D math in its final layouts. Same inputs (alias leaves
// over g_ld / a_rays_ld / a_conf / out_scale), same op order ((r*d)*s), so
// the values are bit-identical to graph D's d_out -- only the packaging
// differs: {3,N0} = [x,y,z] pixel-interleaved and {1,N0} = conf.
// LAYOUT (iron rule #4): both tensors are ne0-fastest with n = w + W*h, the
// exact bytes of out.local_points[s] (torch (H,W,3) C-order) and out.conf[s].
void VGGTRuntime::Pi4Impl::build_epilogue(ggml_context* gc) {
    ggml_tensor* ld = dg_alias(gc, g_ld, 0);
    ggml_tensor* rx = dg_alias(gc, a_rays_ld, 0);
    ggml_tensor* ry = dg_alias(gc, a_rays_ld, (int64_t)N0 * 4);
    ggml_tensor* cl = dg_alias(gc, a_conf, 0);
    ggml_tensor* sc = dg_scale(gc);
    ggml_tensor* d = ggml_exp(gc, ld);
    ggml_tensor* x = ggml_mul(gc, ggml_mul(gc, rx, d), sc);
    ggml_tensor* y = ggml_mul(gc, ggml_mul(gc, ry, d), sc);
    ggml_tensor* z = ggml_mul(gc, d, sc);
    d_lp = ggml_concat(gc, ggml_concat(gc, x, y, 0), z, 0);   // {3, N0}
    d_cf = ggml_sigmoid(gc, cl);                              // {1, N0}
    ggml_set_output(d_lp);
    ggml_set_output(d_cf);
}

// lev20 correctness-only path: the Vulkan device index path failed mid-frame
// (alloc failure / corrupt reduction) and run() is about to continue on the
// host loop, which needs host ld / rx / ry / conf. Materializes them from
// the device tensors (g_ld holds the CURRENT log-depth: coarse + the
// residuals of the iterations already done on device, so the host loop
// continues from the same state). Returns false on a readback failure.
bool VGGTRuntime::Pi4Impl::dg_host_fallback(
        std::vector<float>& ld, std::vector<float>& rx,
        std::vector<float>& ry, std::vector<float>& raysld,
        std::vector<float>& confp, int s, VGGTOutputs& out) {
    ld.resize((size_t)N0);
    rx.resize((size_t)N0);
    ry.resize((size_t)N0);
    raysld.resize((size_t)W * H * 3);
    confp.resize((size_t)W * H);
    ggml_backend_tensor_get(g_ld, ld.data(), 0, (size_t)N0 * sizeof(float));
    ggml_backend_tensor_get(a_rays_ld, raysld.data(), 0,
                            (size_t)W * H * 3 * sizeof(float));
    ggml_backend_tensor_get(a_conf, confp.data(), 0,
                            (size_t)W * H * sizeof(float));
    for (int n = 0; n < N0; n++) {
        const int h = n / W, w2 = n % W;
        rx[n] = raysld[(size_t)w2 + (size_t)W * h];
        ry[n] = raysld[(size_t)w2 + (size_t)W * h + (size_t)W * H];
        out.conf[(size_t)s * H * W + n] =
            1.0f / (1.0f + std::exp(-confp[(size_t)w2 + (size_t)W * h]));
    }
    return true;
}

// lev23: the sentinel-padded copy of x without ggml_concat. nsys (teaser
// 512x512 S=2, CUDA f16, graph B = 369 kernels / 11.3 ms per iteration):
// concat_cont x31 = 0.68 ms (6%) -- one block per row at ~180 GB/s, each one
// materializing a WHOLE activation a second time only to append the zero
// row that sentinel indices address. Instead the {C, cap+1} augmented
// tensor is a persistent bctx buffer whose last row is zero for the
// lifetime of graph B (nothing targets it: the cpy covers the first cap
// rows) and the conversion/copy goes straight into a view of it: ONE cpy
// kernel replaces cast + concat (f32 pool/up sources: a D2D memcpy).
// Bit-identical: CUDA ggml_cast f32->f16 IS ggml_cuda_cpy<float, half>
// (ggml.c builds CAST as a CPY), the kernel that used to feed concat, and
// the remaining bytes are copied verbatim. CUDA only -- the Vulkan and CPU
// graphs are untouched so their md5s cannot move. MAPGGML_NO_AUGCPY=1 is
// the same-binary control arm.
ggml_tensor* VGGTRuntime::Pi4Impl::aug16(int level) {
    if (!aug16_b[level]) {
        // {C_l, al(l)+1}: level 0 is always dense (N0 slots), the others
        // follow the graph-B capacity; never rebuilt smaller while alive.
        static const int kCh[5] = {32, 64, 128, 256, 512};
        const int64_t rows = (level == 0 ? (int64_t)N0 : (int64_t)gb_caps[level]) + 1;
        aug16_b[level] = ggml_new_tensor_2d(bctx, GGML_TYPE_F16, kCh[level], rows);
        ggml_set_input(aug16_b[level]);
    }
    return aug16_b[level];
}

ggml_tensor* VGGTRuntime::Pi4Impl::aug_cpy(ggml_context* ctx, ggml_tensor* x,
                                          ggml_tensor* full) {
    // x {C, cap} -> full {C, cap+1}, same C; the zero row is column cap
    if (full->ne[0] != x->ne[0] || full->ne[1] != x->ne[1] + 1) {
        log_error("pi4: lev23 aug buffer shape mismatch (level %s: %lldx%lld vs %lldx%lld)",
                  x->name, (long long)x->ne[0], (long long)x->ne[1],
                  (long long)full->ne[0], (long long)full->ne[1]);
        return nullptr;
    }
    ggml_tensor* dst = ggml_view_2d(ctx, full, x->ne[0], x->ne[1],
                                   x->ne[0] * (int64_t)ggml_element_size(full), 0);
    ggml_build_forward_expand(graph_b, ggml_cpy(ctx, x, dst));
    return full;
}

// SparseResidual body at `level`: silu(LN(x, 1e-6)) -> submconv -> silu ->
// submconv -> +x. LN affine params broadcast over the slot axis.
ggml_tensor* VGGTRuntime::Pi4Impl::residual_body(ggml_context* ctx,
                                                 ggml_tensor* x, int level,
                                                 const std::string& p) {
    ggml_tensor* r = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                        w((p + ".norm1.bias").c_str()), 1e-6f);
    r = ggml_silu(ctx, r);
    r = submconv(ctx, r, level, p + ".conv1");
    r = ggml_silu(ctx, r);
    r = submconv(ctx, r, level, p + ".conv2");
    return ggml_add(ctx, x, r);
}

// Submanifold conv3x3x3 as a single im2col GEMM. The 27 neighbor gathers
// merge into one get_rows over the slot-major index vector [t*27 + k];
// its {C, cap*27} output reshapes to the im2col matrix {27*C, cap} (each
// slot's 27 neighbors x C channels contiguous, ne0-fast). The converter
// stores the FlexGEMM weight (out,3,3,3,in) as {27*C, C} in the same
// k = k0*9 + k1*3 + k2 order, so one mul_mat replaces 27 strided-slice
// GEMMs + 26 adds (82 graph nodes -> 4). Missing/off-grid neighbors use
// the sentinel zero row in the augmented source. Numerically identical
// to the per-offset sum (block-matrix identity); only the fp accumulation
// order inside the GEMM changes.
ggml_tensor* VGGTRuntime::Pi4Impl::submconv(ggml_context* ctx,
                                            ggml_tensor* x, int level,
                                            const std::string& p) {
    const int64_t Cc = x->ne[0];
    const int64_t cap = x->ne[1];
    ggml_tensor* wgt = w((p + ".weight").c_str());              // {27*C, C}
    // CUDA bandwidth experiment: the level-0 im2col is 27*C*cap*4 B =
    // 7.2 GB at 512x512 S=2, written by get_rows and re-read by mul_mat
    // (~14.5 GB traffic per conv — the refiner's dominant cost). Gathering
    // in F16 halves that traffic and the f16xf16 mul_mat runs tensor cores
    // (f32 accumulation). Activations pick up ~5e-4 rel f16 rounding; the
    // gate floors decide whether it stays. CPU keeps f32 (the f16-weight
    // mul_mat shape family is broken there, see lin()). Vulkan runs the
    // same im2col-f16 branch at every level: a fused gather+GEMM compute
    // shader was prototyped (archived patch 0007, results/pi4/p0007_negative)
    // but its scalar FMA loop measured 5.7 ms/conv vs 1.8 ms for the
    // tensor-core im2col-f16 mul_mat — Vulkan's coopmat-less GEMM already
    // wins, so the fusion was reverted (2026-11-23).
    // lev15 (patch 0020) revisits it as a coopmat2 kernel whose B operand is
    // decoded by an inline row gather (no materialized im2col): microbench
    // tests/submconv_vk_probe.cpp, warm clocks, lvl0 1.200 -> 0.363 ms (3.3x),
    // lvl1 0.620 -> 0.230 ms (2.7x); Co >= 128 keeps im2col below.
    const bool f16path = be.name.rfind("CUDA", 0) == 0 ||
                         be.name.rfind("Vulkan", 0) == 0;
#ifdef MAP_USE_VULKAN
    static const bool no_vk_tc = getenv("MAPGGML_NO_VK_SUBM_TC") != nullptr;
    if (f16path && Cc <= 64 && !no_vk_tc && !f16a() &&
        be.name.rfind("Vulkan", 0) == 0) {
        ggml_tensor* x16 = ggml_cast(ctx, x, GGML_TYPE_F16);
        ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
        ggml_tensor* args[3] = { x16, b_idx[level], w16 };
        ggml_tensor* mk = ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1,
                                         args, 3, ggml_vk_submconv_tc_fun,
                                         /*n_tasks*/ 1, /*userdata*/ nullptr);
        // graph_compute errors on an unsupported node instead of falling back,
        // so a non-coopmat2 device must take the im2col path (mk stays orphaned)
        if (ggml_backend_supports_op(be.handle, mk)) {
            return ggml_add(ctx, mk,
                            ggml_reshape_3d(ctx, w((p + ".bias").c_str()), Cc, 1, 1));
        }
    }
#endif
#ifdef MAP_USE_CUDA
    // lev7 tensor-core fused gather+GEMM (mma.m16n8k16 f16, warp-autonomous
    // cp.async): Co<=32 -> tc_v11 (ntiles-outer), 32<Co<=128 -> tc_v13
    // (K-outer/co-inner + split-K atomicAdd). Microbench vs im2col-f16 on
    // RTX 4090 (tests/submconv_bench.cu): lvl0 12.9x, lvl1 4.0x, lvl2 1.68x;
    // Co>=256 measured NEGATIVE (0.87x/0.43x — acc register pressure +
    // shrinking row grid vs cuBLAS deep tiling) and keeps the cuBLAS path
    // below. The sentinel idx value cap reads the concatenated zero row
    // directly; weights are pre-halved by a cast node. MAPGGML_NO_SUBMCONV_TC
    // reverts to the scalar fused / im2col paths (same-binary A/B).
    // The --f16-act precision tier KEEPS the scalar path: its gate floor
    // was calibrated to the scalar summation order, and the tc order's
    // ~1e-2 depth perturbation flips 105/515k tracks at depth
    // discontinuities (tracks_3d max 1.77 -> 3.74 > 2.6 gate; the default
    // tier's floor absorbs it, max 1.76). Chaotic-track sensitivity, not
    // a kernel bug — outputs are run-to-run deterministic.
    static const bool no_tc = getenv("MAPGGML_NO_SUBMCONV_TC") != nullptr;
    if (f16path && Cc <= 128 && !no_tc && !f16a() &&
        be.name.rfind("CUDA", 0) == 0) {
        ggml_tensor* aug = augcpy
            ? aug_cpy(ctx, x, aug16(level))   // lev23: f32->f16 cpy, no concat
            : ggml_concat(ctx, ggml_cast(ctx, x, GGML_TYPE_F16),
                          ggml_cast(ctx, zero_row_b[level], GGML_TYPE_F16), 1);
        ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
        ggml_tensor* args[3] = { aug, b_idx[level], w16 };
        ggml_tensor* bias = w((p + ".bias").c_str());
        // lev24 (patch 0003): the bias add is folded into the kernel epilogue
        // where the launch is not split-K (v11, or v13 with ksplit == 1; the
        // atomicAdd order of a split launch is not reproducible, so those
        // levels keep the graph-level add). Same single f32 rounding.
        // MAPGGML_NO_TCBIAS=1 restores the add (same-binary control arm).
        static const bool no_tcbias = getenv("MAPGGML_NO_TCBIAS") != nullptr;
        if (!no_tcbias && ggml_cuda_submconv_tc_bias_foldable(cap, x->ne[0], Cc)) {
            ggml_tensor* args4[4] = { aug, b_idx[level], w16, bias };
            return ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1,
                                  args4, 4, ggml_cuda_submconv_tc_fun,
                                  /*n_tasks*/ 1, /*userdata*/ nullptr);
        }
        ggml_tensor* mk = ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1,
                                         args, 3, ggml_cuda_submconv_tc_fun,
                                         /*n_tasks*/ 1, /*userdata*/ nullptr);
        return ggml_add(ctx, mk, ggml_reshape_3d(ctx, bias, Cc, 1, 1));
    }
    // Fused gather+GEMM kernel for the gather-bound levels (Co<=64 =
    // levels 0/1, 12 of 22 convs per pass). The im2col path materializes
    // 27x the activation traffic (7.2 GB per level-0 conv); the fused
    // kernel gathers inside the K loop and stages the static weights in
    // smem/registers once per block. Measured 5.67x (lvl0) / 1.56x (lvl1)
    // vs im2col on RTX 4090 (tests/submconv_bench.cu). Deeper levels are
    // compute-bound (same FLOPs, shrinking im2col) and keep the cuBLAS
    // f16 path below. The sentinel idx value cap addresses a virtual zero
    // row inside the kernel — no concat/zero-row upload needed. Weights
    // stay F32 (converted during the one-time smem staging); activations
    // pick up the same ~5e-4 rel f16 rounding as the im2col f16path.
    if (f16path && Cc <= 64 && be.name.rfind("CUDA", 0) == 0) {
        ggml_tensor* x16 = ggml_cast(ctx, x, GGML_TYPE_F16);
        ggml_tensor* args[3] = { x16, b_idx[level], wgt };
        ggml_tensor* mk = ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1,
                                         args, 3, ggml_cuda_submconv_fun,
                                         /*n_tasks*/ 1, /*userdata*/ nullptr);
        return ggml_add(ctx, mk,
                        ggml_reshape_3d(ctx, w((p + ".bias").c_str()), Cc, 1, 1));
    }
#endif
    ggml_tensor* aug;
    if (!f16path) {
        aug = ggml_concat(ctx, x, zero_row_b[level], 1);  // {C, cap+1}
    } else if (augcpy) {
        // lev23: the f32->f16 conversion IS the copy into the padded buffer
        aug = aug_cpy(ctx, x, aug16(level));
        wgt = ggml_cast(ctx, wgt, GGML_TYPE_F16);
    } else {
        ggml_tensor* src = ggml_cast(ctx, x, GGML_TYPE_F16);
        wgt = ggml_cast(ctx, wgt, GGML_TYPE_F16);
        ggml_tensor* zr = ggml_cast(ctx, zero_row_b[level], GGML_TYPE_F16);
        aug = ggml_concat(ctx, src, zr, 1);  // concat needs same type
    }
    // CUDA: gather straight into F16 (ggml_get_rows_typed). The default F32
    // result forces a lossless f16->f32->f16 round trip (get_rows writes 4 B
    // per element, mul_mat then casts the whole im2col back to f16 for the
    // tensor-core GEMM): profiled 6.9 ms/pass of convert_unary + 2x gather
    // write traffic on the deep levels. The f16 result feeds mul_mat directly
    // with bit-identical values (the round trip was exact).
    ggml_tensor* g = f16path
        ? ggml_get_rows_typed(ctx, aug, b_idx[level], GGML_TYPE_F16)
        : ggml_get_rows(ctx, aug, b_idx[level]);            // {C, cap*27}
    ggml_tensor* im2col = ggml_reshape_2d(ctx, g, Cc * 27, cap); // {27*C, cap}
    ggml_tensor* mk = ggml_mul_mat(ctx, wgt, im2col);           // {C, cap} f32
    return ggml_add(ctx, mk,
                    ggml_reshape_3d(ctx, w((p + ".bias").c_str()), Cc, 1, 1));
}

// Host phase 1: active-set allocation from the current log-depth field.
// level-0 active set = one slot per pixel at z = round(log_depth*256)-amin;
// pooled levels allocate (r>>1, c>>1, z>>1) buckets in first-touch order
// (deterministic). Only n_alive[]/slot coords are produced here; the index
// fill (phase 2) happens after graph B's capacity decision, because its
// sentinels must address the FINAL capacity's zero row.
bool VGGTRuntime::Pi4Impl::build_refiner_slots(
    const std::vector<float>& log_depth) {
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto msb = [](std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tbin = now();
    // bins = torch.round(log_depth*256) - amin (half-to-even rounding)
    int bmin = INT_MAX, bmax = INT_MIN;
    for (int n = 0; n < N0; n++) {
        const int b = (int)std::nearbyintf(log_depth[n] * 256.0f);
        bins_scratch[n] = b;
        bmin = std::min(bmin, b);
        bmax = std::max(bmax, b);
    }
    for (int n = 0; n < N0; n++) bins_scratch[n] -= bmin;
    // probe reference (lev14 S1): the device twin must reproduce exactly
    // these raw-bin extremes and the shifted bins below
    host_bmin = bmin;
    host_bmax = bmax;
    ms_idx_bins += msb(tbin, now());
    const auto tl0 = now();

    // level 0: slot n = pixel n = (r = n/W, c = n%W, z = bins[n]); no
    // lookup table needed (find_slot(0, ...) is never called — the level-0
    // neighbor fill probes the dense bin grid directly).
    da_gen++;
    // shrink the z domain to the actual bin span (see da_table comment):
    // level-l z = level-0 bin >> l, so (span >> l) + 1 covers every cell.
    // zdom[0] keeps the OLD hard-cap semantics: find_slot(0, ...) is called
    // by the pool fill and must reject z >= 1024 exactly as before.
    // The table is allocated ONCE at the hard-cap size and only the
    // Hl*Wl*zdom[l] prefix is addressed: span varies per iteration, and
    // re-assigning on every size change would zero hundreds of MB per
    // build (measured 60 ms/iter) — the gen stamp must never be cleared.
    const int span = bmax - bmin;
    zdom[0] = std::min(kRefinerZDomain, span + 1);
    for (int l = 1; l < 5; l++) {
        zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
        // table rows/pitch = the REACHABLE dims (child coords of an odd
        // parent grid sit one past Hl; a Wl pitch would alias them into the
        // next row — lev14 S3, same formula as the device chain)
        const size_t cells = (size_t)Rh[l] * Rw[l] * kRefinerZDomain;
        if (da_table[l].size() != cells)
            da_table[l].assign(cells, DACell{0, -1});  // once; gen stamps
    }                                                  // replace clearing
    n_alive[0] = N0;
    for (int n = 0; n < N0; n++) {
        const int r = n / W, c = n % W;
        slot_r[0][n] = r;
        slot_c[0][n] = c;
        slot_z[0][n] = bins_scratch[n];
    }
    ms_idx_lvl0 += msb(tl0, now());
    const auto tpool = now();

    // pooled levels: allocate buckets in first-touch order, count members.
    // Every (row, col, zbin) triple gets its own slot — the official
    // FlexGEMM hashmap semantics (a depth edge can pool into arbitrarily
    // many z-bins per (row, col), so there is no per-cell z cap). The
    // direct-address table covers the full bounded z domain, so the
    // serial first-touch loop keeps the exact same slot ordering as the
    // hashmap version (bit-identical indices).
    // NOTE: a parallel first-touch (atomicMin earliest-parent + sort by
    // first-touch order, bit-identical numbering) was measured SLOWER:
    // 53 vs 20 ms/iter — the ft-prefix reset + CAS traffic + touched-sort
    // + second counting pass cost more than the serial loop saves. The
    // serial loop is a single dependent chain of L3-resident probes
    // (after the z-domain shrink); keep it serial.
    for (int l = 0; l < 4; l++) {
        n_alive[l + 1] = 0;
        slot_r[l + 1].clear();
        slot_c[l + 1].clear();
        slot_z[l + 1].clear();
        for (int t = 0; t < n_alive[l]; t++) {
            const int r2 = slot_r[l][t] >> 1, c2 = slot_c[l][t] >> 1,
                      z2 = slot_z[l][t] >> 1;
            // z2 >= zdom[l+1] needs a level-0 bin span wider than the
            // domain (e^4 ~ 55x at the hard cap). Such cells were never
            // addressable by find_slot (same bounds check), so dropping
            // them leaves every neighbor/pool/upsample lookup identical;
            // only the slot NUMBERING of later cells would shift, and no
            // gate frame set comes close to that depth span.
            if (z2 >= zdom[l + 1]) continue;
            DACell& cell =
                da_table[l + 1][((size_t)r2 * Rw[l + 1] + c2) *
                                 zdom[l + 1] + z2];
            if (cell.gen != da_gen) {
                const int slot = n_alive[l + 1]++;
                cell.gen = da_gen;
                cell.slot = slot;
                slot_r[l + 1].push_back(r2);
                slot_c[l + 1].push_back(c2);
                slot_z[l + 1].push_back(z2);
                pool_cnt[slot] = 1;
            } else {
                pool_cnt[cell.slot]++;
            }
        }
#ifdef MAP_USE_VULKAN
        // lev14 S2/S3 probe reference: pool_cnt is SHARED across levels (deeper
        // levels overwrite it), so every level's counts are snapshotted right
        // after its own pool iteration
        if (vk_pool_probe())
            host_pool_l[l].assign(pool_cnt.begin(), pool_cnt.begin() + n_alive[l + 1]);
#endif
    }
    ms_idx_pool += msb(tpool, now());
    if (getenv("MAPGGML_GPU_IDX_DEBUG"))
        fprintf(stderr, "[HOSTIDX] span=%d zdom=%d,%d,%d,%d,%d n_alive=%d,%d,%d,%d,%d\n",
                span, zdom[0], zdom[1], zdom[2], zdom[3], zdom[4],
                n_alive[0], n_alive[1], n_alive[2], n_alive[3], n_alive[4]);
    return true;
}

#ifdef MAP_USE_VULKAN
// lev14 Gap1 S1 (patch 0016): shadow verification of the device-side bins
// (ggml_vk_refiner_bins) against the host bins block of
// build_refiner_slots. Debug only (MAPGGML_VKBINS_DEBUG=1): upload the
// current log-depth, run the kernel, read the device bins + {bmin,bmax}
// back and compare element-by-element (layout: flat t, I32 — same on both
// sides, no reinterpretation). Prints one line per refiner iteration.
void VGGTRuntime::Pi4Impl::vk_bins_shadow(const std::vector<float>& ld) {
    if (!vk_scratch()) return;
    const auto t0 = std::chrono::steady_clock::now();
    int mm[2] = {INT_MAX, INT_MIN};
    ggml_backend_tensor_set(vkpool.ld, ld.data(), 0, (size_t)N0 * sizeof(float));
    ggml_backend_tensor_set(vkpool.bminmax, mm, 0, 2 * sizeof(int));
    ggml_vk_refiner_bins(be.handle, vkpool.ld, vkpool.bins, vkpool.bminmax);
    std::vector<int> dev((size_t)N0);
    ggml_backend_tensor_get(vkpool.bins, dev.data(), 0,
                            (size_t)N0 * sizeof(int));
    ggml_backend_tensor_get(vkpool.bminmax, mm, 0, 2 * sizeof(int));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    size_t bad = 0, first = (size_t)-1;
    uint64_t hd = 1469598103934665603ull, hh = hd;  // FNV-1a over the I32 LE bytes
    for (int n = 0; n < N0; n++) {
        const uint32_t d = (uint32_t)dev[n], h = (uint32_t)bins_scratch[n];
        for (int i = 0; i < 4; i++) {
            hd = (hd ^ ((d >> (8 * i)) & 0xff)) * 1099511628211ull;
            hh = (hh ^ ((h >> (8 * i)) & 0xff)) * 1099511628211ull;
        }
        if (d != h) {
            bad++;
            if (first == (size_t)-1) first = n;
        }
    }
    const bool mm_ok = mm[0] == host_bmin && mm[1] == host_bmax;
    fprintf(stderr, "[VKBINS] N0=%d %s: bins mismatch=%zu "
            "bminmax dev={%d,%d} host={%d,%d} %s fnv dev=%016llx host=%016llx "
            "%.3f ms (upload+kernel+readback)\n",
            N0, (bad == 0 && mm_ok) ? "IDENTICAL" : "MISMATCH",
            bad, mm[0], mm[1], host_bmin, host_bmax, mm_ok ? "ok" : "BAD",
            (unsigned long long)hd, (unsigned long long)hh, ms);
    if (bad)
        fprintf(stderr, "[VKBINS]   first mismatch at n=%zu: dev=%d host=%d\n",
                first, dev[first], bins_scratch[first]);
}

// lev14 Gap1 S2/S3 (patch 0017/0018): shadow verification of the device
// 4-level pool CHAIN (bins -> ggml_vk_refiner_pool_chain) against the host
// pool loop of build_refiner_slots + the pool member block of
// fill_refiner_indices. Debug only (MAPGGML_VKPOOL_DEBUG=1). Prints one line
// per refiner iteration.
//
// LAYOUT (iron rule #4, both sides verbatim; flat I32, no reinterpretation):
//   device xyz[l][3*s + {0,1,2}] = {r, c, z}  <-> host slot_r/c/z[l+1][s]
//   device cnt[l][s]                          <-> host_pool_l[l][s]
//   device pidx[l][s*8 + k]                   <-> host ref_pidx[l][k][s]
//   device n[l][0]                            <-> host n_alive[l + 1]
bool VGGTRuntime::Pi4Impl::VkPoolProbe::ensure(ggml_backend_t backend, int N0, const int64_t cells[4]) {
    if (buf) return true;
    const int nb = (N0 + 255) / 256;
    ctx = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
    if (!ctx) return false;
    auto mk = [&](int64_t ne) {
        return ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne);
    };
    ld = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N0);
    bins = mk(N0);
    bminmax = mk(2);
    for (int l = 0; l < 4; l++) {
        da[l] = mk(cells[l]);
        xyz[l] = mk((int64_t)3 * N0);
        cnt[l] = mk(N0);
        pidx[l] = mk((int64_t)8 * N0);
    }
    n_all = mk(16);  // lev18b: n[l] below are 4-byte windows into this one
    for (int l = 0; l < 4; l++) n[l] = mk(1);
    bsum = mk(nb);
    boff = mk(nb + 1);
    flags = mk(N0);
    pcnt = mk(N0);
    size_t need = 0;
    const auto add = [&](ggml_tensor* t) { need += (ggml_nbytes(t) + 255) & ~(size_t)255; };
    for (int l = 0; l < 4; l++) { add(da[l]); add(xyz[l]); add(cnt[l]); add(pidx[l]); }
    add(n_all);
    add(bsum); add(boff); add(flags); add(pcnt);
    add(ld); add(bins); add(bminmax);
    // dedicated device buffer (no graph -> no gallocr; pitfall #16)
    buf = ggml_backend_alloc_buffer(backend, need);
    if (!buf) { free(); return false; }
    char* base = (char*)ggml_backend_buffer_get_base(buf);
    size_t off = 0;
    const auto place = [&](ggml_tensor* t) {
        ggml_backend_tensor_alloc(buf, t, base + off);
        off += (ggml_nbytes(t) + 255) & ~(size_t)255;
    };
    for (int l = 0; l < 4; l++) { place(da[l]); place(xyz[l]); place(cnt[l]); place(pidx[l]); }
    place(n_all);
    // LAYOUT (iron rule #4): n_all {16} I32, flat int index i; n[l]->data ==
    // n_all->data + 16*l bytes == int index 4*l (gapped by 3 padding ints so
    // every n[l] is 16-byte aligned for ggml_vk_tensor_subbuffer). Same bytes
    // the chain kernel always wrote through n[l].
    for (int l = 0; l < 4; l++)
        ggml_backend_tensor_alloc(buf, n[l],
                                  (char*)n_all->data + (size_t)l * 16);
    place(bsum); place(boff); place(flags); place(pcnt);
    place(ld); place(bins); place(bminmax);
    return true;
}

void VGGTRuntime::Pi4Impl::vk_pool_shadow(const std::vector<float>& ld) {
    if (!vk_scratch()) return;
    const auto t0 = std::chrono::steady_clock::now();
    // fence 1: bins + {bmin, bmax} (zdom follows from the raw-bin span)
    int mm[2] = {INT_MAX, INT_MIN};
    ggml_backend_tensor_set(vkpool.ld, ld.data(), 0, (size_t)N0 * sizeof(float));
    ggml_backend_tensor_set(vkpool.bminmax, mm, 0, 2 * sizeof(int));
    ggml_vk_refiner_bins(be.handle, vkpool.ld, vkpool.bins, vkpool.bminmax);
    ggml_backend_tensor_get(vkpool.bminmax, mm, 0, 2 * sizeof(int));
    int zd[5];
    {
        const int span = mm[1] - mm[0];  // == host bmax - bmin
        zd[0] = std::min(kRefinerZDomain, span + 1);
        for (int l = 1; l < 5; l++) zd[l] = std::min(kRefinerZDomain, (span >> l) + 1);
    }
    const bool mm_ok = mm[0] == host_bmin && mm[1] == host_bmax;
    bool zd_ok = mm_ok;
    for (int l = 0; l < 5; l++) zd_ok = zd_ok && zd[l] == zdom[l];
    // fence 2: the whole 4-level chain
    ggml_vk_refiner_chain_level lv[4];
    ggml_vk_refiner_chain_params cp;
    vk_chain_params(cp, lv, zd);
    if (zd_ok) ggml_vk_refiner_pool_chain(be.handle, vkpool.bins, lv, &cp);
    int dn[4] = {-1, -1, -1, -1};
    if (zd_ok)
        for (int l = 0; l < 4; l++)
            ggml_backend_tensor_get(vkpool.n[l], &dn[l], 0, sizeof(int));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    vkpool.ms += ms;

    const auto fnv = [](const std::vector<int>& v) {
        uint64_t h = 1469598103934665603ull;
        for (int x : v)
            for (int i = 0; i < 4; i++) h = (h ^ (((uint32_t)x >> (8 * i)) & 0xff)) * 1099511628211ull;
        return h;
    };
    bool all_ok = zd_ok;
    for (int l = 0; l < 4; l++) {
        const int hn = n_alive[l + 1];
        const int d = dn[l];
        if (d < 0 || d > N0) {  // defensive: a corrupt total must not over-read
            fprintf(stderr, "[VKPOOL]   L%d->%d device n=%d OUT OF RANGE\n", l, l + 1, d);
            all_ok = false;
            continue;
        }
        const int cn = std::min(d, hn);
        std::vector<int> dxyz((size_t)3 * cn), dcnt(cn), dpidx((size_t)8 * cn);
        if (cn > 0) {
            ggml_backend_tensor_get(vkpool.xyz[l], dxyz.data(), 0, dxyz.size() * sizeof(int));
            ggml_backend_tensor_get(vkpool.cnt[l], dcnt.data(), 0, dcnt.size() * sizeof(int));
            ggml_backend_tensor_get(vkpool.pidx[l], dpidx.data(), 0, dpidx.size() * sizeof(int));
        }
        // host twin, interleaved exactly like the device arrays
        std::vector<int> hxyz((size_t)3 * hn), hpidx((size_t)8 * hn);
        for (int s = 0; s < hn; s++) {
            hxyz[(size_t)3 * s] = slot_r[l + 1][s];
            hxyz[(size_t)3 * s + 1] = slot_c[l + 1][s];
            hxyz[(size_t)3 * s + 2] = slot_z[l + 1][s];
            for (int k = 0; k < 8; k++) hpidx[(size_t)8 * s + k] = ref_pidx[l][k][s];
        }
        const bool cnt_ok = (int)host_pool_l[l].size() >= hn;
        size_t bad_xyz = 0, bad_cnt = 0, bad_pidx = 0;
        int first = -1;
        for (int s = 0; s < cn; s++) {
            size_t bx = 0, bc = 0, bp = 0;
            for (int i = 0; i < 3; i++) bx += dxyz[(size_t)3 * s + i] != hxyz[(size_t)3 * s + i];
            for (int k = 0; k < 8; k++) bp += dpidx[(size_t)8 * s + k] != hpidx[(size_t)8 * s + k];
            bc = (cnt_ok && dcnt[s] != host_pool_l[l][s]) ? 1 : 0;
            bad_xyz += bx; bad_cnt += bc; bad_pidx += bp;
            if (first < 0 && (bx + bc + bp > 0)) first = s;
        }
        const bool ok = d == hn && bad_xyz == 0 && bad_cnt == 0 && bad_pidx == 0 && cnt_ok;
        all_ok = all_ok && ok;
        fprintf(stderr, "[VKPOOL]   L%d->%d n dev=%d host=%d %s: xyz_bad=%zu cnt_bad=%zu pidx_bad=%zu%s "
                "fnv xyz dev=%016llx host=%016llx pidx dev=%016llx host=%016llx\n",
                l, l + 1, d, hn, ok ? "IDENTICAL" : "MISMATCH", bad_xyz, bad_cnt, bad_pidx,
                cnt_ok ? "" : " [no pool_cnt snapshot]",
                (unsigned long long)fnv(dxyz), (unsigned long long)fnv(hxyz),
                (unsigned long long)fnv(dpidx), (unsigned long long)fnv(hpidx));
        if (first >= 0) {
            const int s = first;
            fprintf(stderr, "[VKPOOL]     first mismatch at slot=%d: xyz dev={%d,%d,%d} host={%d,%d,%d} "
                    "cnt dev=%d host=%d pidx dev[0..2]=%d,%d,%d host=%d,%d,%d\n",
                    s, dxyz[(size_t)3 * s], dxyz[(size_t)3 * s + 1], dxyz[(size_t)3 * s + 2],
                    hxyz[(size_t)3 * s], hxyz[(size_t)3 * s + 1], hxyz[(size_t)3 * s + 2],
                    dcnt[s], cnt_ok ? host_pool_l[l][s] : -1,
                    dpidx[(size_t)8 * s], dpidx[(size_t)8 * s + 1], dpidx[(size_t)8 * s + 2],
                    hpidx[(size_t)8 * s], hpidx[(size_t)8 * s + 1], hpidx[(size_t)8 * s + 2]);
        }
    }
    fprintf(stderr, "[VKPOOL] N0=%d %s: bminmax dev={%d,%d} host={%d,%d} zdom dev=%d,%d,%d,%d,%d "
            "host=%d,%d,%d,%d,%d chain %.3f ms (upload+bins+fence+chain+readback)\n",
            N0, all_ok ? "IDENTICAL" : "MISMATCH", mm[0], mm[1], host_bmin, host_bmax,
            zd[0], zd[1], zd[2], zd[3], zd[4], zdom[0], zdom[1], zdom[2], zdom[3], zdom[4], ms);
}

// lev14 Gap1 S4 (patch 0019): shadow verification of the device index FILL
// (ggml_vk_refiner_fill) against fill_refiner_indices. Runs right after
// vk_pool_shadow of the same iteration (it consumes that chain's tables /
// slot coords / pcnt). Writes the production graph-B inputs, reads them back
// and compares BYTE-for-byte with the host arrays; upload_refiner_indices
// then rewrites the same bytes. Debug only (MAPGGML_VKFILL_DEBUG=1).
//
// LAYOUT (iron rule #4, both sides verbatim; flat, no reinterpretation):
//   device b_idx[l]          <-> host ref_conv[l]    ({cap*27} I32; [0] N0*27)
//   device b_pool_idx[l][k]  <-> host ref_pidx[l][k] ({cap} I32)
//   device b_pool_inv[l]     <-> host ref_pinv[l]    ({cap} F32)
//   device b_up_idx[i]       <-> host ref_up[i]      ({cap_lt} I32)
//   device b_cond_idx        <-> host ref_cond       ({cap4} I32)
//   device b_feat            <-> host ref_feat       ({3*N0} F32, 3*n+{0,1,2})
void VGGTRuntime::Pi4Impl::vk_fill_shadow(const std::vector<float>& ld) {
    if (!vkpool.pcnt || !vkpool.bins) return;
    ggml_vk_refiner_fill_io f;
    vk_fill_setup(f);
    const auto t0 = std::chrono::steady_clock::now();
    ggml_vk_refiner_fill(be.handle, &f);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    vkpool.ms_fill += ms;

    // byte compare: read `bytes` back and memcmp against the host array
    int n_arr = 0;
    size_t bad = 0;
    const auto cmp = [&](const char* what, const ggml_tensor* t, const void* host,
                         size_t bytes, size_t host_elems, size_t need_elems) {
        if (host_elems != need_elems) {  // defensive: never read past a host array
            fprintf(stderr, "[VKFILL]   %s: host size %zu != %zu SKIPPED\n", what, host_elems, need_elems);
            bad++;
            return;
        }
        std::vector<unsigned char> got(bytes);
        ggml_backend_tensor_get(t, got.data(), 0, bytes);
        n_arr++;
        const auto* h = (const unsigned char*)host;
        if (memcmp(got.data(), h, bytes) != 0) {
            size_t fi = 0;
            while (fi < bytes && got[fi] == h[fi]) fi++;
            fprintf(stderr, "[VKFILL]   %s MISMATCH at byte %zu (dev %02x host %02x)\n",
                    what, fi, got[fi], h[fi]);
            bad++;
        }
    };
    // vk_conv0(): the host skips its level-0 fill, so twin it here from the
    // same bins (identical loop to fill_refiner_indices' dense probe)
    std::vector<int> hconv0;
    const std::vector<int>* conv0 = &ref_conv[0];
    if (ref_conv[0].size() != (size_t)N0 * 27) {
        hconv0.resize((size_t)N0 * 27);
        for (int t = 0; t < N0; t++) {
            const int r = t / W, c = t % W, z = bins_scratch[t];
            for (int k = 0; k < 27; k++) {
                const int r2 = r + k / 9 - 1, c2 = c + (k / 3) % 3 - 1, z2 = z + k % 3 - 1;
                int hit = -1;
                if (r2 >= 0 && r2 < H && c2 >= 0 && c2 < W && z2 >= 0) {
                    const int p2 = r2 * W + c2;
                    if (bins_scratch[p2] == z2) hit = p2;
                }
                hconv0[(size_t)t * 27 + k] = hit >= 0 ? hit : N0;
            }
        }
        conv0 = &hconv0;
    }
    cmp("conv0", b_idx[0], conv0->data(), (size_t)N0 * 27 * sizeof(int),
        conv0->size(), (size_t)N0 * 27);
    for (int l = 1; l < 5; l++) {
        char nm[32];
        snprintf(nm, sizeof nm, "conv%d", l);
        cmp(nm, b_idx[l], ref_conv[l].data(), (size_t)gb_caps[l] * 27 * sizeof(int),
            ref_conv[l].size(), (size_t)gb_caps[l] * 27);
        for (int k = 0; k < 8; k++) {
            snprintf(nm, sizeof nm, "pool%d k=%d", l, k);
            cmp(nm, b_pool_idx[l - 1][k], ref_pidx[l - 1][k].data(),
                (size_t)gb_caps[l] * sizeof(int), ref_pidx[l - 1][k].size(), (size_t)gb_caps[l]);
        }
        snprintf(nm, sizeof nm, "pinv%d", l);
        cmp(nm, b_pool_inv[l - 1], ref_pinv[l - 1].data(), (size_t)gb_caps[l] * sizeof(float),
            ref_pinv[l - 1].size(), (size_t)gb_caps[l]);
    }
    for (int i = 0; i < 4; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "up%d", i);
        cmp(nm, b_up_idx[i], ref_up[i].data(), (size_t)gb_caps[3 - i] * sizeof(int),
            ref_up[i].size(), (size_t)gb_caps[3 - i]);
    }
    cmp("cond", b_cond_idx, ref_cond.data(), (size_t)gb_caps[4] * sizeof(int),
        ref_cond.size(), (size_t)gb_caps[4]);
    cmp("feat", b_feat, ref_feat.data(), (size_t)3 * N0 * sizeof(float),
        ref_feat.size(), (size_t)3 * N0);
    fprintf(stderr, "[VKFILL] %s: %d arrays (%d mismatched) fill %.3f ms\n",
            bad == 0 ? "IDENTICAL" : "MISMATCH", n_arr, (int)bad, ms);
}

// lev14 Gap1 S5: shared helpers of the shadow probes and the production
// device index path.
//
// vk_scratch: tables at the hard cap Rh[l]*Rw[l]*1024 (addressed prefix =
// zdom[l]) plus the bins inputs, allocated ONCE. False on allocation
// failure (latched: vk_idx_enabled() then stays on the host path).
bool VGGTRuntime::Pi4Impl::vk_scratch() {
    int64_t cells[4];
    for (int l = 1; l < 5; l++)
        cells[l - 1] = (int64_t)Rh[l] * Rw[l] * kRefinerZDomain;
    if (vkpool.ensure(be.handle, N0, cells)) return true;
    vkpool.failed = true;
    static bool warned = false;
    if (!warned)
        fprintf(stderr, "[VKIDX] device buffer alloc failed (%lld cells L1) - device index path off\n",
                (long long)cells[0]);
    warned = true;
    return false;
}

// Chain parameters of the current state. sentinel[l] must be the PARENT
// level's "no member" index == gb_caps[l] at FILL time (the gathered
// activation's zero row); the caller restamps the chain after a capacity
// change (see run).
void VGGTRuntime::Pi4Impl::vk_chain_params(
        ggml_vk_refiner_chain_params& cp, ggml_vk_refiner_chain_level (&lv)[4],
        const int zd[5]) {
    cp = ggml_vk_refiner_chain_params{};
    cp.N0 = N0;
    cp.H = Hl[0];
    cp.W = Wl[0];
    for (int l = 0; l < 5; l++) {
        cp.Hl[l] = Hl[l];
        cp.Wl[l] = Wl[l];
        cp.Rh[l] = Rh[l];
        cp.Rw[l] = Rw[l];
        cp.zdom[l] = zd[l];
    }
    for (int l = 0; l < 4; l++) {
        // before the very first graph-B build gb_caps is still the -1 init:
        // the pre-rebuild chain stamps a positive placeholder, which the
        // post-rebuild restamp rewrites (the chain asserts sentinel > 0)
        cp.sentinel[l] = std::max(gb_caps[l], 1);
        lv[l] = {vkpool.da[l], vkpool.xyz[l], vkpool.cnt[l], vkpool.pidx[l], vkpool.n[l]};
    }
    cp.bsum = vkpool.bsum;
    cp.boff = vkpool.boff;
    cp.flags = vkpool.flags;
    cp.pcnt = vkpool.pcnt;
}

// ggml_vk_refiner_fill arguments of the current state (graph-B index inputs
// sized to the finalized gb_caps; the chain tables of this iteration).
void VGGTRuntime::Pi4Impl::vk_fill_setup(ggml_vk_refiner_fill_io& f) {
    f = ggml_vk_refiner_fill_io{};
    f.bins = vkpool.bins;
    f.pcnt = vkpool.pcnt;
    f.rays = a_rays_ld;  // {W, H, 3} planes x | y | log-depth (plane 2 unused)
    f.ld = dg_on ? g_ld : vkpool.ld;   // this iteration's log-depth (lev20: g_ld on device)
    f.out_cond = b_cond_idx;
    f.out_feat = b_feat;
    f.N0 = N0;
    f.H = Hl[0];
    f.W = Wl[0];
    f.Wp = Wp;
    f.n_alive[0] = N0;
    for (int l = 0; l < 5; l++) {
        f.Hl[l] = Hl[l];
        f.Wl[l] = Wl[l];
        f.Rw[l] = Rw[l];
        f.zdom[l] = zdom[l];
        f.cap[l] = gb_caps[l];
        f.out_conv[l] = b_idx[l];
        if (l > 0) {
            f.n_alive[l] = n_alive[l];
            f.out_pinv[l - 1] = b_pool_inv[l - 1];
            for (int k = 0; k < 8; k++) f.out_pool[l - 1][k] = b_pool_idx[l - 1][k];
        }
    }
    for (int l = 0; l < 4; l++) {
        f.lv[l] = {vkpool.da[l], vkpool.xyz[l], vkpool.cnt[l], vkpool.pidx[l], vkpool.n[l]};
        f.out_up[l] = b_up_idx[l];
    }
}

// lev14 Gap1 S5 PRODUCTION slots phase (mirrors gpu_refiner_slots' control
// flow on CUDA): the host builds no index at all; it receives two small
// readbacks per iteration — {bmin, bmax} (zdom follows from the raw-bin
// span, the host formula verbatim) and 4 x n_alive (capacity decision).
// Indices are bit-identical to the host path (S1-S4 shadow evidence), so
// the model output is unchanged. False = device path unusable (alloc
// failure or a corrupt reduction); the caller falls back to the host path.
bool VGGTRuntime::Pi4Impl::vk_refiner_bins(const std::vector<float>& ld) {
    const auto t0 = std::chrono::steady_clock::now();
    int mm[2] = {INT_MAX, INT_MIN};
    // lev20: with the device glue the live log-depth IS g_ld (graph A/B
    // write it); the upload below is the host-loop path only
    ggml_tensor* ldt = dg_on ? g_ld : vkpool.ld;
    if (!dg_on)
        ggml_backend_tensor_set(vkpool.ld, ld.data(), 0, (size_t)N0 * sizeof(float));
    if (vk_fuse()) {
        // lev21: reducer init + bins + {bmin, bmax} readback, ONE submit
        ggml_vk_refiner_bins_fused(be.handle, ldt, vkpool.bins, vkpool.bminmax, mm);
    } else {
        ggml_backend_tensor_set(vkpool.bminmax, mm, 0, 2 * sizeof(int));
        ggml_vk_refiner_bins(be.handle, ldt, vkpool.bins, vkpool.bminmax);
        ggml_backend_tensor_get(vkpool.bminmax, mm, 0, 2 * sizeof(int));
    }
    ms_idx_bins += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
    // every pixel yields a bin, so an untouched reducer means a broken
    // submit; refuse rather than size the z domain from garbage
    if (mm[0] == INT_MAX || mm[1] == INT_MIN) return false;
    const int span = mm[1] - mm[0];
    host_bmin = mm[0];
    host_bmax = mm[1];
    zdom[0] = std::min(kRefinerZDomain, span + 1);
    for (int l = 1; l < 5; l++) zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
    return true;
}

bool VGGTRuntime::Pi4Impl::vk_refiner_chain() {
    const auto t0 = std::chrono::steady_clock::now();
    ggml_vk_refiner_chain_level lv[4];
    ggml_vk_refiner_chain_params cp;
    vk_chain_params(cp, lv, zdom);
    // lev18b: one readback of n_all {16} (n[l] at int index 4*l) instead of
    // four; identical bytes to the previous per-level gets
    int nbuf[16];
    if (vk_fuse()) {
        // lev21: the chain's fence doubles as the readback's
        ggml_vk_refiner_pool_chain_fused(be.handle, vkpool.bins, lv, &cp,
                                        vkpool.n_all, nbuf, sizeof(nbuf));
    } else {
        ggml_vk_refiner_pool_chain(be.handle, vkpool.bins, lv, &cp);
        ggml_backend_tensor_get(vkpool.n_all, nbuf, 0, sizeof(nbuf));
    }
    int dn[4];
    for (int l = 0; l < 4; l++) dn[l] = nbuf[4 * l];
    ms_idx_pool += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
    // level l+1 has at most ceil(Hl/2)*ceil(Wl/2) <= N0 slots
    for (int l = 0; l < 4; l++) {
        if (dn[l] < 0 || dn[l] > N0) {
            fprintf(stderr, "[VKIDX] L%d->%d device n=%d OUT OF RANGE\n", l, l + 1, dn[l]);
            return false;
        }
    }
    n_alive[0] = N0;
    for (int l = 0; l < 4; l++) n_alive[l + 1] = dn[l];
    return true;
}

bool VGGTRuntime::Pi4Impl::vk_refiner_slots(const std::vector<float>& ld) {
    if (!vk_scratch()) return false;
    if (!vk_refiner_bins(ld)) return false;
    return vk_refiner_chain();
}

// S5 PRODUCTION fill phase: one submit writes every graph-B index input on
// device (conv x5 / pool x8 / pinv / up / cond / feat); no upload follows.
// ggml_vk_refiner_fill fences before returning, so the writes are visible
// to the graph compute that follows.
void VGGTRuntime::Pi4Impl::vk_refiner_fill() {
    const auto t0 = std::chrono::steady_clock::now();
    ggml_vk_refiner_fill_io f;
    vk_fill_setup(f);
    ggml_vk_refiner_fill(be.handle, &f);
    ms_vk_fill += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();
}
#endif  // MAP_USE_VULKAN

#ifdef MAP_USE_CUDA
// lev6 device scratch: allocated once at the hard cap (N0 slots, Hl*Wl*1024
// cells). The addressed prefix shrinks with zdom; only that prefix is cleared
// per iteration (gen-stamp-free: da_slot is memset to -1 each build).
void VGGTRuntime::Pi4Impl::GpuIdxScratch::ensure(
        int N0, const int Hl[5], const int Wl[5]) {
    if (alloc) return;
    cudaMalloc(&ld, (size_t)N0 * sizeof(float));
    cudaMalloc(&rx, (size_t)N0 * sizeof(float));
    cudaMalloc(&ry, (size_t)N0 * sizeof(float));
    cudaMalloc(&bins, (size_t)N0 * sizeof(int));
    cudaMalloc(&pool_cnt, (size_t)N0 * sizeof(int));
    cudaMalloc(&n_alive, 5 * sizeof(int));
    cudaMalloc(&bminmax, 2 * sizeof(int));
    for (int l = 0; l < 5; l++) {
        cudaMalloc(&slot_r[l], (size_t)N0 * sizeof(int));
        cudaMalloc(&slot_c[l], (size_t)N0 * sizeof(int));
        cudaMalloc(&slot_z[l], (size_t)N0 * sizeof(int));
    }
    for (int l = 0; l < 4; l++) {
        const size_t cells = (size_t)Hl[l + 1] * Wl[l + 1] * kRefinerZDomain;
        cudaMalloc(&da_slot[l], cells * sizeof(int));
        cudaMalloc(&ft[l], (size_t)N0 * sizeof(int));
        cudaMalloc(&ft_keys[l], (size_t)N0 * sizeof(int));
        cudaMalloc(&ft_vals[l], (size_t)N0 * sizeof(int));
    }
    cudaMalloc(&ft_count, 4 * sizeof(int));
    alloc = true;
}

void VGGTRuntime::Pi4Impl::GpuIdxScratch::release() {
    if (!alloc) return;
    cudaFree(ld); cudaFree(rx); cudaFree(ry); cudaFree(bins);
    cudaFree(pool_cnt);
    cudaFree(n_alive); cudaFree(bminmax);
    for (int l = 0; l < 5; l++) {
        cudaFree(slot_r[l]); cudaFree(slot_c[l]); cudaFree(slot_z[l]);
    }
    for (int l = 0; l < 4; l++) {
        cudaFree(da_slot[l]);
        cudaFree(ft[l]); cudaFree(ft_keys[l]); cudaFree(ft_vals[l]);
    }
    cudaFree(ft_count);
    if (cub_temp) cudaFree(cub_temp);
    cub_temp = nullptr; cub_temp_bytes = 0;
    xy_valid = false;
    alloc = false;
}

// Fill the stable scratch/dims fields of a params struct (zdom/caps/out are
// set by the caller per phase).
bool VGGTRuntime::Pi4Impl::gpu_refiner_slots(
        const std::vector<float>& ld, const std::vector<float>& rx,
        const std::vector<float>& ry) {
    gidx.ensure(N0, Hl, Wl);
    void* stream = ggml_cuda_refiner_stream(be.handle);
    cudaStream_t s = (cudaStream_t)stream;
    const auto tup0 = std::chrono::steady_clock::now();
    // lev19: rx/ry are per-VIEW constants (only ld accumulates the refiner
    // residual across a view's iterations), so they upload once per view,
    // not once per iteration: 3 MB -> 1 MB on 4 of the 6 iterations.
    // (A pinned host staging buffer was measured first and REVERTED: the
    // pageable cudaMemcpyAsync costs 0.33-0.65 ms per 3 MB, the pinned one
    // 0.39-0.48 ms -- the extra 3 MB host memcpy eats the staging gain.)
    // MAPGGML_NO_XYCACHE=1 restores the per-iteration upload (A/B ctrl).
    static const bool xy_cache = getenv("MAPGGML_NO_XYCACHE") == nullptr;
    // lev20: with the device glue nothing uploads — the kernels read g_ld
    // and graph A's ray planes in place (addresses fixed for the runtime)
    if (!dg_on && !(xy_cache && gidx.xy_valid)) {
        cudaMemcpyAsync(gidx.rx, rx.data(), (size_t)N0 * sizeof(float),
                        cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(gidx.ry, ry.data(), (size_t)N0 * sizeof(float),
                        cudaMemcpyHostToDevice, s);
        gidx.xy_valid = true;
    }
    if (!dg_on)
        cudaMemcpyAsync(gidx.ld, ld.data(), (size_t)N0 * sizeof(float),
                        cudaMemcpyHostToDevice, s);
    const double ms_up = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tup0).count();
    ggml_cuda_refiner_idx p{};
    p.H = H; p.W = W; p.N0 = N0; p.Wp = Wl[4];
    for (int l = 0; l < 5; l++) { p.Hl[l] = Hl[l]; p.Wl[l] = Wl[l]; }
    if (dg_on) {   // lev20: kernels read the live tensors in place
        p.ld = (const float*)g_ld->data;
        p.rx = (const float*)a_rays_ld->data;
        p.ry = (const float*)a_rays_ld->data + N0;
    } else {
        p.ld = gidx.ld; p.rx = gidx.rx; p.ry = gidx.ry;
    }
    p.bins = gidx.bins;
    for (int l = 0; l < 5; l++) {
        p.slot_r[l] = gidx.slot_r[l];
        p.slot_c[l] = gidx.slot_c[l];
        p.slot_z[l] = gidx.slot_z[l];
    }
    p.pool_cnt = gidx.pool_cnt;
    p.n_alive = gidx.n_alive;
    p.bminmax = gidx.bminmax;
    for (int l = 0; l < 4; l++) {
        p.da_slot[l] = gidx.da_slot[l];
        p.ft[l] = gidx.ft[l];
        p.ft_keys[l] = gidx.ft_keys[l];
        p.ft_vals[l] = gidx.ft_vals[l];
    }
    p.ft_count = gidx.ft_count;
    // raw bins + {bmin,bmax} reduction (init the reducers first)
    int mm[2] = {INT_MAX, INT_MIN};
    cudaMemcpyAsync(gidx.bminmax, mm, 2 * sizeof(int),
                    cudaMemcpyHostToDevice, s);
    ggml_cuda_refiner_bins_raw(&p, stream);
    cudaStreamSynchronize(s);
    int bminmax[2];
    cudaMemcpy(bminmax, gidx.bminmax, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    const int span = bminmax[1] - bminmax[0];
    zdom[0] = std::min(kRefinerZDomain, span + 1);
    for (int l = 1; l < 5; l++) {
        zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
        p.zdom[l] = zdom[l];
    }
    p.zdom[0] = zdom[0];
    ggml_cuda_refiner_bins_sub(&p, stream);
    // clear the addressed da_slot prefix to -1 (claim-phase da_min empty
    // marker; memset is BYTE-wise: 0xFF = -1. 0x7F would give 0x7F7F7F7F,
    // NOT INT_MAX — the claim's empty check silently never fired), the
    // shared pool_cnt and the per-level claimed counts
    for (int l = 0; l < 4; l++) {
        const size_t cells = (size_t)Hl[l + 1] * Wl[l + 1] * zdom[l + 1];
        cudaMemsetAsync(gidx.da_slot[l], 0xFF, cells * sizeof(int), s);
    }
    cudaMemsetAsync(gidx.pool_cnt, 0, (size_t)N0 * sizeof(int), s);
    cudaMemsetAsync(gidx.ft_count, 0, 4 * sizeof(int), s);
    // deterministic first-touch pool, one level at a time (the host reads
    // each level's claimed count to size the next level's parent grid)
    n_alive[0] = N0;
    for (int l = 0; l < 4; l++) {
        p.cub_temp = gidx.cub_temp;
        p.cub_temp_bytes = gidx.cub_temp_bytes;
        ggml_cuda_refiner_pool_level(&p, l, n_alive[l], stream);
        cudaStreamSynchronize(s);
        // the launcher may have grown the CUB temp storage: persist it
        gidx.cub_temp = p.cub_temp;
        gidx.cub_temp_bytes = p.cub_temp_bytes;
        cudaMemcpy(&n_alive[l + 1], gidx.ft_count + l, sizeof(int),
                   cudaMemcpyDeviceToHost);
    }
    // the fill phase reads n_alive on device for the sentinel tails
    cudaMemcpyAsync(gidx.n_alive, n_alive, 5 * sizeof(int),
                    cudaMemcpyHostToDevice, s);
    if (getenv("MAPGGML_GPU_IDX_DEBUG"))
        fprintf(stderr, "[GPUIDX] up=%.3fms span=%d zdom=%d,%d,%d,%d,%d n_alive=%d,%d,%d,%d,%d\n",
                ms_up, span, zdom[0], zdom[1], zdom[2], zdom[3], zdom[4],
                n_alive[0], n_alive[1], n_alive[2], n_alive[3], n_alive[4]);
    return true;
}

void VGGTRuntime::Pi4Impl::gpu_refiner_fill() {
    void* stream = ggml_cuda_refiner_stream(be.handle);
    ggml_cuda_refiner_idx p{};
    p.H = H; p.W = W; p.N0 = N0; p.Wp = Wl[4];
    for (int l = 0; l < 5; l++) {
        p.Hl[l] = Hl[l]; p.Wl[l] = Wl[l];
        p.zdom[l] = zdom[l]; p.caps[l] = gb_caps[l];
    }
    if (dg_on) {   // lev20: same device-resident geometry as the slots phase
        p.ld = (const float*)g_ld->data;
        p.rx = (const float*)a_rays_ld->data;
        p.ry = (const float*)a_rays_ld->data + N0;
    } else {
        p.ld = gidx.ld; p.rx = gidx.rx; p.ry = gidx.ry;
    }
    p.bins = gidx.bins;
    for (int l = 0; l < 5; l++) {
        p.slot_r[l] = gidx.slot_r[l];
        p.slot_c[l] = gidx.slot_c[l];
        p.slot_z[l] = gidx.slot_z[l];
    }
    p.pool_cnt = gidx.pool_cnt;
    p.n_alive = gidx.n_alive;
    p.bminmax = gidx.bminmax;
    for (int l = 0; l < 4; l++) p.da_slot[l] = gidx.da_slot[l];
    for (int l = 0; l < 5; l++) p.out_conv[l] = (int*)b_idx[l]->data;
    for (int l = 0; l < 4; l++) {
        for (int k = 0; k < 8; k++)
            p.out_pool[l][k] = (int*)b_pool_idx[l][k]->data;
        p.out_pinv[l] = (float*)b_pool_inv[l]->data;
        p.out_up[l] = (int*)b_up_idx[l]->data;
    }
    p.out_cond = (int*)b_cond_idx->data;
    p.out_feat = (float*)b_feat->data;
    ggml_cuda_refiner_fill(&p, stream);
    // sync before graph compute: guarantee the index writes are visible
    // (mirrors the host upload path's tail sync; cheap vs the host fill).
    cudaStreamSynchronize((cudaStream_t)stream);
}
#endif  // MAP_USE_CUDA

// Host phase 2: fill the index/feature buffers against the finalized
// capacities (gb_caps): 27 submanifold-conv neighbor indices per level,
// 8 pool member indices + 1/count per pooled slot, parent indices for the
// nearest upsample, the bottleneck condition gather, and the (rays,
// log_depth) feature matrix. Missing neighbors use the sentinel zero row
// at index gb_caps[l] of the gathered level.
bool VGGTRuntime::Pi4Impl::fill_refiner_indices(
    const std::vector<float>& log_depth, const std::vector<float>& rays_x,
    const std::vector<float>& rays_y) {
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto msb = [](std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tp = now();
    for (int l = 0; l < 4; l++) {
        // pool member indices (8 members per output slot) + 1/count.
        // Buffers are sized to CAPACITY and sentinel-padded up front so the
        // upload is a single tensor_set (the parallel loop overwrites only
        // the real prefix; padding keeps addressing the zero row).
        const size_t capc = (size_t)gb_caps[l + 1];
        const int na = n_alive[l + 1];
        // sentinel-fill only the padding tail [n_alive, capacity): the real
        // prefix is fully overwritten by the parallel loop below. n_alive
        // is NOT monotone within a frame (measured: it can grow again), so
        // the whole tail is refilled every iteration — still ~10x cheaper
        // than assign() over the full capacity.
        for (int k = 0; k < 8; k++) {
            ref_pidx[l][k].resize(capc);
            std::fill(ref_pidx[l][k].begin() + na, ref_pidx[l][k].end(),
                      gb_caps[l]);
        }
        ref_pinv[l].resize(capc);
        std::fill(ref_pinv[l].begin() + na, ref_pinv[l].end(), 0.0f);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < n_alive[l + 1]; t++) {
            const int r = slot_r[l + 1][t], c = slot_c[l + 1][t],
                      z = slot_z[l + 1][t];
            for (int k = 0; k < 8; k++) {
                const int nr = r * 2 + ((k >> 2) & 1);
                const int nc = c * 2 + ((k >> 1) & 1);
                const int nz = z * 2 + (k & 1);
                const int hit = find_slot(l, nr, nc, nz);
                // sentinel = the zero row at index gb_caps[l] (NOT n_alive:
                // with fixed capacity, n_alive addresses a padding slot whose
                // features are bias-propagated garbage, not zeros)
                ref_pidx[l][k][t] =
                    hit >= 0 ? hit : gb_caps[l];
            }
            ref_pinv[l][t] = 1.0f / (float)pool_cnt[t];
        }
    }
    ms_fill_pool += msb(tp, now());
    const auto tc0 = now();

    // submanifold conv neighbor indices per level, slot-major im2col order
    // [t*27 + k] so a single get_rows yields the {27*C, cap} im2col matrix.
    // Level 0 is the dense pixel grid: slot t = pixel (r,c) at z=bins[t],
    // so a neighbor (r+k0,c+k1,z+k2) exists iff in-bounds and the target
    // pixel's bin equals z+k2 — a direct array probe, no hashmap. This
    // removes ~N0*27 hash lookups per iteration (the host-index bottleneck).
    // vk_conv0: the SAME probe runs on device (patch 0014) — skip the host
    // fill; slot_z[0] (its only input) is still produced by the slots phase.
    if (!vk_conv0()) {
        // dense level 0: the parallel loop writes EVERY element, so resize
        // (no sentinel pre-fill needed; capacity == N0 is constant)
        ref_conv[0].resize((size_t)N0 * 27);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < N0; t++) {
            const int r = t / W, c = t % W, z = slot_z[0][t];
            for (int k = 0; k < 27; k++) {
                const int k0 = k / 9 - 1, k1 = (k / 3) % 3 - 1, k2 = k % 3 - 1;
                const int r2 = r + k0, c2 = c + k1, z2 = z + k2;
                int hit = -1;
                if (r2 >= 0 && r2 < H && c2 >= 0 && c2 < W && z2 >= 0) {
                    const int p2 = r2 * W + c2;
                    if (slot_z[0][p2] == z2) hit = p2;
                }
                ref_conv[0][(size_t)t * 27 + k] = hit >= 0 ? hit : N0;
            }
        }
    }
    ms_fill_conv0 += msb(tc0, now());
    const auto tcp = now();
    // pooled levels 1-4: arbitrary bucket structure -> hashmap lookup
    for (int l = 1; l < 5; l++) {
        const size_t capc = (size_t)gb_caps[l] * 27;
        ref_conv[l].resize(capc);
        std::fill(ref_conv[l].begin() + (size_t)n_alive[l] * 27,
                  ref_conv[l].end(), gb_caps[l]);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < n_alive[l]; t++) {
            for (int k = 0; k < 27; k++) {
                const int k0 = k / 9 - 1, k1 = (k / 3) % 3 - 1, k2 = k % 3 - 1;
                const int hit = find_slot(l, slot_r[l][t] + k0,
                                          slot_c[l][t] + k1,
                                          slot_z[l][t] + k2);
                ref_conv[l][(size_t)t * 27 + k] = hit >= 0 ? hit : gb_caps[l];
            }
        }
    }
    ms_fill_convp += msb(tcp, now());
    const auto tu = now();

    // nearest upsample: each skip-coordinate slot copies its parent
    for (int i = 0; i < 4; i++) {
        const int lt = 3 - i, ls = lt + 1;
        const size_t capc = (size_t)gb_caps[lt];
        ref_up[i].resize(capc);
        std::fill(ref_up[i].begin() + n_alive[lt], ref_up[i].end(),
                  gb_caps[ls]);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < n_alive[lt]; t++) {
            const int hit = find_slot(ls, slot_r[lt][t] >> 1,
                                      slot_c[lt][t] >> 1, slot_z[lt][t] >> 1);
            ref_up[i][t] = hit >= 0 ? hit : gb_caps[ls];
        }
    }
    ms_fill_up += msb(tu, now());
    const auto tf = now();

    // bottleneck condition gather: (row4, col4) addresses the (Hp, Wp) grid
    ref_cond.resize((size_t)gb_caps[4]);
    std::fill(ref_cond.begin() + n_alive[4], ref_cond.end(), 0);
    for (int t = 0; t < n_alive[4]; t++)
        ref_cond[t] = slot_c[4][t] + Wp * slot_r[4][t];

    // feature matrix {3, N0} in ne0-fast layout: per-pixel interleaved
    // [rays_x, rays_y, log_depth] (a channel-major upload would scramble
    // every slot's feature vector — ggml reads ne0 fastest)
    ref_feat.resize((size_t)3 * N0);
    for (int n = 0; n < N0; n++) {
        ref_feat[(size_t)3 * n + 0] = rays_x[n];
        ref_feat[(size_t)3 * n + 1] = rays_y[n];
        ref_feat[(size_t)3 * n + 2] = log_depth[n];
    }
#ifdef MAP_CUDA_HOSTPIN
    // page-lock the upload sources (28 MB conv0 + 3 MB feat + the pooled
    // index buffers per iteration); registration follows reallocation and
    // is a no-op once the vectors stabilize at capacity
    pin_conv0.pin(ref_conv[0].data(), ref_conv[0].size() * sizeof(int));
    pin_feat.pin(ref_feat.data(), ref_feat.size() * sizeof(float));
    for (int l = 0; l < 4; l++) {
        for (int k = 0; k < 8; k++)
            pin_pidx[l][k].pin(ref_pidx[l][k].data(),
                               ref_pidx[l][k].size() * sizeof(int));
        pin_pinv[l].pin(ref_pinv[l].data(), ref_pinv[l].size() * sizeof(float));
        pin_convp[l].pin(ref_conv[l + 1].data(),
                         ref_conv[l + 1].size() * sizeof(int));
        pin_up[l].pin(ref_up[l].data(), ref_up[l].size() * sizeof(int));
    }
    pin_cond.pin(ref_cond.data(), ref_cond.size() * sizeof(int));
#endif
    ms_fill_feat += msb(tf, now());
    return true;
}

// b_cond transpose+upload, split out of upload_refiner_indices: the
// condition is identical across the 3 iterations of a frame, so run() calls
// this only at iter 0 or after a graph-B rebuild.
void VGGTRuntime::Pi4Impl::upload_cond() {
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto tuc = now();
    // condition {512, Hp*Wp} in ne0-fast slot-major layout: row t of the
    // (Hp, Wp) grid carries its 512 channels contiguously (a channel-major
    // upload would scramble the gather — see ref_feat for the same trap)
    {
        std::vector<float> c2((size_t)512 * Hp * Wp);
        for (int r = 0; r < Hp; r++)
            for (int cc = 0; cc < Wp; cc++) {
                const size_t t = (size_t)r * Wp + cc;
                for (int ch = 0; ch < 512; ch++)
                    c2[t * 512 + ch] =
                        host_cond[(size_t)ch * Hp * Wp + t];
            }
        ggml_backend_tensor_set(b_cond, c2.data(), 0,
                                (size_t)512 * Hp * Wp * sizeof(float));
    }
    ms_up_cond += std::chrono::duration<double, std::milli>(now() - tuc).count();
}

// Copy the host index buffers into graph B's input tensors (called after
// build_graph_b has sized those tensors to n_alive). The host buffers are
// pre-padded to capacity by fill_refiner_indices, so each input is ONE
// copy. CUDA: the generic tensor_set path syncs after EVERY copy (45
// cudaMemcpyAsync+streamSynchronize round trips per iteration); all ggml
// CUDA buffer ops run on cudaStreamPerThread, so batch the copies async
// and sync ONCE at the tail — the sync still completes before run() launches
// graph compute on the backend's main stream (same ordering guarantee as
// the per-set syncs). MAPGGML_SYNC_UPLOAD=1 restores the legacy path (A/B).
void VGGTRuntime::Pi4Impl::upload_refiner_indices() {
#ifdef MAP_USE_CUDA
    static const bool sync_upload = getenv("MAPGGML_SYNC_UPLOAD") != nullptr;
    if (be.name.rfind("CUDA", 0) == 0 && !sync_upload) {
        auto aset = [](ggml_tensor* t, const void* data, size_t bytes) {
            cudaMemcpyAsync(t->data, data, bytes, cudaMemcpyHostToDevice,
                            cudaStreamPerThread);
        };
        for (int l = 0; l < 4; l++) {
            const size_t capc = (size_t)gb_caps[l + 1];
            for (int k = 0; k < 8; k++)
                aset(b_pool_idx[l][k], ref_pidx[l][k].data(),
                     capc * sizeof(int));
            aset(b_pool_inv[l], ref_pinv[l].data(), capc * sizeof(float));
        }
        for (int l = 0; l < 5; l++) {
            const size_t capc = (l == 0 ? (size_t)N0 : (size_t)gb_caps[l]);
            aset(b_idx[l], ref_conv[l].data(), capc * 27 * sizeof(int));
        }
        for (int i = 0; i < 4; i++) {
            const int lt = 3 - i;
            aset(b_up_idx[i], ref_up[i].data(),
                 (size_t)gb_caps[lt] * sizeof(int));
        }
        aset(b_cond_idx, ref_cond.data(), (size_t)gb_caps[4] * sizeof(int));
        aset(b_feat, ref_feat.data(), (size_t)3 * N0 * sizeof(float));
        cudaStreamSynchronize(cudaStreamPerThread);
        return;
    }
#endif
    for (int l = 0; l < 4; l++) {
        const size_t capc = (size_t)gb_caps[l + 1];
        for (int k = 0; k < 8; k++)
            ggml_backend_tensor_set(b_pool_idx[l][k], ref_pidx[l][k].data(),
                                    0, capc * sizeof(int));
        ggml_backend_tensor_set(b_pool_inv[l], ref_pinv[l].data(), 0,
                                capc * sizeof(float));
    }
    for (int l = 0; l < 5; l++) {
#ifdef MAP_USE_VULKAN
        if (l == 0 && vk_conv0()) {
            // lev13 vk-4: 1 MB z-bin upload + device kernel replaces the
            // 28 MB conv0 index upload (bit-identical integer probe)
            ggml_backend_tensor_set(b_zbin0, slot_z[0].data(), 0,
                                    (size_t)N0 * sizeof(int));
            ggml_vk_refiner_conv0(be.handle, b_zbin0, b_idx[0], H, W);
            continue;
        }
#endif
        const size_t capc = (l == 0 ? (size_t)N0 : (size_t)gb_caps[l]);
        ggml_backend_tensor_set(b_idx[l], ref_conv[l].data(), 0,
                                capc * 27 * sizeof(int));
    }
    for (int i = 0; i < 4; i++) {
        const int lt = 3 - i;
        ggml_backend_tensor_set(b_up_idx[i], ref_up[i].data(), 0,
                                (size_t)gb_caps[lt] * sizeof(int));
    }
    ggml_backend_tensor_set(b_cond_idx, ref_cond.data(), 0,
                            (size_t)gb_caps[4] * sizeof(int));
    ggml_backend_tensor_set(b_feat, ref_feat.data(), 0,
                            (size_t)3 * N0 * sizeof(float));
}

// -----------------------------------------------------------------
// Pi4 tracking (phase 2). Layout contract (iron rule #4): flat token
// matrices are {C, N} ne0-fast with N = S*h2*w2 frame-major (n = p + Npix*s,
// p = y*w2+x) == numpy (S, h2, w2, C) bytes; conv-layout tensors are the
// usual {W, H, C, N} == numpy (N, H, W, C). The warp is a 4-corner bilinear
// gather: host computes row indices + weights from the current flow, the
// graph does get_rows + weighted sum (no grid_sample op needed; sentinel
// row N implements grid_sample's ZERO padding). align_corners=True cancels
// warp()'s 2/(w-1) grid normalization, so sample coords are (x+fx, y+fy).

ggml_tensor* VGGTRuntime::Pi4Impl::rgb_residual(ggml_context* ctx,
                                                ggml_tensor* x,
                                                const std::string& p,
                                                int k, int stride) {
    // official RGBResidual: GELU -> conv(k, stride, pad k//2 ZERO) -> GELU
    // -> conv3(pad 1) + skip (1x1 stride when channels/stride change)
    ggml_tensor* a = ggml_gelu_erf(ctx, x);
    a = conv_2d_f32(ctx, w((p + ".conv.1.weight").c_str()), a,
                    stride, stride, k / 2, k / 2);
    a = ggml_add(ctx, a, bias4(ctx, w((p + ".conv.1.bias").c_str()), a->ne[2]));
    a = ggml_gelu_erf(ctx, a);
    a = conv_2d_f32(ctx, w((p + ".conv.3.weight").c_str()), a, 1, 1, 1, 1);
    a = ggml_add(ctx, a, bias4(ctx, w((p + ".conv.3.bias").c_str()), a->ne[2]));
    ggml_tensor* skip = x;
    if (x->ne[2] != a->ne[2] || stride != 1) {
        skip = conv_2d_f32(ctx, w((p + ".skip_conv.weight").c_str()), x,
                           stride, stride, 0, 0);
        skip = ggml_add(ctx, skip,
                        bias4(ctx, w((p + ".skip_conv.bias").c_str()),
                              skip->ne[2]));
    }
    return ggml_add(ctx, a, skip);
}

// Static tracking tables (built once): the convex-upsample 3x3 neighbor
// rows (zero-padded -> sentinel Ntot) and the bicubic-interpolated
// refine_net pos_embed rows (official non-antialias Keys A=-0.75 kernel,
// scale_factor = h2/32, 8x8 source grid -> (h2/4)x(w2/4)).
void VGGTRuntime::Pi4Impl::build_trk_static_tables() {
    for (int k = 0; k < 9; k++) {
        const int ky = k / 3 - 1, kx = k % 3 - 1;
        cidx[k].resize(Ntot);
        for (int s = 0; s < S; s++)
            for (int y = 0; y < h2; y++)
                for (int x = 0; x < w2; x++) {
                    const int y2 = y + ky, x2 = x + kx;
                    const bool ok = y2 >= 0 && y2 < h2 && x2 >= 0 && x2 < w2;
                    cidx[k][(size_t)s * Npix + y * w2 + x] =
                        ok ? s * Npix + y2 * w2 + x2 : Ntot;
                }
    }
    const HostTensor& pe = m->tensors.at("trk.head.refine_net.pos_embed");
    const int G = h2 / 4;                     // output token grid side
    std::vector<float> pef((size_t)384 * 64);
    if (pe.type == GGML_TYPE_F32) {
        std::memcpy(pef.data(), pe.data.data(), pef.size() * sizeof(float));
    } else {
        for (size_t i = 0; i < pef.size(); i++) {
            ggml_fp16_t h16;
            std::memcpy(&h16, pe.data.data() + i * 2, 2);
            pef[i] = ggml_fp16_to_fp32(h16);
        }
    }
    pos_rows.assign((size_t)384 * Pt, 0.0f);
    if (G == 8) {                             // official identity branch
        std::copy(pef.begin(), pef.end(), pos_rows.begin());
        return;
    }
    const float sc = 8.0f / (float)G;         // 1/scale_factor
    for (int a = 0; a < G; a++) {
        const float cy = sc * (a + 0.5f) - 0.5f;
        const int iy = (int)std::floor(cy);
        const float ty = cy - (float)iy;
        float wy[4]; int sy[4];
        for (int i = 0; i < 4; i++) {
            wy[i] = cubic_w_nonaa(ty + 1.0f - (float)i);
            sy[i] = std::max(0, std::min(7, iy - 1 + i));
        }
        for (int b = 0; b < G; b++) {
            const float cx = sc * (b + 0.5f) - 0.5f;
            const int ix = (int)std::floor(cx);
            const float tx = cx - (float)ix;
            float wx[4]; int sx[4];
            for (int j = 0; j < 4; j++) {
                wx[j] = cubic_w_nonaa(tx + 1.0f - (float)j);
                sx[j] = std::max(0, std::min(7, ix - 1 + j));
            }
            float* dst = pos_rows.data() + (size_t)384 * (a * G + b);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) {
                    const float wgt = wy[i] * wx[j];
                    const float* srcp =
                        pef.data() + (size_t)384 * (sy[i] * 8 + sx[j]);
                    for (int c = 0; c < 384; c++) dst[c] += wgt * srcp[c];
                }
        }
    }
}

// Bilinear warp gather indices/weights from the current flow (host, per
// iteration). Corner i: (x0 + (i&1), y0 + (i>>1)); out-of-bounds corners
// address the sentinel zero row with weight 0 (grid_sample zeros padding).
void VGGTRuntime::Pi4Impl::fill_warp_indices() {
    for (int i = 0; i < 4; i++) { widx[i].resize(Ntot); wwgt[i].resize(Ntot); }
#pragma omp parallel for schedule(static)
    for (int n = 0; n < Ntot; n++) {
        const int s = n / Npix, p = n % Npix;
        const int y = p / w2, x = p % w2;
        // trk_flow mirrors the ggml {2,Ntot} byte order: ne0=2 fastest =>
        // INTERLEAVED (x,y) per pixel, NOT plane-first (pitfall #10; the
        // plane-first read crossed x/y from iter1 on, iter0's zero flow
        // hid it)
        const float sx = (float)x + trk_flow[(size_t)2 * n];
        const float sy = (float)y + trk_flow[(size_t)2 * n + 1];
        const int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
        const float tx = sx - (float)x0, ty = sy - (float)y0;
        for (int i = 0; i < 4; i++) {
            const int cx = x0 + (i & 1), cy = y0 + (i >> 1);
            const bool ok = cx >= 0 && cx < w2 && cy >= 0 && cy < h2;
            widx[i][n] = ok ? s * Npix + cy * w2 + cx : Ntot;
            wwgt[i][n] = ok ? ((i & 1) ? tx : 1.0f - tx) *
                                  ((i >> 1) ? ty : 1.0f - ty)
                            : 0.0f;
        }
    }
}

// N-aware PixelShuffle(2) (see the declaration comment): identical phase
// math to the shared helper, but the intermediate reshapes carry Co*N in
// ne3 so the batch axis survives.
ggml_tensor* VGGTRuntime::Pi4Impl::pixel_shuffle2n(ggml_context* ctx,
                                                   ggml_tensor* a) const {
    const int64_t W4 = a->ne[0], H4 = a->ne[1];
    const int64_t Co = a->ne[2] / 4, N = a->ne[3];
    ggml_tensor* g[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            g[i][j] = ggml_cont(ctx, ggml_view_4d(
                ctx, a, W4, H4, Co, N, a->nb[1], a->nb[2] * 4, a->nb[3],
                (size_t)(i * 2 + j) * a->nb[2]));
    ggml_tensor* xc[2];
    for (int i = 0; i < 2; i++) {
        ggml_tensor* u = ggml_reshape_4d(ctx,
            ggml_concat(ctx, g[i][0], g[i][1], 0), W4, 2, H4, Co * N);
        xc[i] = ggml_cont(ctx, ggml_reshape_4d(
            ctx, ggml_cont(ctx, ggml_permute(ctx, u, 1, 0, 2, 3)),
            2 * W4, H4, Co, N));
    }
    ggml_tensor* v = ggml_reshape_4d(ctx,
        ggml_concat(ctx, xc[0], xc[1], 1), 2 * W4, H4, 2, Co * N);
    return ggml_cont(ctx, ggml_reshape_4d(
        ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)),
        2 * W4, 2 * H4, Co, N));
}

// T0: static tracking features. motion tokens -> proj(LN+Linear) ->
// ConvPyramid((512,256,128,128),128) [same structure as graph A's point
// pyramid, 4 levels]; normalized images -> denorm clamp -> RGBEncoder ->
// 128; fmap_conv(cat) -> 64 @ H/2. Then query-rotate the frame axis and
// flatten to {64, N}; hidden0 = hidden_conv(cat(ref, features)).
bool VGGTRuntime::Pi4Impl::build_graph_t0() {
    t0ictx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    if (!t0ictx) return false;
    in_eps4 = ggml_new_tensor_4d(t0ictx, GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_set_input(in_eps4);
    t0_mtok = ggml_new_tensor_3d(t0ictx, GGML_TYPE_F32, C, P, S);
    t0_order = ggml_new_tensor_1d(t0ictx, GGML_TYPE_I32, S);
    ggml_set_input(t0_mtok); ggml_set_input(t0_order);
    const size_t kN = 2048;
    t0ctx = ggml_init({ggml_tensor_overhead() * kN +
                           ggml_graph_overhead_custom(kN, false), nullptr, true});
    if (!t0ctx) return false;
    ggml_context* gc = t0ctx;
    // motion branch (official Tracker.proj + motion_features, f32)
    ggml_tensor* pj = ln(gc, t0_mtok, w("trk.proj.0.weight"),
                         w("trk.proj.0.bias"), 1e-5f);
    pj = lin(gc, pj, w("trk.proj.1.weight"), w("trk.proj.1.bias"));
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(pj);
        t0_dbg.push_back(pj);
        t0_dbg_names.push_back("p4_trk_proj");
    }
#endif
    ggml_tensor* base = ggml_cont(gc, ggml_permute(gc, pj, 1, 0, 2, 3));
    base = ggml_reshape_4d(gc, base, Wp, Hp, C, S);
    ggml_tensor* uv[4];
    for (int l = 0; l < 4; l++)
        uv[l] = ggml_repeat(gc, a_uv[l],
                            ggml_new_tensor_4d(gc, GGML_TYPE_F32,
                                               Wp << l, Hp << l, 2, S));
    ggml_tensor* l0 = ggml_concat(gc, base, uv[0], 2);      // {Wp,Hp,1026,S}
    ggml_tensor* mo = conv1x1_p(gc, l0, "trk.motion_features.input_blocks.0");
    mo = conv_residual(gc, mo, "trk.motion_features.res_blocks.0.0");
    // batched resampler (the shared one's pixel_shuffle2 is N=1-only)
    auto trk_resampler = [&](ggml_tensor* x, const std::string& p) {
        ggml_tensor* a = conv3x3_rep(gc, x, p + ".0");
        a = pixel_shuffle2n(gc, ggml_cont(gc, a));
        return conv3x3_rep(gc, a, p + ".2");
    };
    for (int l = 1; l < 4; l++) {
        mo = trk_resampler(mo,
                       "trk.motion_features.resamplers." + std::to_string(l - 1));
        mo = ggml_add(gc, mo, conv1x1_p(gc, uv[l],
                        "trk.motion_features.input_blocks." + std::to_string(l)));
        mo = conv_residual(gc, mo,
                           "trk.motion_features.res_blocks." + std::to_string(l) + ".0");
    }
    mo = conv1x1_p(gc, mo, "trk.motion_features.output");   // {w2,h2,128,S}
    // RGB branch: pi4.forward passes the NORMALIZED images to Tracker,
    // which denormalizes them back ((images*std+mean).clamp(0,1),
    // tracking.py L389-391). in_images here is RAW [0,1], so replicate the
    // full normalize->denormalize round trip (fp identity up to rounding)
    ggml_tensor* nrm = ggml_div(gc, ggml_sub(gc, in_images, in_mean), in_std);
    ggml_tensor* rgb = ggml_clamp(gc,
        ggml_add(gc, ggml_mul(gc, nrm, in_std), in_mean), 0.0f, 1.0f);
    const std::string rp = "trk.rgb_encoder.";
    ggml_tensor* first = rgb_residual(gc,
        rgb_residual(gc, rgb, rp + "ds1", 7, 2), rp + "conv1", 3, 1);
    ggml_tensor* second = rgb_residual(gc, first, rp + "conv2", 3, 2);
    ggml_tensor* third = rgb_residual(gc, second, rp + "conv3", 3, 2);
    ggml_tensor* fourth = rgb_residual(gc, third, rp + "conv4", 3, 2);
    ggml_tensor* up = ggml_add(gc,
        ggml_conv_transpose_2d_p0(gc, w((rp + "up_4.weight").c_str()), fourth, 2),
        bias4(gc, w((rp + "up_4.bias").c_str()), 256));
    third = rgb_residual(gc, ggml_add(gc, third, up), rp + "proj_3", 3, 1);
    up = ggml_add(gc,
        ggml_conv_transpose_2d_p0(gc, w((rp + "up_3.weight").c_str()), third, 2),
        bias4(gc, w((rp + "up_3.bias").c_str()), 128));
    second = rgb_residual(gc, ggml_add(gc, second, up), rp + "proj_2", 3, 1);
    up = ggml_add(gc,
        ggml_conv_transpose_2d_p0(gc, w((rp + "up_2.weight").c_str()), second, 2),
        bias4(gc, w((rp + "up_2.bias").c_str()), 64));
    ggml_tensor* rgbf = rgb_residual(gc, ggml_add(gc, first, up),
                                     rp + "proj_1", 3, 1);  // {w2,h2,128,S}
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(mo);
        t0_dbg.push_back(mo);
        t0_dbg_names.push_back("p4_trk_mfeat");
        ggml_set_output(rgbf);
        t0_dbg.push_back(rgbf);
        t0_dbg_names.push_back("p4_trk_rgbf");
    }
#endif
    ggml_tensor* feat = conv1x1_p(gc, ggml_concat(gc, mo, rgbf, 2),
                                  "trk.head.fmap_conv");    // {w2,h2,64,S}
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(feat);
        t0_dbg.push_back(feat);
        t0_dbg_names.push_back("p4_trk_features");
    }
#endif
    // query rotation on the frame axis: {w2,h2,64,S} -> {64*Npix, S} rows,
    // get_rows(order) -> reshape {64, N} (frame-major flat, p = y*w2+x)
    ggml_tensor* fr = ggml_cont(gc, ggml_permute(gc, feat, 1, 2, 0, 3));
    fr = ggml_reshape_2d(gc, fr, (int64_t)64 * Npix, S);
    fr = ggml_get_rows(gc, fr, t0_order);
    t0_feat = ggml_reshape_3d(gc, fr, 64, Npix, S);         // {64, N}
    ggml_set_output(t0_feat);
    t0_ref = ggml_cont(gc, ggml_view_2d(gc, t0_feat, 64, Npix,
                                        t0_feat->nb[1], 0));
    ggml_set_output(t0_ref);
    ggml_tensor* ref_rep = ggml_repeat(gc, t0_ref,
        ggml_new_tensor_2d(gc, GGML_TYPE_F32, 64, Ntot));
    ggml_tensor* h0 = ggml_mul_mat(gc,
        ggml_reshape_2d(gc, w("trk.head.hidden_conv.weight"), 128, 64),
        ggml_concat(gc, ref_rep, ggml_reshape_2d(gc, t0_feat, 64, Ntot), 0));
    t0_hidden0 = ggml_add(gc, h0,
        ggml_reshape_3d(gc, w("trk.head.hidden_conv.bias"), 64, 1, 1));
    ggml_set_output(t0_hidden0);
    graph_t0 = ggml_new_graph_custom(gc, kN, false);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE())
        for (ggml_tensor* t : t0_dbg)
            ggml_build_forward_expand(graph_t0, t);
#endif
    ggml_build_forward_expand(graph_t0, t0_feat);
    ggml_build_forward_expand(graph_t0, t0_ref);
    ggml_build_forward_expand(graph_t0, t0_hidden0);
    t0alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    t0ibuf = ggml_backend_alloc_ctx_tensors(t0ictx, be.handle);
    if (!t0ibuf) return false;
    float epsv0 = 1e-5f;
    ggml_backend_tensor_set(in_eps4, &epsv0, 0, sizeof(float));
    if (!ggml_gallocr_alloc_graph(t0alloc, graph_t0)) {
        log_error("pi4: tracking graph T0 allocation failed");
        return false;
    }
    log_info("pi4: tracking graph T0 built (%d nodes)",
             ggml_graph_n_nodes(graph_t0));
    return true;
}

// Convex upsampling (official tracking.py convex_upsample): per-pixel
// 9-way softmax mask over the 3x3 neighborhood, then 2x2 phase interleave.
// weights {w2,h2,36,S} channel c = 4*k + ph (torch reshape (9,2,2)); field
// {2, Ntot} (the caller pre-scales flow by 2, information stays unscaled).
// Layout: permute weights channel-fastest {36,Npix,S}, view {4,9,Npix,S}
// (i0 = ph = c%4, i1 = k = c/4), permute + softmax over k (ne0), reshape
// rows {36,Ntot} with row = k + 9*ph; per-phase acc {2,Ntot} reshaped
// {Npix,2,1,S}, concat phases on axis2 -> {Npix,2,4,S}, permute to channel
// c*4+ph, pixel_shuffle2 -> {W,H,2,S}. OOB neighbors hit the sentinel zero
// row (F.unfold zero padding).
ggml_tensor* VGGTRuntime::Pi4Impl::convex_upsample(ggml_context* ctx,
                                                   ggml_tensor* field,
                                                   ggml_tensor* weights) {
    ggml_tensor* m = ggml_cont(ctx, ggml_permute(ctx, weights, 1, 2, 0, 3));
    m = ggml_reshape_3d(ctx, m, 36, Npix, S);            // channel-fastest
    m = ggml_view_4d(ctx, m, 4, 9, Npix, S, 4 * sizeof(float),
                     36 * sizeof(float), (size_t)36 * Npix * sizeof(float), 0);
    m = ggml_cont(ctx, ggml_permute(ctx, m, 1, 0, 2, 3));  // {9,4,Npix,S}
    // flatten the batch axes into ne1: the CUDA softmax grid is
    // (ne1,ne2,ne3) and ne2 = Npix exceeds the 65535 grid-y limit
    m = ggml_reshape_2d(ctx, m, 9, (int64_t)4 * Ntot);
    m = ggml_soft_max(ctx, m);                           // softmax over k
    // the mr row views below address mask row r = k+9*ph as a CONTIGUOUS
    // Ntot block at byte offset r*Ntot*4, so the layout must be {Ntot,36}
    // (n fastest). Softmax output {9,4*Ntot} is k-fastest — permute n to
    // ne0 first (one cont per call), otherwise every mr row reads a
    // scrambled mix of mask entries. NOTE ggml_permute axis_i is the
    // DESTINATION of source axis i (ne[axis_i]=a->ne[i], ggml.c L3903),
    // the inverse of numpy transpose: {9,4,Ntot} -> {Ntot,9,4} is (1,2,0,3)
    m = ggml_reshape_3d(ctx, m, 9, 4, Ntot);
    m = ggml_cont(ctx, ggml_permute(ctx, m, 1, 2, 0, 3));  // {Ntot,9,4}
    m = ggml_reshape_2d(ctx, m, Ntot, 36);               // flat = n + Ntot*r
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(m);
        t1_dbg.push_back(m);
        t1_dbg_names.push_back("p4_trk_cumask");         // {Ntot,36}
    }
#endif
    ggml_tensor* aug = ggml_concat(ctx, field, t1_zero2, 1);  // {2,Ntot+1}
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(aug);
        t1_dbg.push_back(aug);
        // distinguish the two calls: field ne1 == Ntot+1 only after concat;
        // use the field's own name tag via a static counter per build
        t1_dbg_names.push_back(std::string("p4_trk_cuaug_") +
                               (cu_call_idx++ == 0 ? "flow" : "info"));
    }
#endif
    ggml_tensor* phases[4];
    for (int ph = 0; ph < 4; ph++) {
        ggml_tensor* acc = nullptr;
        for (int k = 0; k < 9; k++) {
            ggml_tensor* gk = ggml_get_rows(ctx, aug, t1_cidx[k]);  // {2,Ntot}
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && ph == 0 && k == 0) {
                ggml_set_output(gk);
                t1_dbg.push_back(gk);
                t1_dbg_names.push_back("p4_trk_cug0");   // {2,Ntot}
            }
#endif
            // view_1d + reshape: a view_2d here would synthesize
            // nb2 = nb1*ne1 = Ntot^2*4 > uint32 max, tripping the CUDA
            // bin-bcast stride assert even though ne2 == 1
            ggml_tensor* mr = ggml_reshape_2d(ctx,
                ggml_view_1d(ctx, m, Ntot,
                             (size_t)(k + 9 * ph) * Ntot * sizeof(float)),
                1, Ntot);
            ggml_tensor* t = ggml_mul(ctx, gk, mr);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && ph == 0 && k == 4) {
                ggml_set_output(mr);
                t1_dbg.push_back(mr);
                t1_dbg_names.push_back("p4_trk_cumr4");  // {1,Ntot}
                ggml_set_output(t);
                t1_dbg.push_back(t);
                t1_dbg_names.push_back("p4_trk_cut4");   // {2,Ntot}
            }
#endif
            acc = acc ? ggml_add(ctx, acc, t) : t;
        }
        // acc is {2,Ntot} INTERLEAVED (c fastest); the concat below needs
        // {Npix,2,1,S} (pixel fastest). A bare reshape_4d would fold the
        // channel into the pixel index — reorder via permute+cont first
        ggml_tensor* a3 = ggml_reshape_3d(ctx, acc, 2, Npix, S);
        phases[ph] = ggml_reshape_4d(ctx,
            ggml_cont(ctx, ggml_permute(ctx, a3, 1, 0, 2, 3)),  // {Npix,2,S}
            Npix, 2, 1, S);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(acc);
            t1_dbg.push_back(acc);
            t1_dbg_names.push_back("p4_trk_cuacc" + std::to_string(ph));
        }
#endif
    }
    ggml_tensor* cat = ggml_concat(
        ctx, ggml_concat(ctx, phases[0], phases[1], 2),
        ggml_concat(ctx, phases[2], phases[3], 2), 2);   // {Npix,2,4,S}
    cat = ggml_cont(ctx, ggml_permute(ctx, cat, 0, 2, 1, 3));  // {Npix,4,2,S}
    cat = ggml_reshape_4d(ctx, cat, w2, h2, 8, S);       // channel c*4+ph
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(cat);
        t1_dbg.push_back(cat);
        t1_dbg_names.push_back("p4_trk_cucat");          // {w2,h2,8,S}
    }
#endif
    return pixel_shuffle2n(ctx, cat);                    // {W,H,2,S}
}

// T1: ONE static RAFT iteration graph, run 5x by run_tracker (host swaps
// flow/hidden and recomputes the warp gather indices each iteration).
// Chain: warp gather -> warp_linear(194->64) -> patch_embed conv4s4 ->
// +pos rows -> 12 spatial blocks (eps 1e-6) interleaved with 6 cross-view
// blocks (eps 1e-5, per-patch attention over the frame axis) -> DPT-style
// decode -> refine_transform(96->64) = updated hidden -> flow_head(64->4)
// -> flow += update[:2]; convex upsample of 2*flow / update[2:] with the
// 0.25-scaled upsample_weight mask (always computed; only iter4 is read).
bool VGGTRuntime::Pi4Impl::build_graph_t1() {
    t1ictx = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
    if (!t1ictx) return false;
    in_eps4 = ggml_new_tensor_4d(t1ictx, GGML_TYPE_F32, 1, 1, 1, 1);
    ggml_set_input(in_eps4);
    t1_flow = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 2, Ntot);
    t1_hidden = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 64, Ntot);
    t1_feat = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 64, Ntot);
    t1_ref = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 64, Npix);
    t1_pos = ggml_new_tensor_3d(t1ictx, GGML_TYPE_F32, 384, Pt, 1);
    t1_zero64 = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 64, 1);
    t1_zero2 = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 2, 1);
    ggml_set_input(t1_flow); ggml_set_input(t1_hidden);
    ggml_set_input(t1_feat); ggml_set_input(t1_ref); ggml_set_input(t1_pos);
    ggml_set_input(t1_zero64); ggml_set_input(t1_zero2);
    for (int i = 0; i < 4; i++) {
        t1_widx[i] = ggml_new_tensor_1d(t1ictx, GGML_TYPE_I32, Ntot);
        t1_wwgt[i] = ggml_new_tensor_2d(t1ictx, GGML_TYPE_F32, 1, Ntot);
        ggml_set_input(t1_widx[i]); ggml_set_input(t1_wwgt[i]);
    }
    for (int k = 0; k < 9; k++) {
        t1_cidx[k] = ggml_new_tensor_1d(t1ictx, GGML_TYPE_I32, Ntot);
        ggml_set_input(t1_cidx[k]);
    }
    const size_t kN = 8192;
    t1ctx = ggml_init({ggml_tensor_overhead() * kN +
                           ggml_graph_overhead_custom(kN, false), nullptr, true});
    if (!t1ctx) return false;
    ggml_context* gc = t1ctx;
    // official FusionResidual: x + conv2(relu(conv1(relu(x)))) — the
    // residual base is the ORIGINAL x (pi3's rcu bases on relu(x), so it
    // cannot be reused here).
    auto fusion_rcu = [&](ggml_tensor* x, const std::string& p) {
        ggml_tensor* a = ggml_relu(gc, x);
        a = ggml_add(gc, conv_2d_f32(gc, w((p + ".conv1.weight").c_str()), a,
                                      1, 1, 1, 1),
                     bias4(gc, w((p + ".conv1.bias").c_str()), a->ne[2]));
        a = ggml_relu(gc, a);
        a = ggml_add(gc, conv_2d_f32(gc, w((p + ".conv2.weight").c_str()), a,
                                      1, 1, 1, 1),
                     bias4(gc, w((p + ".conv2.bias").c_str()), a->ne[2]));
        return ggml_add(gc, a, x);
    };
    auto fusion_block = [&](ggml_tensor* x, ggml_tensor* skip,
                            const std::string& p, int64_t tw, int64_t th) {
        if (skip) x = ggml_add(gc, x, fusion_rcu(skip, p + ".resConfUnit1"));
        x = fusion_rcu(x, p + ".resConfUnit2");
        x = ggml_interpolate(gc, x, tw, th, x->ne[2], x->ne[3],
                             GGML_SCALE_MODE_BILINEAR |
                                 GGML_SCALE_FLAG_ALIGN_CORNERS);
        return conv1x1_p(gc, x, p + ".out_conv");
    };
    // 1. bilinear warp gather (host indices; sentinel row = zero padding)
    ggml_tensor* aug = ggml_concat(gc, t1_feat, t1_zero64, 1);
    ggml_tensor* sampled = nullptr;
    for (int i = 0; i < 4; i++) {
        ggml_tensor* g = ggml_get_rows(gc, aug, t1_widx[i]);
        ggml_tensor* t = ggml_mul(gc, g, t1_wwgt[i]);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(g);
            t1_dbg.push_back(g);
            t1_dbg_names.push_back("p4_trk_gather" + std::to_string(i));
        }
#endif
        sampled = sampled ? ggml_add(gc, sampled, t) : t;
    }
    // 2. warp_linear(cat(ref, sampled, hidden, flow)) 194 -> 64
    ggml_tensor* ref_rep = ggml_repeat(gc, t1_ref,
        ggml_new_tensor_2d(gc, GGML_TYPE_F32, 64, Ntot));
    ggml_tensor* cat = ggml_concat(gc,
        ggml_concat(gc, ref_rep, sampled, 0),
        ggml_concat(gc, t1_hidden, t1_flow, 0), 0);      // {194, Ntot}
    ggml_tensor* proj = ggml_mul_mat(gc,
        ggml_reshape_2d(gc, w("trk.head.warp_linear.weight"), 194, 64), cat);
    proj = ggml_add(gc, proj,
        ggml_reshape_3d(gc, w("trk.head.warp_linear.bias"), 64, 1, 1));
    // 3. patch_embed conv4s4 -> tokens {384, Pt, S} + interpolated pos rows
    ggml_tensor* x = ggml_cont(gc, ggml_permute(gc,
        ggml_reshape_4d(gc, proj, 64, w2, h2, S), 2, 0, 1, 3));
    x = conv_2d_f32(gc, w("trk.head.refine_net.patch_embed.weight"), x,
                    4, 4, 0, 0);
    x = ggml_add(gc, x,
        bias4(gc, w("trk.head.refine_net.patch_embed.bias"), 384));
    x = ggml_cont(gc, ggml_permute(gc, x, 1, 2, 0, 3));  // {384,G,G,S}
    x = ggml_reshape_3d(gc, x, 384, Pt, S);
    x = ggml_add(gc, x, ggml_repeat(gc, t1_pos,
        ggml_new_tensor_3d(gc, GGML_TYPE_F32, 384, Pt, S)));
    // 4. 12 spatial blocks + 6 cross-view blocks (odd i; per-patch
    // attention over the frame axis: {384,Pt,S} -> {384,S,Pt})
    ggml_tensor* taps[4];
    const int G = h2 / 4;
    for (int i = 0; i < 12; i++) {
        x = block4(gc, x, "trk.head.refine_net.blks." + std::to_string(i),
                   384, 6, false, nullptr, nullptr, nullptr, nullptr,
                   nullptr, nullptr, Pt, S, nullptr, false, nullptr, 1e-6f);
        if (i % 2 == 1) {
            ggml_tensor* t = ggml_cont(gc, ggml_permute(gc, x, 0, 2, 1, 3));
            t = block4(gc, t,
                       "trk.head.tblk." + std::to_string(i / 2) +
                           ".self_attn_block",
                       384, 6, false, nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, S, Pt, nullptr, false, nullptr,
                       1e-5f);
            x = ggml_cont(gc, ggml_permute(gc, t, 0, 2, 1, 3));
        }
        if (i == 2 || i == 5 || i == 8 || i == 11)
            taps[i == 2 ? 0 : i == 5 ? 1 : i == 8 ? 2 : 3] = x;
    }
    // 5. TrackingPyramid decode: projects 1x1 -> resize -> layerN_rn
    // (conv3, NO bias) -> refinenet4..1 fusion chain -> output_conv1 ->
    // bilinear back to {w2,h2}
    ggml_tensor* pyr[4];
    const std::string dp = "trk.head.refine_net.dpt_head.";
    const std::string sc = "trk.head.dpt.";
    const int ch[4] = {48, 96, 192, 384};
    for (int j = 0; j < 4; j++) {
        ggml_tensor* f = ggml_cont(gc, ggml_permute(gc,
            ggml_reshape_4d(gc, taps[j], 384, G, G, S), 2, 0, 1, 3));
        f = conv1x1_p(gc, f, dp + "projects." + std::to_string(j));
        const std::string rl = dp + "resize_layers." + std::to_string(j);
        if (j == 0 || j == 1) {
            f = ggml_add(gc,
                ggml_conv_transpose_2d_p0(gc, w((rl + ".weight").c_str()), f,
                                          j == 0 ? 4 : 2),
                bias4(gc, w((rl + ".bias").c_str()), ch[j]));
        } else if (j == 3) {
            f = conv_2d_f32(gc, w((rl + ".weight").c_str()), f, 2, 2, 1, 1);
            f = ggml_add(gc, f, bias4(gc, w((rl + ".bias").c_str()), ch[j]));
        }
        pyr[j] = conv_2d_f32(gc,
            w((sc + "layer" + std::to_string(j + 1) + "_rn.weight").c_str()),
            f, 1, 1, 1, 1);                              // bias=False
    }
    ggml_tensor* f = fusion_block(pyr[3], nullptr, sc + "refinenet4", G, G);
    f = fusion_block(f, pyr[2], sc + "refinenet3", 2 * G, 2 * G);
    f = fusion_block(f, pyr[1], sc + "refinenet2", 4 * G, 4 * G);
    f = fusion_block(f, pyr[0], sc + "refinenet1", W, H);
    ggml_tensor* refined = conv_2d_f32(gc,
        w((sc + "output_conv1.weight").c_str()), f, 1, 1, 1, 1);
    refined = ggml_add(gc, refined,
        bias4(gc, w((sc + "output_conv1.bias").c_str()), 32));
    refined = ggml_interpolate(gc, refined, w2, h2, 32, S,
                               GGML_SCALE_MODE_BILINEAR |
                                   GGML_SCALE_FLAG_ALIGN_CORNERS);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(refined);
        t1_dbg.push_back(refined);
        t1_dbg_names.push_back("p4_trk_refined");
    }
#endif
    ggml_tensor* rf = ggml_cont(gc, ggml_permute(gc, refined, 1, 2, 0, 3));
    rf = ggml_reshape_2d(gc, rf, 32, Ntot);
    // 6. refine_transform(cat(refined, hidden)) 96 -> 64 = updated hidden
    ggml_tensor* upd = ggml_mul_mat(gc,
        ggml_reshape_2d(gc, w("trk.head.refine_transform.weight"), 96, 64),
        ggml_concat(gc, rf, t1_hidden, 0));
    upd = ggml_add(gc, upd,
        ggml_reshape_3d(gc, w("trk.head.refine_transform.bias"), 64, 1, 1));
    t1_hidden_new = upd;
    // 7. flow_head / upsample_weight: conv3 64->128 + relu + conv1x1
    // (official runs these in an explicit f32 island; the graph is f32)
    ggml_tensor* u = ggml_cont(gc, ggml_permute(gc,
        ggml_reshape_4d(gc, upd, 64, w2, h2, S), 2, 0, 1, 3));
    auto head_conv = [&](ggml_tensor* xin, const std::string& p) {
        ggml_tensor* a = conv_2d_f32(gc, w((p + ".0.weight").c_str()), xin,
                                      1, 1, 1, 1);
        a = ggml_relu(gc, ggml_add(gc, a,
            bias4(gc, w((p + ".0.bias").c_str()), 128)));
        return conv1x1_p(gc, a, p + ".2");
    };
    ggml_tensor* update = head_conv(u, "trk.head.flow_head");  // {w2,h2,4,S}
    update = ggml_cont(gc, ggml_permute(gc, update, 1, 2, 0, 3));
    update = ggml_reshape_2d(gc, update, 4, Ntot);
    t1_flow_new = ggml_add(gc, t1_flow,
        ggml_view_2d(gc, update, 2, Ntot, update->nb[1], 0));
    // 8. convex upsample (official iter4-only; computed every iteration
    // here — ~80 nodes vs the 12-block backbone, not worth a second graph)
    ggml_tensor* wgt = ggml_scale(gc, head_conv(u, "trk.head.upsample_weight"),
                                  0.25f);
    // update is {4,Ntot} INTERLEAVED (ne0=4 fastest): channels 2:3 start
    // at byte offset 2*sizeof(float), NOT 2*Ntot (that plane-first offset
    // landed on frame1's flow channels and ran past the buffer end)
    ggml_tensor* info = ggml_view_2d(gc, update, 2, Ntot, update->nb[1],
                                     2 * sizeof(float));
    cu_call_idx = 0;
    ggml_tensor* flow2 = ggml_scale(gc, t1_flow_new, 2.0f);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        ggml_set_output(flow2);
        t1_dbg.push_back(flow2);
        t1_dbg_names.push_back("p4_trk_flow2");          // {2,Ntot}
    }
#endif
    t1_up_flow = convex_upsample(gc, flow2, wgt);
    t1_up_info = convex_upsample(gc, info, wgt);
    ggml_set_output(t1_hidden_new); ggml_set_output(t1_flow_new);
    ggml_set_output(t1_up_flow); ggml_set_output(t1_up_info);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        auto dbg = [&](ggml_tensor* t, const char* name) {
            ggml_set_output(t);
            t1_dbg.push_back(t);
            t1_dbg_names.push_back(name);
        };
        dbg(sampled, "p4_trk_sampled");
        dbg(proj, "p4_trk_projected");
        dbg(update, "p4_trk_update");
        dbg(t1_up_flow, "p4_trk_upflow");   // {W,H,2,S} -> (S,2,H,W)
        dbg(t1_up_info, "p4_trk_upinfo");   // {W,H,2,S} -> (S,2,H,W)
        dbg(wgt, "p4_trk_upw");             // {w2,h2,36,S} -> (S,36,h2,w2)
        dbg(t1_flow_new, "p4_trk_flownew"); // {2,Ntot} interleaved
    }
#endif
    graph_t1 = ggml_new_graph_custom(gc, kN, false);
#ifdef MAPGGML_ENABLE_DUMP
    // debug nodes first => graph leafs => dedicated buffers (see the
    // graph_mm comment: post-hoc expansion is a no-op)
    if (MAP_DUMP_ACTIVE())
        for (ggml_tensor* t : t1_dbg)
            ggml_build_forward_expand(graph_t1, t);
#endif
    ggml_build_forward_expand(graph_t1, t1_hidden_new);
    ggml_build_forward_expand(graph_t1, t1_flow_new);
    ggml_build_forward_expand(graph_t1, t1_up_flow);
    ggml_build_forward_expand(graph_t1, t1_up_info);
    t1alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    t1ibuf = ggml_backend_alloc_ctx_tensors(t1ictx, be.handle);
    if (!t1ibuf) return false;
    // static uploads (feat/ref are refreshed per run by run_tracker)
    std::vector<float> z64(64, 0.0f), z2(2, 0.0f);
    ggml_backend_tensor_set(t1_zero64, z64.data(), 0, z64.size() * 4);
    ggml_backend_tensor_set(t1_zero2, z2.data(), 0, z2.size() * 4);
    float epsv1 = 1e-5f;
    ggml_backend_tensor_set(in_eps4, &epsv1, 0, sizeof(float));
    for (int k = 0; k < 9; k++)
        ggml_backend_tensor_set(t1_cidx[k], cidx[k].data(), 0,
                                (size_t)Ntot * sizeof(int32_t));
    ggml_backend_tensor_set(t1_pos, pos_rows.data(), 0, pos_rows.size() * 4);
    if (!ggml_gallocr_alloc_graph(t1alloc, graph_t1)) {
        log_error("pi4: tracking graph T1 allocation failed");
        return false;
    }
    log_info("pi4: tracking graph T1 built (%d nodes)",
             ggml_graph_n_nodes(graph_t1));
    return true;
}

// Drive the 5-iteration RAFT loop and assemble the official track output
// contract: tracks {S,H,W,2} full-res pixel coords relative to the QUERY
// frame, visibility / track_conf {S,H,W} sigmoid probabilities.
bool VGGTRuntime::Pi4Impl::run_tracker(VGGTOutputs& out) {
    if (S < 2) {
        log_error("pi4: tracking requires at least 2 views");
        return false;
    }
#ifdef MAPGGML_ENABLE_DUMP
    auto p4_dump = [&](const void* data, size_t nbytes,
                       const std::string& name) {
        FILE* fp = fopen((std::string(MAP_DUMP_DIR()) + "/" + name + ".bin").c_str(),
                         "wb");
        if (fp) { fwrite(data, 1, nbytes, fp); fclose(fp); }
    };
#endif
    // T0: static features from the motion tokens
    ggml_backend_tensor_set(t0_mtok, out.motion_tokens.data(), 0,
                            (size_t)C * P * S * sizeof(float));
    std::vector<int32_t> order(S);
    for (int s = 0; s < S; s++) order[s] = (s + opts.query_frame) % S;
    ggml_backend_tensor_set(t0_order, order.data(), 0, S * sizeof(int32_t));
        ggml_backend_graph_compute(be.handle, graph_t0);
        trk_feat.resize((size_t)64 * Ntot);
    trk_ref.resize((size_t)64 * Npix);
    trk_hidden.resize((size_t)64 * Ntot);
    ggml_backend_tensor_get(t0_feat, trk_feat.data(), 0, trk_feat.size() * 4);
    ggml_backend_tensor_get(t0_ref, trk_ref.data(), 0, trk_ref.size() * 4);
    ggml_backend_tensor_get(t0_hidden0, trk_hidden.data(), 0,
                            trk_hidden.size() * 4);
    ggml_backend_tensor_set(t1_feat, trk_feat.data(), 0, trk_feat.size() * 4);
    ggml_backend_tensor_set(t1_ref, trk_ref.data(), 0, trk_ref.size() * 4);
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE()) {
        p4_dump(trk_feat.data(), trk_feat.size() * 4, "p4_trk_feat_rot");
        p4_dump(trk_hidden.data(), trk_hidden.size() * 4, "p4_trk_hidden0");
        // T0 graph nodes are valid only NOW (after the T0 compute)
        for (size_t i = 0; i < t0_dbg.size(); i++) {
            std::vector<float> tmp(ggml_nelements(t0_dbg[i]));
            ggml_backend_tensor_get(t0_dbg[i], tmp.data(), 0, tmp.size() * 4);
            p4_dump(tmp.data(), tmp.size() * 4, t0_dbg_names[i]);
        }
    }
#endif
    trk_flow.assign((size_t)2 * Ntot, 0.0f);
    for (int it = 0; it < 5; it++) {
        fill_warp_indices();
        ggml_backend_tensor_set(t1_flow, trk_flow.data(), 0,
                                trk_flow.size() * 4);
        ggml_backend_tensor_set(t1_hidden, trk_hidden.data(), 0,
                                trk_hidden.size() * 4);
        for (int i = 0; i < 4; i++) {
            ggml_backend_tensor_set(t1_widx[i], widx[i].data(), 0,
                                    (size_t)Ntot * sizeof(int32_t));
            ggml_backend_tensor_set(t1_wwgt[i], wwgt[i].data(), 0,
                                    (size_t)Ntot * 4);
        }
                ggml_backend_graph_compute(be.handle, graph_t1);
                ggml_backend_tensor_get(t1_flow_new, trk_flow.data(), 0,
                                trk_flow.size() * 4);
        ggml_backend_tensor_get(t1_hidden_new, trk_hidden.data(), 0,
                                trk_hidden.size() * 4);
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            p4_dump(trk_flow.data(), trk_flow.size() * 4,
                    "p4_trk_iter" + std::to_string(it) + "_flow");
            for (int i = 0; i < 4; i++) {
                p4_dump(widx[i].data(), widx[i].size() * 4,
                        "p4_trk_iter" + std::to_string(it) + "_widx" +
                            std::to_string(i));
                p4_dump(wwgt[i].data(), wwgt[i].size() * 4,
                        "p4_trk_iter" + std::to_string(it) + "_wwgt" +
                            std::to_string(i));
            }
            // T1 graph nodes: valid after THIS iteration's compute; the
            // scratch buffers are reused across iterations, so flush now
            for (size_t i = 0; i < t1_dbg.size(); i++) {
                std::vector<float> tmp(ggml_nelements(t1_dbg[i]));
                ggml_backend_tensor_get(t1_dbg[i], tmp.data(), 0,
                                        tmp.size() * 4);
                p4_dump(tmp.data(), tmp.size() * 4,
                        t1_dbg_names[i] + "_iter" + std::to_string(it));
            }
        }
#endif
    }
    std::vector<float> uf((size_t)W * H * 2 * S), ui((size_t)W * H * 2 * S);
    ggml_backend_tensor_get(t1_up_flow, uf.data(), 0, uf.size() * 4);
    ggml_backend_tensor_get(t1_up_info, ui.data(), 0, ui.size() * 4);
    // official assembly: up_flow -= up_flow[rotated frame0 (= query frame
    // q)], += coordinate grid; restore = argsort(order) -> src=(s-q+S)%S.
    const int q = opts.query_frame;
    const size_t plane = (size_t)W * H;
    out.tracks.resize((size_t)S * plane * 2);
    out.visibility.resize((size_t)S * plane);
    out.track_conf.resize((size_t)S * plane);
    for (int s = 0; s < S; s++) {
        const int src = (s - q + S) % S;
        const size_t base = (size_t)src * 2 * plane;
        const size_t qbase = (size_t)q * 2 * plane;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const size_t p = (size_t)y * W + x;
                for (int c = 0; c < 2; c++)
                    out.tracks[((size_t)s * plane + p) * 2 + c] =
                        uf[base + c * plane + p] - uf[qbase + c * plane + p] +
                        (float)(c == 0 ? x : y);
                // official return order: information[:, :, 0] = visibility,
                // information[:, :, 1] = track_confidence (tracking.py L364;
                // update channels 2/3 feed the info field in that order)
                out.visibility[(size_t)s * plane + p] =
                    1.0f / (1.0f + std::exp(-ui[base + p]));
                out.track_conf[(size_t)s * plane + p] =
                    1.0f / (1.0f + std::exp(-ui[base + plane + p]));
            }
    }
    return true;
}

// ---- motion mask (p2s7) ----
// Static index tables for the Hiera window partition/unpartition and the
// bicubic-interpolated pos_embed. The encoder input is ALWAYS 1024x1024
// (official resize), so every grid/window shape is a compile-time constant
// of the resolution — no dynamic connectivity anywhere in this head.
void VGGTRuntime::Pi4Impl::build_mm_static_tables() {
    // partition rows: t' = ((wy*nwx + wx)*win + iy)*win + ix over the
    // PADDED grid; value = source pixel y*H+x, or the sentinel N (= zero
    // row) for padding slots. unpartition rows: output pixel (y,x) of the
    // CROPPED Ho x Ho grid -> window-token row at window' (win/2 if the
    // block downsamples, else win).
    auto part = [&](int Hg, int win, std::vector<int32_t>& out) {
        // floor-mod pad: C++ `-Hg % win` keeps the sign (-64%14=-8 -> pH=56
        // instead of 70, silently shrinking the window grid at blk4+)
        const int pH = Hg + (win - Hg % win) % win, nw = pH / win;
        out.resize((size_t)nw * nw * win * win);
        for (int wy = 0; wy < nw; wy++)
            for (int wx = 0; wx < nw; wx++)
                for (int iy = 0; iy < win; iy++)
                    for (int ix = 0; ix < win; ix++) {
                        const int y = wy * win + iy, x = wx * win + ix;
                        out[((size_t)(wy * nw + wx) * win + iy) * win + ix] =
                            (y < Hg && x < Hg) ? y * Hg + x : Hg * Hg;
                    }
    };
    auto unpart = [&](int Ho, int win, std::vector<int32_t>& out) {
        const int pH = Ho + (win - Ho % win) % win, nw = pH / win;
        out.resize((size_t)Ho * Ho);
        for (int y = 0; y < Ho; y++)
            for (int x = 0; x < Ho; x++)
                out[(size_t)y * Ho + x] =
                    ((y / win) * nw + x / win) * win * win +
                    (y % win) * win + (x % win);
    };
    part(256, 8, mm_pidx[0]);   // blocks 0,1
    part(128, 4, mm_pidx[1]);   // blocks 2,3
    part(64, 14, mm_pidx[2]);   // blocks 4..14 (pad 70)
    part(32, 7, mm_pidx[3]);    // block 15 (pad 35)
    unpart(256, 8, mm_uidx[0]); // block 0
    unpart(128, 4, mm_uidx[1]); // block 1 (ds, win'=4) + block 2
    unpart(64, 2, mm_uidx[2]);  // block 3 (ds, win'=2)
    unpart(64, 14, mm_uidx[3]); // blocks 4..13 (crop 70->64)
    unpart(32, 7, mm_uidx[4]);  // block 14 (ds, win'=7) + block 15
    // pos_embed: bicubic 7x7 -> 256x256 (align_corners=False, Keys A=-0.75,
    // border-clamped — same kernel as the tracker pos rows, verified vs
    // F.interpolate) + pos_embed_window tiled every 8 pixels. Stored in
    // the spatial conv layout {256,256,96,1} (flat = x + 256*(y + 256*c)).
    const HostTensor& pe = m->tensors.at("mmask.encoder.pos_embed");
    const HostTensor& pw = m->tensors.at("mmask.encoder.pos_embed_window");
    auto rd = [&](const HostTensor& t, size_t i) {
        if (t.type == GGML_TYPE_F32) {
            float v; std::memcpy(&v, t.data.data() + i * 4, 4); return v;
        }
        ggml_fp16_t h; std::memcpy(&h, t.data.data() + i * 2, 2);
        return ggml_fp16_to_fp32(h);
    };
    mm_pos_rows.resize((size_t)256 * 256 * 96);
    for (int y = 0; y < 256; y++) {
        const float sy = (y + 0.5f) * 7.0f / 256.0f - 0.5f;
        const int y0 = (int)std::floor(sy);
        float wy[4]; int yi[4];
        for (int j = -1; j <= 2; j++) {
            wy[j + 1] = cubic_w_nonaa(sy - (y0 + j));
            yi[j + 1] = std::min(6, std::max(0, y0 + j));
        }
        for (int x = 0; x < 256; x++) {
            const float sx = (x + 0.5f) * 7.0f / 256.0f - 0.5f;
            const int x0 = (int)std::floor(sx);
            float wx[4]; int xi[4];
            for (int i = -1; i <= 2; i++) {
                wx[i + 1] = cubic_w_nonaa(sx - (x0 + i));
                xi[i + 1] = std::min(6, std::max(0, x0 + i));
            }
            for (int c = 0; c < 96; c++) {
                float v = 0.0f;
                for (int j = 0; j < 4; j++)
                    for (int i = 0; i < 4; i++)
                        v += wy[j] * wx[i] *
                             rd(pe, (size_t)c * 49 + yi[j] * 7 + xi[i]);
                v += rd(pw, (size_t)c * 64 + (y % 8) * 8 + (x % 8));
                mm_pos_rows[(size_t)x + 256 * (y + 256 * c)] = v;
            }
        }
    }
}

// One Hiera block on spatial features x {W,H,C,1} (square grids only —
// the 1024 encoder input makes every stage square). Window attention runs
// with the window count as the flash-attn batch axis; downsample blocks
// max-pool the QUERY 2x2 per window (K/V stay full-window) and the
// shortcut is pool(proj(norm1(x))). eps=1e-6 everywhere in the encoder.
ggml_tensor* VGGTRuntime::Pi4Impl::hiera_block(
        ggml_context* ctx, ggml_tensor* x, int idx, int dim, int odim,
        int nheads, int win, bool ds, ggml_tensor* pidx, ggml_tensor* uidx,
        int Ho) {
    const int Hb = (int)x->ne[1], Wb = (int)x->ne[0];
    const std::string p = "mmask.encoder.blocks." + std::to_string(idx);
    auto dbg = [&](ggml_tensor* t, const std::string& nm) {
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(t);
            mm_dbg.push_back(t);
            mm_dbg_names.push_back(nm);
        }
#else
        (void)t; (void)nm;
#endif
    };
    // channel-last tokens {C,N,1}: LN normalizes over ne0 = channels
    ggml_tensor* xt = ggml_reshape_3d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)), dim, Hb * Wb, 1);
    ggml_tensor* h = ln(ctx, xt, w((p + ".norm1.weight").c_str()),
                        w((p + ".norm1.bias").c_str()), 1e-6f);
    ggml_tensor* sc = x;
    if (ds) {
        ggml_tensor* pr = lin(ctx, h, w((p + ".proj.weight").c_str()),
                              w((p + ".proj.bias").c_str()));
        pr = ggml_reshape_3d(ctx, pr, odim, Wb, Hb);   // flat c + odim*(x+Wb*y)
        pr = ggml_cont(ctx, ggml_permute(ctx, pr, 2, 0, 1, 3));  // {Wb,Hb,odim,1}
        sc = ggml_pool_2d(ctx, pr, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
    }
    ggml_tensor* part;
    int T, nwin;
    if (win) {
        T = win * win;
        nwin = (int)(pidx->ne[0] / T);
        ggml_tensor* aug = ggml_concat(ctx,
            ggml_reshape_2d(ctx, h, dim, Hb * Wb),
            ggml_view_2d(ctx, mm_zero, dim, 1, mm_zero->nb[1], 0), 1);
        part = ggml_reshape_3d(ctx, ggml_get_rows(ctx, aug, pidx),
                               dim, T, nwin);
    } else {
        T = Hb * Wb; nwin = 1; part = h;
    }
    const int dh = odim / nheads;
    auto qkv = [&](const char* nm) {
        return lin(ctx, part, w((p + ".attn." + nm + ".weight").c_str()),
                   w((p + ".attn." + nm + ".bias").c_str()));
    };
    ggml_tensor* q = qkv("q"), * k = qkv("k"), * v = qkv("v");
    int Tq = T;
    if (ds) {
        // q {odim,T,nwin} is channel-fastest; pool needs spatial layout
        q = ggml_reshape_4d(ctx, q, odim, win, win, nwin);
        q = ggml_cont(ctx, ggml_permute(ctx, q, 2, 0, 1, 3));  // {win,win,odim,nwin}
        q = ggml_pool_2d(ctx, q, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
        Tq = (win / 2) * (win / 2);
        q = ggml_reshape_3d(ctx, q, Tq, odim, nwin);   // spatial-fastest pool out
        q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 0, 2, 3));  // {odim,Tq,nwin}
    }
    auto heads4 = [&](ggml_tensor* t, int Tt) {
        t = ggml_reshape_4d(ctx, t, dh, nheads, Tt, nwin);
        return ggml_cont(ctx, ggml_permute(ctx, t, 0, 2, 1, 3));
    };
    ggml_tensor* o = attention_out(ctx, heads4(q, Tq), heads4(k, T),
                                   heads4(v, T),
                                   1.0f / std::sqrt((float)dh), f32_attn());
    // FA result ne is ALREADY {dh, nh, Tq, nwin} (ggml returns it
    // "permuted", see the backbone attention comment) — the head merge
    // is a plain reshape; an extra permute here scrambles nh>1 blocks
    o = ggml_reshape_3d(ctx, o, odim, Tq, nwin);
    o = lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
            w((p + ".attn.proj.bias").c_str()));
    ggml_tensor* y;
    if (win) {
        ggml_tensor* of = ggml_reshape_2d(ctx, o, odim, Tq * nwin);
        // get_rows out {odim,Ho*Ho} is channel-fastest — reaching the
        // spatial {Ho,Ho,odim,1} needs permute+cont, NOT a bare reshape
        // (the reshape kept c-fastest bytes under spatial metadata and
        // scrambled every downstream block; same class as the tracker
        // acc-reshape bug)
        y = ggml_reshape_3d(ctx, ggml_get_rows(ctx, of, uidx), odim, Ho, Ho);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));  // {Ho,Ho,odim,1}
    } else {
        y = ggml_reshape_3d(ctx, o, odim, Wb, Hb);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));  // {Wb,Hb,odim,1}
    }
    y = ggml_add(ctx, sc, y);
    ggml_tensor* yt = ggml_reshape_3d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)), odim, Ho * Ho, 1);
    ggml_tensor* f = ln(ctx, yt, w((p + ".norm2.weight").c_str()),
                        w((p + ".norm2.bias").c_str()), 1e-6f);
    f = lin(ctx, f, w((p + ".mlp.layers.0.weight").c_str()),
            w((p + ".mlp.layers.0.bias").c_str()));
    f = ggml_gelu(ctx, f);
    f = lin(ctx, f, w((p + ".mlp.layers.1.weight").c_str()),
            w((p + ".mlp.layers.1.bias").c_str()));
    // mlp out {odim,Ho*Ho,1} channel-fastest -> spatial via permute+cont
    f = ggml_reshape_3d(ctx, f, odim, Ho, Ho);
    f = ggml_cont(ctx, ggml_permute(ctx, f, 2, 0, 1, 3));  // {Ho,Ho,odim,1}
    y = ggml_add(ctx, y, f);
    dbg(y, "p4_mm_blk" + std::to_string(idx));   // {Ho,Ho,odim,1}
    return y;
}

bool VGGTRuntime::Pi4Impl::build_graph_mm() {
    mmictx = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
    if (!mmictx) return false;
    mm_img = ggml_new_tensor_4d(mmictx, GGML_TYPE_F32, 1024, 1024, 3, 1);
    mm_mtok = ggml_new_tensor_3d(mmictx, GGML_TYPE_F32, C, P, 1);
    mm_pos = ggml_new_tensor_4d(mmictx, GGML_TYPE_F32, 256, 256, 96, 1);
    // sentinel zero row must cover the widest block dim (768 at stage 3);
    // each block views its first `dim` columns (a {384,1} buffer tripped
    // the view bounds assert at blk15)
    mm_zero = ggml_new_tensor_2d(mmictx, GGML_TYPE_F32, 768, 1);
    ggml_tensor* ptab[4] = {mm_pa, mm_pb, mm_pc, mm_pd};
    ggml_tensor* utab[5] = {mm_ua0, mm_ua, mm_ub, mm_uc, mm_ud};
    for (int i = 0; i < 4; i++) {
        ptab[i] = ggml_new_tensor_1d(mmictx, GGML_TYPE_I32, mm_pidx[i].size());
        ggml_set_input(ptab[i]);
    }
    for (int i = 0; i < 5; i++) {
        utab[i] = ggml_new_tensor_1d(mmictx, GGML_TYPE_I32, mm_uidx[i].size());
        ggml_set_input(utab[i]);
    }
    mm_pa = ptab[0]; mm_pb = ptab[1]; mm_pc = ptab[2]; mm_pd = ptab[3];
    mm_ua0 = utab[0]; mm_ua = utab[1]; mm_ub = utab[2];
    mm_uc = utab[3]; mm_ud = utab[4];
    ggml_set_input(mm_img); ggml_set_input(mm_mtok);
    ggml_set_input(mm_pos); ggml_set_input(mm_zero);

    mmctx = ggml_init({ggml_tensor_overhead() * 2048, nullptr, true});
    if (!mmctx) return false;
    ggml_context* ctx = mmctx;
    auto dbg = [&](ggml_tensor* t, const char* nm) {
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(t);
            mm_dbg.push_back(t);
            mm_dbg_names.push_back(nm);
        }
#else
        (void)t; (void)nm;
#endif
    };
    // patch embed conv7 s4 p3 + static pos (bicubic + window tile)
    ggml_tensor* x = conv_2d_f32(ctx, w("mmask.encoder.patch_embed.weight"),
                                 mm_img, 4, 4, 3, 3);
    x = ggml_add(ctx, x, bias4(ctx, w("mmask.encoder.patch_embed.bias"), 96));
    x = ggml_add(ctx, x, mm_pos);                  // {256,256,96,1}
    dbg(x, "p4_mm_x0");
    // 16 Hiera blocks; window = (8,4,14,7)[stage] picked BEFORE the stage
    // increment, so block 14 still uses win 14 (its ds output unpartitions
    // at win 7). Globals at 7/10/13; downsamples at 1/3/14.
    ggml_tensor* pyr[4] = {};
    int dim = 96, nheads = 1, Hg = 256;
    for (int i = 0; i < 16; i++) {
        int win = i <= 1 ? 8 : i <= 3 ? 4 : i <= 14 ? 14 : 7;
        if (i == 7 || i == 10 || i == 13) win = 0;
        const bool ds = i == 1 || i == 3 || i == 14;
        const int odim = ds ? dim * 2 : dim;
        if (ds) nheads *= 2;
        ggml_tensor* pidx = i <= 1 ? mm_pa : i <= 3 ? mm_pb
                          : i <= 14 ? mm_pc : mm_pd;
        ggml_tensor* uidx = i == 0 ? mm_ua0 : (i == 1 || i == 2) ? mm_ua
                          : i == 3 ? mm_ub : i <= 13 ? mm_uc : mm_ud;
        const int Ho = ds ? Hg / 2 : Hg;
        x = hiera_block(ctx, x, i, dim, odim, nheads, win, ds, pidx, uidx, Ho);
        if (i == 0) pyr[0] = x;        // {256,256,96}
        if (i == 2) pyr[1] = x;        // {128,128,192}
        if (i == 13) pyr[2] = x;       // {64,64,384}
        if (i == 15) pyr[3] = x;       // {32,32,768}
        dim = odim; Hg = Ho;
    }
    // FPN: lateral 1x1 to 256ch; official merges top-down ONLY at index 2
    // (index 3 has previous=None), middle/fine are pure laterals
    ggml_tensor* fpn[4] = {};
    ggml_tensor* prev = nullptr;
    for (int i = 3; i >= 0; i--) {
        ggml_tensor* lat = conv1x1_p(ctx, pyr[i],
            "mmask.encoder.fpn." + std::to_string(3 - i));
        if (prev && i == 2) {
            prev = ggml_interpolate(ctx, prev, lat->ne[0], lat->ne[1],
                                    lat->ne[2], 1, GGML_SCALE_MODE_NEAREST);
            lat = ggml_add(ctx, lat, prev);
        }
        fpn[i] = lat; prev = lat;
    }
    ggml_tensor* fine = fpn[0];     // {256,256,256,1}
    ggml_tensor* middle = fpn[1];   // {128,128,256,1}
    ggml_tensor* coarse = fpn[2];   // {64,64,256,1}
    dbg(fine, "p4_mm_fine"); dbg(middle, "p4_mm_middle");
    dbg(coarse, "p4_mm_coarse");
    // motion projection: LN(1024, eps 1e-5 torch default) + Linear -> 256,
    // token grid {Wp,Hp} bilinear-upsampled to the coarse FPN size
    ggml_tensor* mt = ln(ctx, mm_mtok,
        w("mmask.motion_projection.0.weight"),
        w("mmask.motion_projection.0.bias"), 1e-5f);
    mt = lin(ctx, mt, w("mmask.motion_projection.1.weight"),
             w("mmask.motion_projection.1.bias"));      // {256,P,1}
    dbg(mt, "p4_mm_mproj");
    // {256,P,1} channel-fastest -> spatial {Wp,Hp,256,1} via permute+cont
    mt = ggml_reshape_3d(ctx, mt, 256, Wp, Hp);
    mt = ggml_cont(ctx, ggml_permute(ctx, mt, 2, 0, 1, 3));
    mt = ggml_interpolate(ctx, mt, coarse->ne[0], coarse->ne[1], 256, 1,
                          GGML_SCALE_MODE_BILINEAR);
    ggml_tensor* feat = conv1x1_p(ctx,
        ggml_concat(ctx, mt, coarse, 2), "mmask.fusion");
    dbg(feat, "p4_mm_fusion");
    // residual: GN(32,256,eps 1e-5)+affine -> GELU -> conv3x3, twice, +x
    auto gnc = [&](ggml_tensor* a, const char* gn, const char* cv) {
        a = ggml_group_norm(ctx, a, 32, 1e-5f);
        a = ggml_mul(ctx, a, ggml_reshape_4d(ctx,
            w((std::string(gn) + ".weight").c_str()), 1, 1, 256, 1));
        a = ggml_add(ctx, a, bias4(ctx,
            w((std::string(gn) + ".bias").c_str()), 256));
        a = ggml_gelu(ctx, a);
        a = conv_2d_f32(ctx, w((std::string(cv) + ".weight").c_str()),
                        a, 1, 1, 1, 1);
        return ggml_add(ctx, a, bias4(ctx,
            w((std::string(cv) + ".bias").c_str()), 256));
    };
    ggml_tensor* r = gnc(feat, "mmask.residual.0", "mmask.residual.2");
    r = gnc(r, "mmask.residual.3", "mmask.residual.5");
    dbg(r, "p4_mm_res");
    feat = ggml_add(ctx, feat, r);
    // upscaling (official order, motion.py L233-240): the skip add comes
    // BEFORE the norm/activation — ConvT0+b + conv_s1(middle) ->
    // ChannelLN(64,1e-6) -> GELU -> ConvT3+b + conv_s0(fine) -> GELU
    feat = ggml_add(ctx, ggml_conv_transpose_2d_p0(ctx,
        w("mmask.output_upscaling.0.weight"), feat, 2),
        bias4(ctx, w("mmask.output_upscaling.0.bias"), 64));
    dbg(feat, "p4_mm_up0");
    ggml_tensor* s1 = conv1x1_p(ctx, middle, "mmask.conv_s1");
    dbg(s1, "p4_mm_s1");
    feat = ggml_add(ctx, feat, s1);
    const int64_t u1 = feat->ne[0];
    feat = ggml_reshape_3d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, feat, 1, 2, 0, 3)), 64, u1 * u1, 1);
    feat = ln(ctx, feat, w("mmask.output_upscaling.1.weight"),
              w("mmask.output_upscaling.1.bias"), 1e-6f);
    // {64,u1*u1,1} channel-fastest -> spatial via permute+cont
    feat = ggml_reshape_3d(ctx, feat, 64, u1, u1);
    feat = ggml_cont(ctx, ggml_permute(ctx, feat, 2, 0, 1, 3));  // {u1,u1,64,1}
    dbg(feat, "p4_mm_up1");
    feat = ggml_gelu(ctx, feat);
    feat = ggml_add(ctx, ggml_conv_transpose_2d_p0(ctx,
        w("mmask.output_upscaling.3.weight"), feat, 2),
        bias4(ctx, w("mmask.output_upscaling.3.bias"), 32));
    dbg(feat, "p4_mm_up3");
    ggml_tensor* s0 = conv1x1_p(ctx, fine, "mmask.conv_s0");
    dbg(s0, "p4_mm_s0");
    feat = ggml_add(ctx, feat, s0);
    feat = ggml_gelu(ctx, feat);
    ggml_tensor* logits = conv1x1_p(ctx, feat, "mmask.output");
    dbg(logits, "p4_mm_logits");                   // {256,256,1,1}
    // official: bilinear align_corners=False to the ORIGINAL (H,W); the
    // upsample-only resize makes antialias=True == plain bilinear
    mm_out = ggml_interpolate(ctx, logits, W, H, 1, 1,
                              GGML_SCALE_MODE_BILINEAR);
    ggml_set_output(mm_out);
    graph_mm = ggml_new_graph_custom(ctx, 2048, false);
#ifdef MAPGGML_ENABLE_DUMP
    // expand the debug nodes FIRST so they enter the graph as LEAFS
    // (gallocr gives leafs dedicated buffers; mid-chain intermediates
    // share scratch that later blocks overwrite — the 16-block single
    // compute clobbered the early dumps into a phantom "unpartition
    // bug"; expanding them after mm_out is a no-op, visit_parents
    // short-circuits on already-visited nodes; pitfall #8 variant)
    if (MAP_DUMP_ACTIVE())
        for (ggml_tensor* t : mm_dbg)
            ggml_build_forward_expand(graph_mm, t);
#endif
    ggml_build_forward_expand(graph_mm, mm_out);
    mmalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
    mmibuf = ggml_backend_alloc_ctx_tensors(mmictx, be.handle);
    if (!mmibuf) return false;
    std::vector<float> z768(768, 0.0f);
    ggml_backend_tensor_set(mm_zero, z768.data(), 0, z768.size() * 4);
    ggml_backend_tensor_set(mm_pos, mm_pos_rows.data(), 0,
                            mm_pos_rows.size() * 4);
    for (int i = 0; i < 4; i++)
        ggml_backend_tensor_set(ptab[i], mm_pidx[i].data(), 0,
                                mm_pidx[i].size() * sizeof(int32_t));
    for (int i = 0; i < 5; i++)
        ggml_backend_tensor_set(utab[i], mm_uidx[i].data(), 0,
                                mm_uidx[i].size() * sizeof(int32_t));
    if (!ggml_gallocr_alloc_graph(mmalloc, graph_mm)) {
        log_error("pi4: motion-mask graph allocation failed");
        return false;
    }
    log_info("pi4: motion-mask graph built (%d nodes)",
             ggml_graph_n_nodes(graph_mm));
    return true;
}

// Per-frame driver: host bilinear resize to 1024 (upsample only — the
// official antialias flag is a no-op for scale>=1), upload, compute, read
// the logits back and sigmoid into the prediction contract; then the
// official lift_tracks as pure host post-processing (bilinear-sample the
// METRIC world points at the track coords; NaN outside the frame).
bool VGGTRuntime::Pi4Impl::run_mmask(const float* imgs, VGGTOutputs& out) {
    if (H > 1024 || W > 1024) {
        log_error("pi4: motion mask needs H,W <= 1024 (antialias downsample "
                  "not ported); got %dx%d", H, W);
        return false;
    }
#ifdef MAPGGML_ENABLE_DUMP
    auto p4_dump = [&](const void* data, size_t nbytes,
                       const std::string& name) {
        FILE* fp = fopen((std::string(MAP_DUMP_DIR()) + "/" + name + ".bin").c_str(),
                         "wb");
        if (fp) { fwrite(data, 1, nbytes, fp); fclose(fp); }
    };
#endif
    const int R = 1024;
    const float mean[3] = {m->meta.img_mean[0], m->meta.img_mean[1],
                           m->meta.img_mean[2]};
    const float dev[3] = {m->meta.img_std[0], m->meta.img_std[1],
                          m->meta.img_std[2]};
    std::vector<float> rgb((size_t)R * R * 3);
    std::vector<float> logits((size_t)W * H);
    out.dynamic_mask.resize((size_t)S * H * W);
    for (int s = 0; s < S; s++) {
        // imgs {W,H,3,S}: flat = x + W*(y + H*(c + 3*s)); official clamps
        // the un-normalized rgb to [0,1] before the resize
        for (int c = 0; c < 3; c++) {
            const float* src = imgs + ((size_t)c * H * W + (size_t)s * 3 * H * W);
            for (int y = 0; y < R; y++) {
                const float sy = (y + 0.5f) * H / R - 0.5f;
                int y0 = (int)std::floor(sy);
                const float fy = sy - y0;
                y0 = std::min(H - 1, std::max(0, y0));
                const int y1 = std::min(H - 1, y0 + 1);
                for (int x = 0; x < R; x++) {
                    const float sx = (x + 0.5f) * W / R - 0.5f;
                    int x0 = (int)std::floor(sx);
                    const float fx = sx - x0;
                    x0 = std::min(W - 1, std::max(0, x0));
                    const int x1 = std::min(W - 1, x0 + 1);
                    auto cl = [&](int yy, int xx) {
                        return std::min(1.0f, std::max(0.0f,
                            src[(size_t)yy * W + xx]));
                    };
                    const float v = (1 - fy) * ((1 - fx) * cl(y0, x0) +
                                                fx * cl(y0, x1)) +
                                    fy * ((1 - fx) * cl(y1, x0) +
                                          fx * cl(y1, x1));
                    rgb[(size_t)x + R * (y + R * c)] = (v - mean[c]) / dev[c];
                }
            }
        }
        ggml_backend_tensor_set(mm_img, rgb.data(), 0, rgb.size() * 4);
        ggml_backend_tensor_set(mm_mtok,
            out.motion_tokens.data() + (size_t)s * C * P, 0,
            (size_t)C * P * 4);
        ggml_backend_graph_compute(be.handle, graph_mm);
        ggml_backend_tensor_get(mm_out, logits.data(), 0, logits.size() * 4);
        for (size_t p = 0; p < logits.size(); p++)
            out.dynamic_mask[(size_t)s * H * W + p] =
                1.0f / (1.0f + std::exp(-logits[p]));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            p4_dump(rgb.data(), rgb.size() * 4,
                    "p4_mm_rgb1024_f" + std::to_string(s));
            for (size_t i = 0; i < mm_dbg.size(); i++) {
                std::vector<float> tmp(ggml_nelements(mm_dbg[i]));
                ggml_backend_tensor_get(mm_dbg[i], tmp.data(), 0,
                                        tmp.size() * 4);
                p4_dump(tmp.data(), tmp.size() * 4,
                        mm_dbg_names[i] + "_f" + std::to_string(s));
            }
        }
#endif
    }
    // lift_tracks: grid_sample(local_points, (tracks+0.5)*2/size-1, False)
    // unnormalizes to src = tracks EXACTLY; world = (R@p + t)*scale is the
    // already-assembled metric world_points (bilinear is linear, so
    // sampling metric points == scaling sampled native points).
    out.tracks_3d.assign((size_t)S * H * W * 3,
                         std::numeric_limits<float>::quiet_NaN());
    const size_t plane = (size_t)H * W;
    for (int s = 0; s < S; s++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const size_t p = (size_t)y * W + x;
                const float tx = out.tracks[((size_t)s * plane + p) * 2];
                const float ty = out.tracks[((size_t)s * plane + p) * 2 + 1];
                if (tx < 0 || tx > W - 1 || ty < 0 || ty > H - 1) continue;
                int x0 = (int)std::floor(tx), y0 = (int)std::floor(ty);
                const float fx = tx - x0, fy = ty - y0;
                x0 = std::min(W - 1, std::max(0, x0));
                y0 = std::min(H - 1, std::max(0, y0));
                const int x1 = std::min(W - 1, x0 + 1);
                const int y1 = std::min(H - 1, y0 + 1);
                const float* wp = out.world_points.data() + (size_t)s * plane * 3;
                for (int c = 0; c < 3; c++) {
                    const float v =
                        (1 - fy) * ((1 - fx) * wp[((size_t)y0 * W + x0) * 3 + c] +
                                    fx * wp[((size_t)y0 * W + x1) * 3 + c]) +
                        fy * ((1 - fx) * wp[((size_t)y1 * W + x0) * 3 + c] +
                              fx * wp[((size_t)y1 * W + x1) * 3 + c]);
                    out.tracks_3d[((size_t)s * plane + p) * 3 + c] = v;
                }
            }
    return true;
}

bool VGGTRuntime::Pi4Impl::run(const float* imgs, VGGTOutputs& out) {
    if (!graph || !graph_a) return false;
    const auto now = []() { return std::chrono::steady_clock::now(); };
    const auto msb = [](std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
#ifdef MAPGGML_ENABLE_DUMP
    auto p4_dump = [&](const void* data, size_t nbytes,
                       const std::string& name) {
        FILE* fp = fopen((std::string(MAP_DUMP_DIR()) + "/" + name + ".bin").c_str(),
                         "wb");
        if (fp) { fwrite(data, 1, nbytes, fp); fclose(fp); }
    };
#endif
    out.timing_ms["build_graphs"] = build_ms + build_ms_a + build_ms_b;
    const auto t0 = now();
    ggml_backend_tensor_set(in_images, imgs, 0,
                            (size_t)S * 3 * H * W * sizeof(float));
    ggml_backend_graph_compute(be.handle, graph);
    const auto t1 = now();
    out.timing_ms["stage1_backbone"] = msb(t0, t1);
    if (!f16w_snap.empty()) {
        size_t bad = 0;
        for (const auto& [t, off] : f16w_off) {
            const size_t nb = ggml_nbytes(t);
            std::vector<uint8_t> got(nb);
            ggml_backend_tensor_get(t, got.data(), 0, nb);
            if (memcmp(got.data(), f16w_snap.data() + off, nb)) {
                bad++;
                if (bad <= 5) log_error("pi4: post-inference weight %s changed", t->name);
            }
        }
        log_info("pi4: F16W post-inference verify: %zu/%zu weights changed", bad, f16w_off.size());
        f16w_snap.clear();
        f16w_off.clear();
    }
#ifdef MAPGGML_ENABLE_DUMP
    // dump main-graph debug nodes IMMEDIATELY after stage 1, before any
    // other graph runs (decisive against scratch-buffer reuse artifacts).
    // Type-aware read: under dec16 the decoder taps are F16 nodes — reading
    // nelements*4 bytes from an F16 tensor trips the nbytes assert (latent
    // since lev8; the probe then ran with MAPGGML_NO_DEC16=1).
    for (size_t i = 0; i < dbg_nodes.size(); i++) {
        ggml_tensor* t = dbg_nodes[i];
        const size_t ne = (size_t)ggml_nelements(t);
        std::vector<float> tmp(ne);
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(ne);
            ggml_backend_tensor_get(t, h.data(), 0, ne * sizeof(ggml_fp16_t));
            for (size_t j = 0; j < ne; j++) tmp[j] = ggml_fp16_to_fp32(h[j]);
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(float));
        }
        FILE* fp = fopen(dbg_names[i].c_str(), "wb");
        if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
    }
#endif

    // main-graph outputs
    const auto tg0 = now();
    out.pose_raw.resize((size_t)12 * S);
    ggml_backend_tensor_get(out_pose_raw4, out.pose_raw.data(), 0,
                            (size_t)12 * S * sizeof(float));
    float scale = 0.0f;
    ggml_backend_tensor_get(out_scale, &scale, 0, sizeof(float));
    out.metric_scale = scale;
    // lev18a: with zc() the tokens stay on device (graph A gathers them out
    // of out_geom); only the dump build still wants a host copy
    const bool zc_on = zc();
    std::vector<float> tok;
#ifdef MAPGGML_ENABLE_DUMP
    const bool want_tok = !zc_on || MAP_DUMP_ACTIVE();
#else
    const bool want_tok = !zc_on;
#endif
    if (want_tok) {
        tok.resize((size_t)C * P * S);
        ggml_backend_tensor_get(out_geom, tok.data(), 0,
                                (size_t)C * P * S * sizeof(float));
    }
    out.timing_ms["glue_main_get"] = msb(tg0, now());   // lev18 glue split
#ifdef MAPGGML_ENABLE_DUMP
    if (MAP_DUMP_ACTIVE())
        p4_dump(tok.data(), tok.size() * sizeof(float), "p4_out_geom");
#endif
    if (out_motion) {
        out.motion_tokens.resize((size_t)C * P * S);
        ggml_backend_tensor_get(out_motion, out.motion_tokens.data(), 0,
                                out.motion_tokens.size() * sizeof(float));
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE())
            p4_dump(out.motion_tokens.data(),
                    out.motion_tokens.size() * sizeof(float),
                    "p4_out_motion");
#endif
    }
    if (opts.tracking && out_motion) {
        const auto tt = now();
        if (!run_tracker(out)) return false;
        out.timing_ms["stage4_tracking"] = msb(tt, now());
    }

    // metric contract (mapanything precedent): translations and points are
    // emitted METRIC; .scale.bin keeps the factor
    out.camera_poses.assign((size_t)16 * S, 0.0f);
    for (int s = 0; s < S; s++) {
        float pose16[16];
        pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
        pose16[3] *= scale;
        pose16[7] *= scale;
        pose16[11] *= scale;
        for (int i = 0; i < 16; i++)
            out.camera_poses[(size_t)16 * s + i] = pose16[i];
    }

    out.local_points.assign((size_t)S * H * W * 3, 0.0f);
    out.conf.assign((size_t)S * H * W, 0.0f);
    std::vector<float> raysld((size_t)W * H * 3), confp((size_t)W * H);
    if (!zc_on) host_cond.resize((size_t)Wp * Hp * 512);
    std::vector<float>& cond = host_cond;
    std::vector<float> ld(N0), rx(N0), ry(N0);
    std::vector<float> res((size_t)N0);   // graph-B residual (reused across iterations)
    double ms_a = 0.0, ms_b = 0.0;
    double ms_up = 0.0, ms_get = 0.0;  // refiner overhead breakdown
    double ms_slots = 0.0, ms_fill = 0.0;            // host-idx sub-breakdown
    int vk_dev_iters = 0;  // S5: refiner iterations served by the device index path
    ms_up_cond = 0.0;
    ms_idx_bins = ms_idx_lvl0 = ms_idx_pool = ms_vk_fill = 0.0;
    ms_fill_pool = ms_fill_conv0 = ms_fill_convp = ms_fill_up = ms_fill_feat =
        0.0;
    double glue_a_set = 0.0, glue_a_get = 0.0, glue_split = 0.0,
           glue_math = 0.0, glue_pts = 0.0;              // lev18 glue split
    double glue_d = 0.0, glue_d_get = 0.0;              // lev20 graph-D split
    // lev20: the device glue serves this run unless a device index path fails
    // mid-frame (the host loop then takes over with materialized copies)
    bool dg = dg_on;
    const bool dg_epi = dg_on && epi();   // lev21: epilogue on graph B, no graph D
    std::vector<float> dbuf(dg_on && !dg_epi ? (size_t)4 * N0 : 0);  // graph-D readback
    // per-run accounting (build_ms_b used to accumulate over every run and
    // report the init-time rebuild in each steady-state sample)
    build_ms_b = 0.0;
    (void)vk_dev_iters;
    const float kLnMin = std::log(1e-6f);
    for (int s = 0; s < S; s++) {
        // graph A: point head pyramid + conf + condition
        const auto tio0 = now();
        if (zc_on) {
            // lev18a: select the frame slice on device (rows s*P + [0..P))
            ggml_backend_tensor_set(a_idx, a_idx_host.data() + (size_t)s * P, 0,
                                    (size_t)P * sizeof(int));
        } else {
            ggml_backend_tensor_set(a_tok, tok.data() + (size_t)s * C * P, 0,
                                    (size_t)C * P * sizeof(float));
        }
        glue_a_set += msb(tio0, now());
        const auto ta = now();
        ggml_backend_graph_compute(be.handle, graph_a);
        ms_a += msb(ta, now());
        const auto tg1 = now();
        if (!dg) {   // lev20: with the device glue nothing is read back here
            ggml_backend_tensor_get(a_rays_ld, raysld.data(), 0,
                                    (size_t)W * H * 3 * sizeof(float));
            ggml_backend_tensor_get(a_conf, confp.data(), 0,
                                    (size_t)W * H * sizeof(float));
            if (!zc_on)
                ggml_backend_tensor_get(a_cond, cond.data(), 0,
                                        (size_t)Wp * Hp * 512 * sizeof(float));
        }
        glue_a_get += msb(tg1, now());
        const auto tsplit = now();
        if (!dg) {
// lev18b: element-wise, no cross-pixel dependence -> OpenMP keeps it
// bit-exact (same scalar std::exp per element, static partition).
#pragma omp parallel for schedule(static) if(omp_glue())
            for (int n = 0; n < N0; n++) {
                const int h = n / W, w2 = n % W;
                rx[n] = raysld[(size_t)w2 + (size_t)W * h];
                ry[n] = raysld[(size_t)w2 + (size_t)W * h + (size_t)W * H];
                ld[n] = raysld[(size_t)w2 + (size_t)W * h + (size_t)2 * W * H];
                // conf probabilities live at the pixel grid (sigmoid of logits)
                out.conf[(size_t)s * H * W + n] =
                    1.0f / (1.0f + std::exp(-confp[(size_t)w2 + (size_t)W * h]));
            }
        }
        glue_split += msb(tsplit, now());
#ifdef MAP_USE_CUDA
        gidx.xy_valid = false;  // lev19: new view -> rx/ry must re-upload
#endif
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            p4_dump(raysld.data(), raysld.size() * sizeof(float),
                    "p4_phead_f" + std::to_string(s) + "_coords");
            p4_dump(confp.data(), confp.size() * sizeof(float),
                    "p4_pconf_f" + std::to_string(s));
            std::vector<float> rays2((size_t)N0 * 2);
            for (int n = 0; n < N0; n++) {
                rays2[(size_t)n * 2] = rx[n];
                rays2[(size_t)n * 2 + 1] = ry[n];
            }
            p4_dump(rays2.data(), rays2.size() * sizeof(float),
                    "p4_ref_f" + std::to_string(s) + "_rays_in");
        }
#endif
        // b_cond upload happens inside upload_refiner_indices (the tensor
        // only exists once graph B has been (re)built for this frame)
        // coarse depth (official: exp -> clamp_min(1e-6) -> log) then 3
        // refiner iterations, each with freshly built host connectivity
        const auto tmath0 = now();
        if (!dg) {   // lev20: C0 in graph A did this on device
#pragma omp parallel for schedule(static) if(omp_glue())
            for (int n = 0; n < N0; n++) {
                float d = std::exp(ld[n]);
                if (d < 1e-6f) d = 1e-6f;
                ld[n] = std::log(d);
            }
        }
        glue_math += msb(tmath0, now());
        (void)kLnMin;
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE())
            p4_dump(ld.data(), ld.size() * sizeof(float),
                    "p4_ref_f" + std::to_string(s) + "_logdepth_in");
#endif
        for (int iter = 0; iter < 3; iter++) {
            const auto ti = now();
#ifdef MAP_USE_VULKAN
            // lev14 Gap1 S5: device bins + 4-level chain, the host only reads
            // back {bmin, bmax} and 4 x n_alive. An unusable device path
            // (alloc failure / corrupt reduction) falls back to the host.
            bool vkdev = vk_idx_enabled();
            bool slots_ok = vkdev && vk_refiner_slots(ld);
            if (!slots_ok) vkdev = false;  // host fallback
            if (!vkdev && dg) {
                // lev20: the host loop takes over from the device state
                if (!dg_host_fallback(ld, rx, ry, raysld, confp, s, out))
                    return false;
                dg = false;
            }
#else
            const bool vkdev = false;
            bool slots_ok = false;
#endif
            if (!vkdev) {
#ifdef MAP_USE_CUDA
                if (gpu_idx_enabled()) slots_ok = gpu_refiner_slots(ld, rx, ry);
                else
#endif
                slots_ok = build_refiner_slots(ld);
            }
            if (!slots_ok) return false;
            ms_slots += msb(ti, now());
            // Rebuild only when an active set EXCEEDS capacity (the refiner
            // active sets shrink across iterations, so one static graph with
            // 10% headroom is reused; unused slots are sentinel-padded).
            // lev12-D: MAPGGML_GB_HEADROOM overrides the 1.1 growth factor
            // (f16 depth jitter spreads voxels -> n_alive overshoots the
            // 10% margin -> per-iter rebuilds, §5.17); MAPGGML_GB_TRACE=1
            // prints the per-iter n_alive/capacity trajectory.
            static const float gb_headroom = []() {
                const char* e = getenv("MAPGGML_GB_HEADROOM");
                return e ? atof(e) : 1.1f;
            }();
            static const bool gb_trace = getenv("MAPGGML_GB_TRACE") != nullptr;
            static const int gb_align = []() {
                const char* e = getenv("MAPGGML_GB_ALIGN");
                return e ? atoi(e) : 128;
            }();
            bool need = !graph_b;
            for (int l = 1; l < 5 && !need; l++)
                need = n_alive[l] > gb_caps[l];
            if (gb_trace)
                fprintf(stderr, "[gb] f%d it%d need=%d alive=%d,%d,%d,%d "
                        "caps=%d,%d,%d,%d\n", s, iter, (int)need,
                        n_alive[1], n_alive[2], n_alive[3], n_alive[4],
                        gb_caps[1], gb_caps[2], gb_caps[3], gb_caps[4]);
            if (need) {
                const auto tb0 = now();
                for (int l = 1; l < 5; l++) {
                    int cap = (int)(n_alive[l] * gb_headroom) + 1;
                    // lev20: round the gathered levels' capacity up to a
                    // multiple of gb_align (sentinel padding is free). The
                    // f16 MUL_MATs over the slot axis run one GEMM per
                    // (level, weight): an odd cap (n_alive*1.1+1 is odd by
                    // construction ~50% of the time) costs up to +68% on
                    // that GEMM on Vulkan (m=128 n=28881 k=3456: 1.76 ms vs
                    // n=28928: 1.04 ms) -- a pre-existing alignment lottery.
                    // MEASURED (teaser 512x512 S=2 f16, quiet, 2 runs each):
                    //   Vulkan  raw cap 171.6 ms (stage3 76.1) | 64: 160.9
                    //           128: 153.5 (stage3 57.8) | 256: 153.6
                    //   CUDA    raw 159.6 | 64: 159.6 | 128: 160.0 | 256: 160.0
                    // -> 128 (the 256 slower tier of the level-2 slot GEMM
                    // goes away), CUDA neutral. Padding is <= 0.4% of the
                    // slots. MAPGGML_GB_ALIGN=<k> / 0 overrides (A/B ctrl).
                    if (gb_align > 1) cap = ((cap + gb_align - 1) / gb_align) * gb_align;
                    gb_caps[l] = std::max(gb_caps[l], cap);
                }
                gb_caps[0] = N0;
                free_graph_b();
                if (!build_graph_b()) return false;
                build_ms_b += msb(tb0, now());
#ifdef MAP_USE_VULKAN
                // the chain stamped the pool-member sentinels with the
                // PRE-rebuild gb_caps; the gathered levels' zero row now sits
                // at the NEW capacity, so restamp (chain only: bins and zdom
                // are capacity-independent; n_alive is unchanged).
                if (vkdev && !vk_refiner_chain()) {
                    vkdev = false;
                    if (dg && !dg_host_fallback(ld, rx, ry, raysld, confp, s, out))
                        return false;
                    dg = false;
                    if (!build_refiner_slots(ld)) return false;
                }
#endif
            }
            // b_cond is frame-invariant: upload at iter 0, or whenever the
            // graph was just rebuilt (fresh tensor needs fresh data)
            if (!zc_on && (iter == 0 || need)) upload_cond();
#ifdef MAP_USE_VULKAN
            // lev14 Gap1 S1 (patch 0016): shadow-verify the device bins
            // against the host slots phase (debug only). Runs after the
            // capacity decision like every other probe of the iteration.
            if (vk_bins_probe()) vk_bins_shadow(ld);
#endif
            // index fill AFTER the capacity decision: sentinels must point
            // at the finalized capacity's zero row (index gb_caps[l])
            const auto tf = now();
            if (vkdev) {
                // S5: every graph-B index input is written on device
#ifdef MAP_USE_VULKAN
                vk_refiner_fill();
                vk_dev_iters++;
#else
                return false;  // unreachable: vkdev is false here
#endif
            } else {
#ifdef MAP_USE_CUDA
                if (gpu_idx_enabled()) gpu_refiner_fill();
                else
#endif
                { if (!fill_refiner_indices(ld, rx, ry)) return false; }
            }
            ms_fill += msb(tf, now());
#ifdef MAP_USE_VULKAN
            // lev14 Gap1 S3 (patch 0018): shadow-verify the device 4-level
            // pool CHAIN against the host slot tables / per-level pool_cnt /
            // pool member indices (debug only). Runs AFTER
            // fill_refiner_indices: the member comparison reads THIS
            // iteration's ref_pidx[l] of every level.
            if (vk_pool_probe()) vk_pool_shadow(ld);
            // S4: device fill of the graph-B index inputs vs the host arrays
            // (debug only; consumes the chain run right above)
            if (vk_fill_probe()) vk_fill_shadow(ld);
#endif
            const auto tu = now();
            if (!vkdev) {
#ifdef MAP_USE_CUDA
                if (!gpu_idx_enabled())
#endif
                upload_refiner_indices();
            }
            ms_up += msb(tu, now());
            const auto tb = now();
            ggml_backend_graph_compute(be.handle, graph_b);
            ms_b += msb(tb, now());
            const auto tg = now();
            if (!dg) {   // lev20: C1 in graph B applied the residual on device
                ggml_backend_tensor_get(b_residual, res.data(), 0,
                                         (size_t)N0 * sizeof(float));
                ms_get += msb(tg, now());
#ifdef MAPGGML_ENABLE_DUMP
                if (MAP_DUMP_ACTIVE())
                    p4_dump(res.data(), res.size() * sizeof(float),
                            "p4_ref_f" + std::to_string(s) + "_iter" +
                            std::to_string(iter) + "_residual");
#endif
                for (int n = 0; n < N0; n++) ld[n] += res[n];
#ifdef MAPGGML_ENABLE_DUMP
                if (MAP_DUMP_ACTIVE())
                    p4_dump(ld.data(), ld.size() * sizeof(float),
                            "p4_ref_f" + std::to_string(s) + "_iter" +
                            std::to_string(iter) + "_logdepth");
#endif
            }
        }
        // local points = [rays*depth | depth] (camera z = depth), metric
        const auto tpts = now();
        if (dg && dg_epi) {
            // lev21: graph B's tail already emitted the final layouts; two
            // readbacks straight into the output vectors, no host scatter.
            // LAYOUT: d_lp {3,N0} flat 3n + c == local_points[s] (n = w + W*h);
            // d_cf {1,N0} flat n == conf[s].
            ggml_backend_tensor_get(d_lp,
                                    out.local_points.data() + (size_t)s * H * W * 3,
                                    0, (size_t)3 * N0 * sizeof(float));
            ggml_backend_tensor_get(d_cf, out.conf.data() + (size_t)s * H * W,
                                    0, (size_t)N0 * sizeof(float));
            glue_d_get += msb(tpts, now());
        } else if (dg) {
            // lev20: one graph-D launch + ONE readback per view. LAYOUT:
            // d_out {4, N0} = concat of the four {1, N0} rows along ne0, so
            // the flat readback is PIXEL-INTERLEAVED: [x_n, y_n, z_n, c_n]
            // at 4n + c (ne0 fastest). local_points takes the first three
            // verbatim (same [x,y,z] interleave, torch (H,W,3) C-order), conf
            // is pixel-major.
            ggml_backend_graph_compute(be.handle, graph_d);
            glue_d += msb(tpts, now());
            const auto tdg = now();
            ggml_backend_tensor_get(d_out, dbuf.data(), 0,
                                    (size_t)4 * N0 * sizeof(float));
            glue_d_get += msb(tdg, now());
#pragma omp parallel for schedule(static) if(omp_glue())
            for (int n = 0; n < N0; n++) {
                memcpy(&out.local_points[((size_t)s * H * W + n) * 3],
                       &dbuf[(size_t)n * 4], 3 * sizeof(float));
                out.conf[(size_t)s * H * W + n] = dbuf[(size_t)n * 4 + 3];
            }
        } else {
#pragma omp parallel for schedule(static) if(omp_glue())
            for (int n = 0; n < N0; n++) {
                const float dpt = std::exp(ld[n]);
                const size_t o = ((size_t)s * H * W + n) * 3;
                out.local_points[o + 0] = rx[n] * dpt * scale;
                out.local_points[o + 1] = ry[n] * dpt * scale;
                out.local_points[o + 2] = dpt * scale;
            }
        }
        glue_pts += msb(tpts, now());
    }
    out.timing_ms["stage2_point_head"] = ms_a;
    out.timing_ms["stage3_refiner"] = ms_b;
    out.timing_ms["glue_a_set"] = glue_a_set;
    out.timing_ms["glue_a_get"] = glue_a_get;
    out.timing_ms["glue_split"] = glue_split;
    out.timing_ms["glue_math"] = glue_math;
    out.timing_ms["glue_pts"] = glue_pts;
    out.timing_ms["glue_d"] = glue_d;        // lev20 graph-D compute + readback
    out.timing_ms["glue_d_get"] = glue_d_get;
    out.timing_ms["refiner_build_b"] = build_ms_b;
    out.timing_ms["refiner_host_idx"] = ms_slots + ms_fill;
    out.timing_ms["refiner_idx_slots"] = ms_slots;
    out.timing_ms["refiner_idx_fill"] = ms_fill;
    out.timing_ms["refiner_idx_bins"] = ms_idx_bins;
    out.timing_ms["refiner_idx_lvl0"] = ms_idx_lvl0;
    out.timing_ms["refiner_idx_pool"] = ms_idx_pool;
    out.timing_ms["refiner_fill_pool"] = ms_fill_pool;
    out.timing_ms["refiner_fill_conv0"] = ms_fill_conv0;
    out.timing_ms["refiner_fill_convp"] = ms_fill_convp;
    out.timing_ms["refiner_fill_up"] = ms_fill_up;
    out.timing_ms["refiner_fill_feat"] = ms_fill_feat;
    out.timing_ms["refiner_upload"] = ms_up;
    out.timing_ms["refiner_upload_cond"] = ms_up_cond;
    out.timing_ms["refiner_get"] = ms_get;
#ifdef MAP_USE_VULKAN
    // debug probe only: device pool-chain wall time (upload + bins + fence +
    // 4-level chain + readback), summed over the refiner iterations
    if (vk_pool_probe()) out.timing_ms["refiner_vk_chain_probe"] = vkpool.ms;
    // S4 debug probe only: device fill wall time, summed over the iterations
    if (vk_fill_probe()) out.timing_ms["refiner_vk_fill_probe"] = vkpool.ms_fill;
    // S5: refiner iterations served by the device index path (S * 3 = all)
    // and its phase split (refiner_idx_bins / refiner_idx_pool / fill)
    out.timing_ms["refiner_vk_idx_iters"] = (double)vk_dev_iters;
#ifdef MAP_USE_VULKAN
    out.timing_ms["refiner_vk_fill"] = ms_vk_fill;
#endif
#endif

    // global points: metric camera_poses @ homogenize(metric local_points)
    out.world_points.assign((size_t)S * H * W * 3, 0.0f);
#pragma omp parallel for schedule(static) if(omp_glue())
    for (int sh = 0; sh < S * H; sh++) {
        const int s = sh / H, h = sh % H;
        const float* R = &out.camera_poses[(size_t)16 * s];
        for (int w2 = 0; w2 < W; w2++) {
            const size_t o = (((size_t)s * H + h) * W + w2) * 3;
            const float x = out.local_points[o];
            const float y = out.local_points[o + 1];
            const float z = out.local_points[o + 2];
            for (int r = 0; r < 3; r++)
                out.world_points[o + r] = R[r * 4 + 0] * x +
                                          R[r * 4 + 1] * y +
                                          R[r * 4 + 2] * z + R[r * 4 + 3];
        }
    }
    // motion mask + lift_tracks need the FINAL metric world points, so they
    // run after the geometry assembly (tracking-only, zero default overhead)
    if (opts.tracking && graph_mm) {
        const auto tm = now();
        if (!run_mmask(imgs, out)) return false;
        out.timing_ms["stage5_mmask"] = msb(tm, now());
    }
    out.timing_ms["inference_total"] = msb(t0, now());
    out.out_h = H;
    out.out_w = W;
#ifdef MAPGGML_ENABLE_DUMP
    // late re-dump: same type-aware read as the post-stage-1 loop (F16
    // taps under dec16 would trip the nbytes assert with a blind f32 read)
    for (size_t i = 0; i < dbg_nodes.size(); i++) {
        ggml_tensor* t = dbg_nodes[i];
        const size_t ne = (size_t)ggml_nelements(t);
        std::vector<float> tmp(ne);
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(ne);
            ggml_backend_tensor_get(t, h.data(), 0, ne * sizeof(ggml_fp16_t));
            for (size_t j = 0; j < ne; j++) tmp[j] = ggml_fp16_to_fp32(h[j]);
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(float));
        }
        FILE* fp = fopen(dbg_names[i].c_str(), "wb");
        if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
    }
#endif
    return true;
}

static RegisterBuilder g_reg_pi4(
    "pi4", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi4Impl());
    });

// -----------------------------------------------------------------
// The MoGe-2 builder (Ruicheng/moge-2-vitl, general.architecture="moge2").
// Grounded in the official sources (third_party/moge-src/moge/model/v2.py,
// modules/{dinov2_encoder,conv_stack}.py, utils/geometry_torch.py):
//   * encoder: DINOv2 ViT-L/14 (no rope, no qk-norm, LayerScale, LN eps 1e-6,
//     NO register tokens); the taps listed in moge2.intermediate_layers pass
//     bb.norm (get_intermediate_layers(norm=True)) and keep the PATCH rows;
//     the LAST tap's cls row feeds the scale head;
//   * output_projections: one 1x1 conv per tap, SUMMED (not stacked);
//   * neck: ConvStack over 5 levels; level 0 is [encoder_out | uv] (uv =
//     normalized_view_plane_uv at base*2^level), levels 1..4 are uv alone;
//   * heads: points (3 ch) and mask (1 ch) ConvStacks on the neck outputs,
//     the scale head is an MLP on the cls token;
//   * the head output lives at base*16 and is bilinearly resized to (H, W);
//   * host side: remap_output, sigmoid mask, LM focal/shift recovery,
//     intrinsics, force_projection and the metric scale (see run()).
struct VGGTRuntime::MoGe2Impl final : VGGTRuntime::VGGTImpl {
    ggml_tensor* in_uv[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    std::vector<float> host_uv[5];
    ggml_tensor* out_points_raw = nullptr;  // {Wo, Ho, 3, 1} pre-remap
    ggml_tensor* out_mask_raw = nullptr;    // {Wo, Ho, 1, 1} logits
    ggml_tensor* out_scale = nullptr;       // {1} raw, host applies exp
    // output geometry: the official model resizes the head output to the
    // ORIGINAL image size, which need not be the patch-grid input size
    int Ho = 0, Wo = 0;
    double ar_out = 1.0;                    // Wo / Ho (official aspect_ratio)
    std::vector<ggml_tensor*> dbg_moge;     // dump-only stage taps
    std::vector<std::string> dbg_moge_names;

    // ---------- host tables ----------
    // normalized_view_plane_uv (moge/utils/geometry_torch.py): u varies along W
    // (ggml ne0), v along H (ne1), and the two live on SEPARATE planes (ne2),
    // i.e. flat index = x + w*(y + h*c) -> channel 0 = u, channel 1 = v.
    // torch.linspace(-s*(n-1)/n, s*(n-1)/n, n) == -s*(n-1)/n + 2*s*i/n.
    static void fill_uv(std::vector<float>& dst, int w, int h, double ar) {
        const double span_x = ar / std::sqrt(1.0 + ar * ar);
        const double span_y = 1.0 / std::sqrt(1.0 + ar * ar);
        const size_t plane = (size_t)w * h;
        dst.assign(plane * 2, 0.0f);
        for (int y = 0; y < h; y++) {
            const double v = h > 1
                ? -span_y * (double)(h - 1) / h + 2.0 * span_y * (double)y / h
                : 0.0;
            for (int x = 0; x < w; x++) {
                const double u = w > 1
                    ? -span_x * (double)(w - 1) / w +
                          2.0 * span_x * (double)x / w
                    : 0.0;
                const size_t i = (size_t)x + (size_t)w * y;
                dst[i] = (float)u;
                dst[plane + i] = (float)v;
            }
        }
    }

    // ---------- conv helpers ----------
    // replicate padding (padding_mode='replicate'), 1 ring: ggml conv2d
    // zero-pads, so the ring is materialized with views + concat.
    // CUDA: ggml_pad_ext_replicate (patch 0004) does the whole ring in ONE
    // kernel. nsys 2026-12-08 on the q8_0 build put concat_cont at 4.83 ms
    // (10.0%, 146 instances) and cpy_scalar at 1.78 ms (149 instances) — the
    // dot graph shows 144 of those 146 concat nodes are this helper's four
    // full-tensor concats per conv (only 2 are real concats: the encoder cls
    // row and the neck uv), and most of the cpy_scalars are its four edge
    // conts. A single pad at level 4 is 594x594x64 = 90 MB, so the concat
    // chain moves ~720 MB where one kernel moves 180 MB.
    // CPU/Vulkan keep the concat chain: their pad op only implements zero and
    // circular (CPU is a zero/circular template pair, the Vulkan shader takes
    // op_params[8] as a circular flag), so they stay byte-for-byte unchanged.
    // MAPGGML_NO_PADREP is the same-binary A/B control arm; set-but-empty also
    // disables, so an "on" run must UNSET it.
    ggml_tensor* pad_replicate_moge(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t W4 = x->ne[0], H4 = x->ne[1];
        if (be.name.rfind("CUDA", 0) == 0 &&
            getenv("MAPGGML_NO_PADREP") == nullptr)
            return ggml_pad_ext_replicate(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
        ggml_tensor* left = ggml_cont(ctx, ggml_view_4d(
            ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor* right = ggml_cont(ctx, ggml_view_4d(
            ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3],
            (W4 - 1) * x->nb[0]));
        ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0),
                                       right, 0);
        ggml_tensor* top = ggml_cont(ctx, ggml_view_4d(
            ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3], mid->nb[1], mid->nb[2],
            mid->nb[3], 0));
        ggml_tensor* bot = ggml_cont(ctx, ggml_view_4d(
            ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3], mid->nb[1], mid->nb[2],
            mid->nb[3], (size_t)(H4 - 1) * mid->nb[1]));
        return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
    }

    // ---- F16 conv path (CUDA) ----
    // nsys 2026-12-08 (moge2 q8_0 CUDA, 518x518 S=1): im2col_kernel<float,
    // float> was 31.3% of the kernel time (15.55 ms of 49.7 ms) and
    // conv2d_transpose another 8.6%. The im2col kernel's DST type drives its
    // write traffic, so an F16 dst halves it; the ConvStack weights are
    // therefore staged F16 (f16_weight_prefixes) and routed through here.
    // Biases and the conv_transpose resampler weights stay F32 — ggml_add does
    // NOT type-check, and ggml_conv_transpose_2d is F32-only.
    // Range is safe: dumped neck_in0 absmax 21.5, encoder taps 71 — three
    // orders below the f16 max 65504 (unlike pi4's encoder stream, max 129739,
    // which needed the scaled-highway treatment).
    // The mul_mat dst stays F32 on purpose: ggml_mul_mat always returns F32
    // for f16xf16, and retyping it to F16 would need the CUDA cuBLAS F16-dst
    // path (patch 0022, pi4's lever). Not retypeing costs one output-sized
    // cast and keeps this path independent of that patch.
    ggml_tensor* conv_2d_p16_moge(ggml_context* ctx, ggml_tensor* w_,
                                  ggml_tensor* in, int s0, int s1, int p0,
                                  int p1, int d0 = 1, int d1 = 1) const {
        if (w_->type != GGML_TYPE_F16)
            return conv_2d_f32(ctx, w_, in, s0, s1, p0, p1, d0, d1);
        ggml_tensor* im2col = ggml_im2col(ctx, w_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F16);
        ggml_tensor* r = ggml_mul_mat(
            ctx,
            ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                            im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, w_,
                            w_->ne[0] * w_->ne[1] * w_->ne[2], w_->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                            im2col->ne[3], w_->ne[3]);
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    ggml_tensor* conv1x1_moge(ggml_context* ctx, const std::string& p,
                              ggml_tensor* x) const {
        ggml_tensor* r = conv_2d_p16_moge(
            ctx, w((p + ".weight").c_str()), x, 1, 1, 0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    std::vector<const char*> f16_weight_prefixes() const override {
        return {"neck.", "phead.", "mhead."};
    }

    // Keep the f16 GGUF's F16 linears F16 on CUDA instead of widening them
    // to F32. nsys 2026-12-08 on the f16 tier (518x518 S=1): cutlass
    // s1688gemm — the TF32 tensor-core GEMM the widened weights select —
    // was 17.88 ms of 56.4 ms (31.7%, 159 instances), which is exactly why
    // the f16 tier (48.45 ms) trailed the q8_0 tier (40.16 ms) and torch
    // (45.2 ms) despite both cpp tiers sharing the same conv island.
    // With F16 weights the mul_mat dispatches to h16816gemm and the
    // activation keeps 11 mantissa bits instead of TF32's 10 — the exposure
    // is the exponent range (5 vs 8 bit). This model's encoder taps are tame
    // (build-dump probe: neck taps max 71, f16 max 65504), unlike pi4's
    // encoder stream (max 129739) which needed the scaled-highway treatment.
    // The prefixes cover ONLY linears: the f16 GGUF's 147 F16 tensors are
    // exactly {q,k,v,proj,fc1,fc2}.weight x 24 blocks + shead.{0,2,4}.weight,
    // verified with GGUFReader — no conv weight is F16, and staged_type also
    // rejects any tensor with ne[0] < 64.
    //
    // This lever ONLY pays off together with ggml patch 0005 (FP32
    // accumulation for F16 operands). With upstream's CUBLAS_COMPUTE_16F the
    // same weights FAIL the gate — measured on these frames:
    //   F16 weights, FP16 accum  lp 0.00488  depth 0.00225  fx 0.002731  scale 0.004778  FAIL
    //   F16 weights, FP32 accum  lp 0.00016  depth 0.00012  fx 0.000265  scale 0.000099  PASS
    // i.e. the F16 OPERAND is more precise than the TF32 path it replaces
    // (11 vs 10 mantissa bits); what breaks is FP16 accumulation over a
    // 1024/4096-wide inner product. Attribution by prefix isolates it: shead.
    // alone (a small MLP) got BETTER under FP16 accumulate, bb. (24 blocks of
    // 1024/4096-wide linears) was the whole regression.
    //
    // NEGATIVE RESULT, deliberately not shipped: letting cuBLAS write the F32
    // dst DIRECTLY out of that F16/FP32-accumulate GEMM would drop the F16
    // dst_temp + to_fp32_cuda round trip (convert_unary<__half,float>,
    // 1.74 ms over 197 instances here) — but cuBLAS then picks
    // ampere_s1688gemm_fp16_..._tn, a kernel WITHOUT the `f2f` marker, i.e.
    // it silently falls back to FP16 ACCUMULATION when C is F32:
    //   F16 temp (shipped)   lp 0.00016  depth 0.00012  fx 0.000265  scale 0.000099
    //   F32 C, COMPUTE_32F   lp 0.00144  depth 0.00143  fx 0.000021  scale 0.001529
    //   F32 C, 32F_PEDANTIC  lp 0.00061  depth 0.00013  fx 0.000826  scale 0.000785
    // So the "free" 1.74 ms is an FP16-accumulate regression in disguise.
    std::vector<const char*> f16_native_prefixes() const override {
        return {"bb.", "shead."};
    }

    // ggml patch 0005: FP32 accumulation for F16 operands, opt-in. Required by
    // the lever above — with upstream's CUBLAS_COMPUTE_16F the same F16 weights
    // FAIL the gate (lp 0.00488 / fx 0.002731 / scale 0.004778) because a
    // 1024- or 4096-wide inner product accumulates badly in FP16. Opt-in
    // because pi4's F16 island writes its dst F16 through patch 0022's
    // direct_out path and gets 3.3x WORSE on the metric scale (0.00468 ->
    // 0.01538) under FP32 accumulate — its gate floor is calibrated against
    // the FP16 accumulator, so the default must stay upstream.
    void configure_backend_env() const override {
        setenv("MAPGGML_F16_GEMM_ACC32", "1", 1);
    }

    ggml_tensor* conv3x3_rep_moge(ggml_context* ctx, const std::string& p,
                                  ggml_tensor* x) const {
        ggml_tensor* xp = ggml_cont(ctx, pad_replicate_moge(ctx, x));
        ggml_tensor* r = conv_2d_p16_moge(
            ctx, w((p + ".weight").c_str()), xp, 1, 1, 0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    // ResidualConvBlock norm slot: 0 none, 1 layer_norm = GroupNorm(1, C),
    // 2 group_norm = GroupNorm(C//32, C), 3 instance_norm (unsupported).
    ggml_tensor* norm_moge(ggml_context* ctx, const std::string& p,
                           ggml_tensor* x, int kind, int C) const {
        if (kind == 0) return x;
        if (kind == 3) {
            log_error("moge2: instance_norm is not implemented");
            return nullptr;
        }
        const int groups = (kind == 1) ? 1 : (C / 32);
        ggml_tensor* n = ggml_group_norm(ctx, x, groups, 1e-5f);
        n = ggml_mul(ctx, n, ggml_reshape_4d(
                                 ctx, w((p + ".weight").c_str()), 1, 1, C, 1));
        return ggml_add(ctx, n, bias4(ctx, w((p + ".bias").c_str()), C));
    }

    static ggml_tensor* act_moge(ggml_context* ctx, ggml_tensor* x,
                                 const std::string& act) {
        if (act == "relu") return ggml_relu(ctx, x);
        if (act == "silu") return ggml_silu(ctx, x);
        if (act == "elu") return ggml_elu(ctx, x);
        if (act == "leaky_relu") return ggml_leaky_relu(ctx, x, 0.2f, false);
        return ggml_relu(ctx, x);
    }

    // ResidualConvBlock: [norm, act, conv3x3(replicate), norm, act,
    // conv3x3(replicate)] + skip (Identity when in == out, which holds for
    // every ConvStack level here).
    ggml_tensor* res_block_moge(ggml_context* ctx, const std::string& p,
                                ggml_tensor* x,
                                const VGGTMeta::MoGeStack& st) const {
        const int Cc = (int)x->ne[2];
        const int hid = st.dim_times_hidden * Cc;
        ggml_tensor* h = norm_moge(ctx, p + ".layers.0", x, st.in_norm, Cc);
        if (!h) return nullptr;
        h = act_moge(ctx, h, st.activation);
        h = conv3x3_rep_moge(ctx, p + ".layers.2", h);
        h = norm_moge(ctx, p + ".layers.3", h, st.hidden_norm, hid);
        if (!h) return nullptr;
        h = act_moge(ctx, h, st.activation);
        h = conv3x3_rep_moge(ctx, p + ".layers.5", h);
        return ggml_add(ctx, x, h);
    }

    // Resampler (moge/model/modules/conv_stack.py::Resampler):
    //   0 conv_transpose = Sequential(ConvTranspose2d(k=s=2), Conv2d 3x3 rep)
    //   1 bilinear      = Sequential(Upsample(align_corners=False), Conv2d 3x3 rep)
    //   2 nearest       = same as 1 but Upsample(mode='nearest')
    // Index 0 holds no parameters for the upsample variants, so the 3x3 conv
    // always lives at ".1".
    ggml_tensor* resampler_moge(ggml_context* ctx, const std::string& p,
                                ggml_tensor* x, int kind) const {
        if (kind == 0) {
            ggml_tensor* r = ggml_conv_transpose_2d_p0(
                ctx, w((p + ".0.weight").c_str()), x, 2);
            r = ggml_add(ctx, r, bias4(ctx, w((p + ".0.bias").c_str()),
                                       r->ne[2]));
            return conv3x3_rep_moge(ctx, p + ".1", r);
        }
        if (kind == 1 || kind == 2) {
            ggml_tensor* up = ggml_interpolate(
                ctx, x, x->ne[0] * 2, x->ne[1] * 2, x->ne[2], x->ne[3],
                kind == 1 ? GGML_SCALE_MODE_BILINEAR : GGML_SCALE_MODE_NEAREST);
            return conv3x3_rep_moge(ctx, p + ".1", up);
        }
        log_error("moge2: resampler kind %d is not implemented", kind);
        return nullptr;
    }

    // ConvStack.forward: per level input 1x1 -> (add to the running x) ->
    // res_blocks -> output 1x1 -> resampler to the next level.
    bool conv_stack(ggml_context* ctx, const std::string& p,
                    const VGGTMeta::MoGeStack& st,
                    const std::vector<ggml_tensor*>& in,
                    std::vector<ggml_tensor*>& out) {
        const int n = (int)st.dim_res_blocks.size();
#ifdef MAPGGML_ENABLE_DUMP
        const bool dbg = MAP_DUMP_ACTIVE() && p == "neck";
        auto dmp = [&](ggml_tensor* t, const std::string& nm) {
            if (!dbg || !t) return;
            ggml_set_output(t);
            dbg_moge.push_back(t);
            dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) + "/cpp_" + p +
                                     "_" + nm + ".bin");
        };
#else
        auto dmp = [](ggml_tensor*, const std::string&) {};
#endif
        ggml_tensor* x = nullptr;
        for (int i = 0; i < n; i++) {
            ggml_tensor* f = in[i]
                ? conv1x1_moge(ctx, p + ".input_blocks." + std::to_string(i),
                               in[i])
                : nullptr;
            dmp(f, "in" + std::to_string(i));
            if (i == 0) {
                x = f;
            } else if (f) {
                x = ggml_add(ctx, x, f);
            }
            for (int j = 0; j < st.num_res_blocks[i]; j++) {
                x = res_block_moge(ctx, p + ".res_blocks." + std::to_string(i) +
                                          "." + std::to_string(j), x, st);
                if (!x) return false;
                dmp(x, "res" + std::to_string(i) + "_" + std::to_string(j));
            }
            if (st.dim_out[i] > 0) {
                out.push_back(conv1x1_moge(ctx, p + ".output_blocks." +
                                                   std::to_string(i), x));
            } else {
                out.push_back(x);
            }
            if (i < n - 1) {
                x = resampler_moge(ctx, p + ".resamplers." + std::to_string(i),
                                   x, st.resamplers[i]);
                if (!x) return false;
                dmp(x, "up" + std::to_string(i));
            }
        }
        return true;
    }

    // MLP head: Linear/ReLU pairs at indices 0,2,4,...
    ggml_tensor* mlp_moge(ggml_context* ctx, const std::string& p,
                          ggml_tensor* x, const std::vector<int>& dims) const {
        ggml_tensor* h = x;
        for (size_t i = 0; i + 1 < dims.size(); i++) {
            const std::string lp = p + "." + std::to_string(2 * i);
            h = lin(ctx, h, w((lp + ".weight").c_str()),
                    w((lp + ".bias").c_str()));
            if (i + 2 < dims.size()) h = ggml_relu(ctx, h);
        }
        return h;
    }

    // ---------- encoder ----------
    // DINOv2 with taps: each tap passes bb.norm and keeps the patch rows;
    // the last tap's cls row is returned separately.
    bool encoder_moge(ggml_context* ctx, ggml_tensor* img,
                      std::vector<ggml_tensor*>& taps, ggml_tensor** cls_out) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = conv_2d_f32(ctx, w("bb.patch_embed.proj.weight"), img,
                                     ps, ps, 0, 0);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls = ggml_repeat(
            ctx, w("bb.cls_token"),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);   // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        const int Tbb = 1 + P;   // no encoder registers (dinov2_vitl14)
        const auto& tap_idx = m->meta.moge_intermediate_layers;
        const int last_tap = tap_idx.back();
        for (int i = 0; i < m->meta.depth; i++) {
            pc = block_v(ctx, pc, "bb.blocks." + std::to_string(i), C, false,
                         nullptr, nullptr, Tbb, S, 1e-6f, true, false);
            bool is_tap = false;
            for (int t : tap_idx) is_tap = is_tap || (t == i);
            if (!is_tap) continue;
            ggml_tensor* n = ln(ctx, pc, w("bb.norm.weight"),
                                w("bb.norm.bias"), 1e-6f);
            ggml_tensor* pat = ggml_cont(ctx, ggml_view_3d(
                ctx, n, C, P, S, n->nb[1], n->nb[2], C * sizeof(float)));
            taps.push_back(pat);
            if (i == last_tap) {
                *cls_out = ggml_cont(ctx, ggml_view_3d(
                    ctx, n, C, 1, S, n->nb[1], n->nb[2], 0));
            }
        }
        return taps.size() == tap_idx.size();
    }

    // ---------- graph ----------
    bool build_graph() override {
        if (S != 1) {
            log_error("moge2 is monocular: S must be 1, got %d", S);
            return false;
        }
        if (H % m->meta.patch_size != 0 || W % m->meta.patch_size != 0) {
            log_error("moge2 needs patch-multiple H/W, got %dx%d", H, W);
            return false;
        }
        // DINOv2 torch-hub interpolation defaults (antialias=false, offset
        // 0.1); identity at the trained 37x37 grid (518x518 input).
        if (!build_pos_embed_rows(host_pos_embed, false, 0.1f)) return false;
        // Output geometry + the official aspect_ratio. forward() derives the
        // uv pyramid from `aspect_ratio = img_w / img_h` of the ORIGINAL
        // image, and infer() reuses the same value for fx/fy — so both come
        // from the OUTPUT size, not from the patch-grid input.
        Ho = opts.out_height > 0 ? opts.out_height : H;
        Wo = opts.out_width > 0 ? opts.out_width : W;
        ar_out = (double)Wo / (double)Ho;
        const double ar = ar_out;
        for (int l = 0; l < 5; l++)
            fill_uv(host_uv[l], Wp << l, Hp << l, ar);

        const size_t kNodes = 60000;
        ggml_init_params gp{
            ggml_tensor_overhead() * kNodes +
                ggml_graph_overhead_custom(kNodes, false),
            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;

        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        for (int l = 0; l < 5; l++) {
            in_uv[l] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp << l,
                                          Hp << l, 2, 1);
            ggml_set_input(in_uv[l]);
        }

        ggml_tensor* img = ggml_div(gctx, ggml_sub(gctx, in_images, in_mean),
                                    in_std);
        std::vector<ggml_tensor*> taps;
        ggml_tensor* cls = nullptr;
        if (!encoder_moge(gctx, img, taps, &cls)) {
            log_error("moge2: encoder taps mismatch");
            return false;
        }
        // output_projections: 1x1 per tap, SUMMED
        ggml_tensor* feat = nullptr;
        for (size_t i = 0; i < taps.size(); i++) {
            ggml_tensor* g = ggml_cont(gctx, ggml_permute(
                gctx, ggml_reshape_4d(gctx, taps[i], C, Wp, Hp, 1),
                2, 0, 1, 3));   // {Wp, Hp, C, 1}
            ggml_tensor* pr = conv1x1(gctx, "encproj." + std::to_string(i), g);
            feat = (i == 0) ? pr : ggml_add(gctx, feat, pr);
#ifdef MAPGGML_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i == 0) {
                ggml_set_output(g);
                dbg_moge.push_back(g);
                dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) +
                                         "/cpp_encproj_in0.bin");
            }
#endif
        }
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            for (size_t i = 0; i < taps.size(); i++) {
                ggml_set_output(taps[i]);
                dbg_moge.push_back(taps[i]);
                dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) +
                                         "/cpp_tap" + std::to_string(i) + ".bin");
            }
            ggml_set_output(feat);
            dbg_moge.push_back(feat);
            dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) + "/cpp_encproj.bin");
        }
#endif
        // pyramid: level 0 = [feat | uv0], levels 1..4 = uv only
        std::vector<ggml_tensor*> neck_in(5);
        neck_in[0] = ggml_concat(gctx, feat, in_uv[0], 2);
        for (int l = 1; l < 5; l++) neck_in[l] = in_uv[l];

        std::vector<ggml_tensor*> neck_out;
        if (!conv_stack(gctx, "neck", m->meta.moge_neck, neck_in, neck_out))
            return false;
        std::vector<ggml_tensor*> phead_out, mhead_out;
        if (!conv_stack(gctx, "phead", m->meta.moge_points_head, neck_out,
                        phead_out))
            return false;
        if (!conv_stack(gctx, "mhead", m->meta.moge_mask_head, neck_out,
                        mhead_out))
            return false;
#ifdef MAPGGML_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            for (int l = 0; l < 5; l++) {
                ggml_set_output(neck_out[l]);
                dbg_moge.push_back(neck_out[l]);
                dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) +
                                         "/cpp_neck" + std::to_string(l) + ".bin");
            }
            ggml_set_output(phead_out.back());
            dbg_moge.push_back(phead_out.back());
            dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) + "/cpp_phead_raw.bin");
            ggml_set_output(mhead_out.back());
            dbg_moge.push_back(mhead_out.back());
            dbg_moge_names.push_back(std::string(MAP_DUMP_DIR()) + "/cpp_mhead_raw.bin");
        }
#endif
        // heads live at base*16; the official resizes them to the ORIGINAL
        // image size (img_h, img_w), which is Wo x Ho here
        out_points_raw = ggml_interpolate(gctx, phead_out.back(), Wo, Ho,
                                          phead_out.back()->ne[2], S,
                                          GGML_SCALE_MODE_BILINEAR);
        out_mask_raw = ggml_interpolate(gctx, mhead_out.back(), Wo, Ho,
                                        mhead_out.back()->ne[2], S,
                                        GGML_SCALE_MODE_BILINEAR);
        out_scale = mlp_moge(gctx, "shead", cls, m->meta.moge_scale_dims);
        ggml_set_output(out_points_raw);
        ggml_set_output(out_mask_raw);
        ggml_set_output(out_scale);

        graph = ggml_new_graph_custom(gctx, kNodes, false);
        ggml_build_forward_expand(graph, out_points_raw);
        ggml_build_forward_expand(graph, out_mask_raw);
        ggml_build_forward_expand(graph, out_scale);
        for (ggml_tensor* t : dbg_moge) ggml_build_forward_expand(graph, t);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.handle));
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!ggml_gallocr_alloc_graph(galloc, graph)) {
            log_error("moge2: graph allocation failed");
            return false;
        }
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        for (int l = 0; l < 5; l++)
            ggml_backend_tensor_set(in_uv[l], host_uv[l].data(), 0,
                                    host_uv[l].size() * sizeof(float));
        log_info("graph built: %d nodes (moge2: encoder + neck + 2 heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    // {W, H, ch, S} -> torch (S, H, W, ch)
    static void fetch_perm(ggml_tensor* t, int ch, int S, int H, int W,
                           std::vector<float>& dst) {
        std::vector<float> tmp((size_t)W * H * ch * S);
        ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
        dst.resize((size_t)S * H * W * ch);
        for (int s = 0; s < S; s++)
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    const size_t src = (size_t)w + (size_t)W * h +
                                       (size_t)W * H * ch * s;
                    for (int c = 0; c < ch; c++)
                        dst[(((size_t)s * H + h) * W + w) * ch + c] =
                            tmp[src + (size_t)W * H * c];
                }
    }

    // solve_optimal_focal_shift (moge/utils/geometry_numpy.py): minimize
    // |f * xy/(z+shift) - uv| over shift with the closed-form f. scipy runs
    // MINPACK 'lm' from x0=0 with ftol=1e-3; this is a damped LM on the same
    // scalar residual vector, so the result is the local optimum scipy stops
    // near (difference ~1e-4, gated).
    //
    // The gradient and the Gauss-Newton Hessian are ANALYTIC, not finite
    // differences. The previous FD form (h = 1e-6 on the scalar cost, floored
    // with std::max(..., 1e-12)) was noise-dominated: the second difference of
    // a cost of order 1 is ~H*1e-12 while the cost's own double rounding is
    // ~1e-15, and on some ETH3D images the estimate landed <= 0. The 1e-12
    // floor then turned "no curvature information" into step =
    // -g/(1e-12*(1+lambda)) ~ 1e13; every trial was rejected, lambda ran past
    // 1e12 and the loop broke with `shift` still at 0 — cost ~1000x the
    // optimum and fov_x off by 15-18 deg
    // (benchmarks/results/moge2/fov_diag.json: pipes/DSC_0639 and
    // terrains/DSC_0658; a faithful Python port reproduces both failures on
    // torch's OWN point map, so it is the solver, not the point map).
    // J^T J >= 0 by construction, so the solver can never enter that state;
    // when it is exactly 0 there is no descent direction and the loop stops.
    //
    // With r = f*p - uv, p = xy/(z+shift), f = N/D:
    //   N = sum(p.uv), D = sum(p.p), N' = -sum((p.uv)/(z+shift)),
    //   D' = -2*sum((p.p)/(z+shift)), f' = (N' D - N D')/D^2
    //   dr/dshift = p * (f' - f/(z+shift))
    static double lm_shift(const std::vector<double>& u,
                           const std::vector<double>& v,
                           const std::vector<double>& x,
                           const std::vector<double>& y,
                           const std::vector<double>& z) {
        const size_t n = z.size();
        if (n < 2) return 0.0;
        auto cost = [&](double sh) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                num += px * u[i] + py * v[i];
                den += px * px + py * py;
            }
            const double f = den > 0.0 ? num / den : 0.0;
            double c = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double ex = f * x[i] / d - u[i];
                const double ey = f * y[i] / d - v[i];
                c += ex * ex + ey * ey;
            }
            return 0.5 * c;
        };
        double sh = 0.0;
        double c = cost(sh);
        double lambda = 1e-3;
        for (int it = 0; it < 200; it++) {
            double num = 0.0, den = 0.0, dnum = 0.0, dden = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                const double pu = px * u[i] + py * v[i];
                const double pp = px * px + py * py;
                num += pu;
                den += pp;
                dnum -= pu / d;
                dden -= 2.0 * pp / d;
            }
            if (!(den > 0.0)) break;
            const double f = num / den;
            const double fp = (dnum * den - num * dden) / (den * den);
            double g = 0.0, H = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                const double k = fp - f / d;
                const double rx = f * px - u[i];
                const double ry = f * py - v[i];
                g += k * (px * rx + py * ry);
                H += (px * px + py * py) * k * k;
            }
            if (!(H > 0.0)) break;   // no descent direction left
            const double step = -g / (H + lambda * H);
            if (std::fabs(step) < 1e-14 * (1.0 + std::fabs(sh))) break;
            const double cn = cost(sh + step);
            if (cn < c) {
                const double rel = (c - cn) / std::max(c, 1e-30);
                sh += step;
                c = cn;
                lambda = std::max(lambda * 0.1, 1e-12);
                if (rel < 1e-14) break;
            } else {
                lambda *= 10.0;
                if (lambda > 1e12) break;
            }
        }
        return sh;
    }

    // ---------- inference ----------
    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t1 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be.handle, graph);
        const auto t2 = std::chrono::steady_clock::now();
        out.timing_ms["build_graphs"] = build_ms;
        out.timing_ms["input_upload"] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.timing_ms["graph_compute"] =
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        out.timing_ms["inference_total"] =
            std::chrono::duration<double, std::milli>(t2 - t0).count();
#ifdef MAPGGML_ENABLE_DUMP
        for (size_t i = 0; i < dbg_moge.size(); i++) {
            ggml_tensor* t = dbg_moge[i];
            const size_t ne = (size_t)ggml_nelements(t);
            std::vector<float> tmp(ne);
            if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> h16(ne);
                ggml_backend_tensor_get(t, h16.data(), 0, ne * sizeof(ggml_fp16_t));
                for (size_t j = 0; j < ne; j++) tmp[j] = ggml_fp16_to_fp32(h16[j]);
            } else {
                ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(float));
            }
            FILE* fp = fopen(dbg_moge_names[i].c_str(), "wb");
            if (fp) { fwrite(tmp.data(), 4, tmp.size(), fp); fclose(fp); }
            log_info("dumped %s", dbg_moge_names[i].c_str());
        }
#endif
        std::vector<float> pts, msk;
        fetch_perm(out_points_raw, 3, S, Ho, Wo, pts);  // (S,Ho,Wo,3) raw
        fetch_perm(out_mask_raw, 1, S, Ho, Wo, msk);    // (S,Ho,Wo) logits
        float sc = 0.0f;
        ggml_backend_tensor_get(out_scale, &sc, 0, sizeof(float));

        const size_t np = (size_t)Ho * Wo;
        // remap_output + sigmoid mask (host, fp32 like the official infer)
        std::vector<float> points(pts.size());
        const std::string& remap = m->meta.moge_remap_output;
        for (size_t i = 0; i < np; i++) {
            const float rx = pts[3 * i + 0], ry = pts[3 * i + 1],
                        rz = pts[3 * i + 2];
            if (remap == "linear") {
                points[3 * i + 0] = rx; points[3 * i + 1] = ry;
                points[3 * i + 2] = rz;
            } else if (remap == "sinh") {
                points[3 * i + 0] = std::sinh(rx); points[3 * i + 1] = std::sinh(ry);
                points[3 * i + 2] = std::sinh(rz);
            } else if (remap == "exp") {
                const float ez = std::exp(rz);
                points[3 * i + 0] = rx * ez; points[3 * i + 1] = ry * ez;
                points[3 * i + 2] = ez;
            } else {  // sinh_exp
                const float ez = std::exp(rz);
                points[3 * i + 0] = std::sinh(rx); points[3 * i + 1] = std::sinh(ry);
                points[3 * i + 2] = ez;
            }
        }
        std::vector<uint8_t> mask_bin(np, 0);
        for (size_t i = 0; i < np; i++) {
            const float p = 1.0f / (1.0f + std::exp(-msk[i]));
            mask_bin[i] = p > 0.5f ? 1 : 0;
        }

        // recover_focal_shift on a 64x64 nearest downsample (torch nearest:
        // src = min(floor(dst * in/out), in-1))
        const int LW = 64, LH = 64;
        const double ar = ar_out;
        const double span_x = ar / std::sqrt(1.0 + ar * ar);
        const double span_y = 1.0 / std::sqrt(1.0 + ar * ar);
        std::vector<double> u, v, px, py, pz;
        for (int dy = 0; dy < LH; dy++) {
            const int sy = std::min((int)std::floor(dy * (double)Ho / LH), Ho - 1);
            for (int dx = 0; dx < LW; dx++) {
                const int sx = std::min((int)std::floor(dx * (double)Wo / LW), Wo - 1);
                const size_t i = (size_t)sy * Wo + sx;
                if (!mask_bin[i]) continue;
                // normalized_view_plane_uv at the OUTPUT resolution
                // (torch.linspace(-s*(n-1)/n, s*(n-1)/n, n))
                const double uu = -span_x * (double)(Wo - 1) / Wo +
                                  2.0 * span_x * (double)sx / Wo;
                const double vv = -span_y * (double)(Ho - 1) / Ho +
                                  2.0 * span_y * (double)sy / Ho;
                u.push_back(uu); v.push_back(vv);
                px.push_back(points[3 * i + 0]);
                py.push_back(points[3 * i + 1]);
                pz.push_back(points[3 * i + 2]);
            }
        }
        double focal = 1.0, shift = 0.0;
        if (u.size() >= 2) {
            shift = lm_shift(u, v, px, py, pz);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < u.size(); i++) {
                const double d = pz[i] + shift;
                const double qx = px[i] / d, qy = py[i] / d;
                num += qx * u[i] + qy * v[i];
                den += qx * qx + qy * qy;
            }
            focal = den > 0.0 ? num / den : 1.0;
        }
        const double fx = focal / 2.0 * std::sqrt(1.0 + ar * ar) / ar;
        const double fy = focal / 2.0 * std::sqrt(1.0 + ar * ar);
        const double cx = 0.5, cy = 0.5;

        // depth = z + shift, then force_projection rebuilds the point map
        std::vector<float> depth(np);
        for (size_t i = 0; i < np; i++)
            depth[i] = (float)(points[3 * i + 2] + shift);
        const float metric = std::exp(sc);
        out.local_points.resize((size_t)S * np * 3);
        out.depth.resize((size_t)S * np);
        out.mask.resize((size_t)S * np);
        for (int s = 0; s < S; s++) {
            for (int y = 0; y < Ho; y++) {
                const double vcoord = ((double)y + 0.5) / (double)Ho;
                for (int x = 0; x < Wo; x++) {
                    const double ucoord = ((double)x + 0.5) / (double)Wo;
                    const size_t i = (size_t)s * np + (size_t)y * Wo + x;
                    const double d = depth[i];
                    const size_t o = i * 3;
                    out.local_points[o + 0] = (float)((ucoord - cx) / fx * d * metric);
                    out.local_points[o + 1] = (float)((vcoord - cy) / fy * d * metric);
                    out.local_points[o + 2] = (float)(d * metric);
                    out.depth[i] = (float)(d * metric);
                    out.mask[i] = mask_bin[i] ? 1.0f : 0.0f;
                }
            }
        }
        out.intrinsics.assign(9, 0.0f);
        out.intrinsics[0] = (float)fx;
        out.intrinsics[4] = (float)fy;
        out.intrinsics[2] = (float)cx;
        out.intrinsics[5] = (float)cy;
        out.intrinsics[8] = 1.0f;
        out.metric_scale = metric;
        out.out_h = Ho;
        out.out_w = Wo;
        return true;
    }
};

static RegisterBuilder g_reg_moge2(
    "moge2", [] {
        return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::MoGe2Impl());
    });

std::unique_ptr<IGraphBuilder> create_builder(const std::string& arch) {
    auto& reg = builder_registry();
    auto it = reg.find(arch);
    if (it == reg.end()) {
        std::string known;
        for (const auto& [k, _] : reg) known += (known.empty() ? "" : ", ") + k;
        log_error("unknown architecture '%s' (registered: %s)", arch.c_str(),
                  known.c_str());
        return nullptr;
    }
    return it->second();
}

VGGTRuntime::VGGTRuntime(const GGUFModel& model, Backend backend, int n_views,
                         int height, int width, const RuntimeOptions& opts)
    : s_(n_views), h_(height), w_(width) {
    impl_.reset(dynamic_cast<Impl*>(
        create_builder(model.meta.architecture).release()));
    if (!impl_) {
        // create_builder already logs unknown architectures; this catches a
        // builder registered under the right key but not derived from Impl
        // (the shared-component base every builder must go through)
        log_error("builder for '%s' does not derive VGGTRuntime::Impl",
                  model.meta.architecture.c_str());
        return;
    }
    if (!impl_->init(model, backend, n_views, height, width, opts)) {
        impl_.reset();
    }
}

VGGTRuntime::VGGTRuntime(const VGGTRuntime& weights, int n_views, int height,
                         int width, const RuntimeOptions& opts)
    : s_(n_views), h_(height), w_(width) {
    if (!weights.impl_) {
        log_error("shared-weights runtime: the source runtime is invalid");
        return;
    }
    const Impl& src = *weights.impl_;
    impl_.reset(dynamic_cast<Impl*>(
        create_builder(src.m->meta.architecture).release()));
    if (!impl_) return;
    impl_->weights_from = &src;
    if (!impl_->init(*src.m, src.be, n_views, height, width, opts)) {
        impl_.reset();
    }
}

bool VGGTRuntime::run(const float* images_f32, VGGTOutputs& out) {
    if (!impl_ || !impl_->graph) return false;
    return impl_->run(images_f32, out);
}

// Out-of-line so translation units holding only the hpp (e.g. the test
// binary) can destroy the runtime; ~Impl does the actual cleanup.
VGGTRuntime::~VGGTRuntime() = default;

}  // namespace mapggml
