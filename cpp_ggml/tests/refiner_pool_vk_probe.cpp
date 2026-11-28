// lev14 Gap1 S2 (patch 0017): ADVERSARIAL probe for ggml_vk_refiner_pool
// (tests-only, no ggml change). Not part of CMake; compile by hand:
//   g++ -O2 -std=c++17 -I third_party/ggml/include tests/refiner_pool_vk_probe.cpp \
//       -o /tmp/refiner_pool_vk_probe -L build-vulkan/lib \
//       -lggml -lggml-base -lggml-vulkan -Wl,-rpath,$PWD/build-vulkan/lib
//
// LAYOUT (iron rule #4, both sides verbatim; all flat I32):
//   bins    {N0}        t = r*W + c: raw bin - bmin (device: ggml_vk_refiner_bins)
//   out_xyz {3, cap}    3*s + {0,1,2} = {r>>1, c>>1, z>>1} of child slot s
//   out_cnt {cap}       s -> #pool members
//   out_pidx{8, cap}    s*8 + k -> parent slot at
//            (2*r2 + ((k>>2)&1), 2*c2 + ((k>>1)&1), 2*z2 + (k&1)) or sentinel
//   da      {Hc*Wc*zdomc} cell (r2*Wc + c2)*zdomc + z2 -> slot, INT_MAX = empty
//     with Hc, Wc = child REACHABLE dims: rh[0] = H, rh[l+1] = ceil(rh[l]/2)
//     (same for W; == Hl/Wl for even grids such as 512)
//     (patch 0018: ONE table — first-toucher index during claim/reduce, slot
//     after emit; becomes the NEXT level's da_p)
//
// HOST TWIN: an INDEPENDENT implementation — a hashmap keyed by (r, c, z)
// (the official FlexGEMM semantics), first-touch order by parent index —
// not a copy of the runtime's direct-address table.
//
// Why adversarial (pitfall #38: benign data hides branches): real frames never
// exercise the branches below, each of which would silently pass a random
// 512x512 probe:
//   zdom drop     z>>1 >= zdomc parents are dropped (span near the hard cap)
//   zdomp bound   level-0 parents with z >= zdom[0] (hard cap 1024) exist and
//                 are pooled, but find_slot rejects them -> sentinel members
//   odd parent    518x518 -> level 1 = 259 rows: nr = 2*r2+1 reaches Hp
//   chain        l0 = 2..4 read the previous level's out_xyz / out_cnt / da;
//                 the INT_MAX fill is what makes unclaimed cells "absent"
//   stale slots  the CHAIN (ggml_vk_refiner_pool_chain) dispatches the full
//                 bound N0 at every level; parents t >= parent n_alive are
//                 leftovers of an EARLIER chain on the same buffers. Each
//                 chain case runs TWICE on one set of buffers (second pass:
//                 different depth field), so every level sees real stale
//                 coordinates + counts from the pass before
// PASS requires n, xyz, cnt and all 8 member indices to equal the twin at
// EVERY chained level.

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include "ggml-vk-refiner.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

static uint64_t g_xs = 0x243F6A8885A308D3ull;
static uint32_t urand() {
    g_xs ^= g_xs >> 12; g_xs ^= g_xs << 25; g_xs ^= g_xs >> 27;
    return (uint32_t)((g_xs * 0x2545F4914F6CDD1Dull) >> 32);
}

// ---------------------------------------------------------------- host twin
struct Twin {
    int H = 0, W = 0, Hl[5], Wl[5], rh[5], rw[5], zdom[5], n_alive[5];
    std::vector<int> bins;
    std::vector<int> r[5], c[5], z[5];
    std::vector<int> cnt[4];          // pool_cnt per level l+1 (snapshot)
    std::vector<int> pidx[4][8];       // pool member slots per level l+1
    std::unordered_map<int64_t, int> tbl[5];  // (r, c, z) -> slot, levels 1..4

    void init(const std::vector<int>& raw, int H_, int W_) {
        H = H_; W = W_;
        int bmin = INT_MAX, bmax = INT_MIN;
        for (int b : raw) { bmin = std::min(bmin, b); bmax = std::max(bmax, b); }
        const int span = bmax - bmin;
        for (int l = 0; l < 5; l++) {
            Hl[l] = H >> l; Wl[l] = W >> l;
            // reachable coords compound: an odd parent dim leaves child coords
            // one past the Hl grid, and that excess halves down the levels
            rh[l] = l == 0 ? H : (rh[l - 1] + 1) / 2;
            rw[l] = l == 0 ? W : (rw[l - 1] + 1) / 2;
            zdom[l] = std::min(1024, (span >> l) + 1);
        }
        n_alive[0] = H * W;
        bins.resize(n_alive[0]);
        for (int t = 0; t < n_alive[0]; t++) {
            bins[t] = raw[t] - bmin;
            r[0].push_back(t / W); c[0].push_back(t % W); z[0].push_back(bins[t]);
        }
    }
    int find_slot(int l, int rr, int cc, int zz) const {
        if (rr < 0 || rr >= Hl[l] || cc < 0 || cc >= Wl[l] || zz < 0 || zz >= zdom[l]) return -1;
        if (l == 0) return bins[rr * W + cc] == zz ? rr * W + cc : -1;
        const auto it = tbl[l].find(((int64_t)rr * rw[l] + cc) * zdom[l] + zz);
        return it == tbl[l].end() ? -1 : it->second;
    }
    // one pool iteration: parents level l -> child slots level l+1 + members
    void pool(int l, int sentinel) {
        n_alive[l + 1] = 0;
        r[l + 1].clear(); c[l + 1].clear(); z[l + 1].clear();
        tbl[l + 1].clear();
        cnt[l].clear();
        for (int t = 0; t < n_alive[l]; t++) {
            const int r2 = r[l][t] >> 1, c2 = c[l][t] >> 1, z2 = z[l][t] >> 1;
            if (z2 >= zdom[l + 1]) continue;
            // cell key: pitch = the child's reachable width rw[l+1] (the key is
            // unique as long as rw[l+1] > max c2, which holds by construction)
            const int64_t k = ((int64_t)r2 * rw[l + 1] + c2) * zdom[l + 1] + z2;
            const auto it = tbl[l + 1].find(k);
            if (it == tbl[l + 1].end()) {
                const int slot = n_alive[l + 1]++;
                tbl[l + 1][k] = slot;
                r[l + 1].push_back(r2); c[l + 1].push_back(c2); z[l + 1].push_back(z2);
                cnt[l].push_back(1);
            } else {
                cnt[l][it->second]++;
            }
        }
        for (int t = 0; t < n_alive[l + 1]; t++) {
            for (int k = 0; k < 8; k++) {
                const int hit = find_slot(l, r[l + 1][t] * 2 + ((k >> 2) & 1),
                                          c[l + 1][t] * 2 + ((k >> 1) & 1),
                                          z[l + 1][t] * 2 + (k & 1));
                pidx[l][k].resize(n_alive[l + 1]);
                pidx[l][k][t] = hit >= 0 ? hit : sentinel;
            }
        }
    }
};

// ------------------------------------------------------------- device side
struct Dev {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor*> ts;
    Dev() { ctx = ggml_init({ggml_tensor_overhead() * 128, nullptr, true}); }
    ~Dev() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
    ggml_tensor* add(enum ggml_type ty, int64_t ne) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, ty, ne);
        ts.push_back(t);
        return t;
    }
    bool alloc(ggml_backend_t be) {  // dedicated buffer (pitfall #16)
        size_t need = 0;
        for (ggml_tensor* t : ts) need += (ggml_nbytes(t) + 255) & ~(size_t)255;
        buf = ggml_backend_alloc_buffer(be, need);
        if (!buf) return false;
        char* base = (char*)ggml_backend_buffer_get_base(buf);
        size_t off = 0;
        for (ggml_tensor* t : ts) {
            ggml_backend_tensor_alloc(buf, t, base + off);
            off += (ggml_nbytes(t) + 255) & ~(size_t)255;
        }
        return true;
    }
};

struct Level {
    std::unique_ptr<Dev> dev;
    ggml_tensor* da = nullptr;
    ggml_tensor *xyz = nullptr, *cnt = nullptr, *pidx = nullptr, *n = nullptr;
};

// descriptor set of one pooled level as the chain API sees it (outputs only)
struct Lv {
    ggml_tensor *da = nullptr, *xyz = nullptr, *cnt = nullptr, *pidx = nullptr, *n = nullptr;
    void bind(ggml_vk_refiner_chain_level& L) const { L.da = da; L.out_xyz = xyz; L.out_cnt = cnt; L.out_pidx = pidx; L.out_n = n; }
};

// fill the chain params from the twin (the runtime fills the same fields from
// its Hl/Wl/reachable-dims tables and the zdom it derived from {bmin, bmax})
static void chain_params(const Twin& tw, ggml_vk_refiner_chain_params& cp, const int sentinel[4]) {
    cp = {};
    cp.N0 = tw.H * tw.W;
    cp.H = tw.H; cp.W = tw.W;
    for (int l = 0; l < 5; l++) { cp.Hl[l] = tw.Hl[l]; cp.Wl[l] = tw.Wl[l]; cp.Rh[l] = tw.rh[l]; cp.Rw[l] = tw.rw[l]; cp.zdom[l] = tw.zdom[l]; }
    for (int l = 0; l < 4; l++) cp.sentinel[l] = sentinel[l];
}

// run ONE pooled level (parents l0-1 -> children l0) on the device via the
// single-level API (exact parent count n, every parent alive).
//   bins_dev: level-0 bins (l0 == 1) | prev: previous Level (l0 >= 2)
static bool run_level(ggml_backend_t be, const Twin& tw, int l0, const ggml_tensor* bins_dev,
                       const std::unique_ptr<Level>& prev, int n_parents, int sentinel,
                       Level& out) {
    out.dev = std::make_unique<Dev>();
    Dev& d = *out.dev;
    const int nb = (n_parents + 255) / 256;
    const int64_t cells = (int64_t)((tw.rh[l0 - 1] + 1) / 2) * ((tw.rw[l0 - 1] + 1) / 2) * tw.zdom[l0];
    ggml_tensor* da = d.add(GGML_TYPE_I32, cells);
    ggml_tensor* flags = d.add(GGML_TYPE_I32, n_parents);
    ggml_tensor* bsum = d.add(GGML_TYPE_I32, nb);
    ggml_tensor* boff = d.add(GGML_TYPE_I32, nb + 1);
    out.xyz = d.add(GGML_TYPE_I32, (int64_t)3 * n_parents);
    out.cnt = d.add(GGML_TYPE_I32, n_parents);
    out.pidx = d.add(GGML_TYPE_I32, (int64_t)8 * n_parents);
    out.n = d.add(GGML_TYPE_I32, 1);
    if (!d.alloc(be)) { fprintf(stderr, "  device alloc failed\n"); return false; }

    ggml_vk_refiner_pool_params prm{};
    prm.n = n_parents;
    prm.l0 = l0;
    prm.H = tw.Hl[0]; prm.W = tw.Wl[0];
    prm.Hp = tw.Hl[l0 - 1]; prm.Wp = tw.Wl[l0 - 1]; prm.zdomp = tw.zdom[l0 - 1];
    prm.zdomc = tw.zdom[l0];
    prm.Rp = tw.rh[l0 - 1];
    prm.Cp = tw.rw[l0 - 1];
    prm.sentinel = sentinel;
    if (l0 == 1) {
        ggml_vk_refiner_pool(be, bins_dev, nullptr, da, flags, nullptr, bsum, boff,
                             out.xyz, out.cnt, out.pidx, out.n, nullptr, &prm);
    } else {
        ggml_vk_refiner_pool(be, bins_dev, prev->xyz, da, flags, prev->da, bsum, boff,
                             out.xyz, out.cnt, out.pidx, out.n, nullptr, &prm);
    }
    out.da = da;
    return true;
}

// compare one level against the twin; returns #mismatches (n included)
static size_t cmp_level(const ggml_backend_t be, const Level& L, const Twin& tw, int l,
                        const char* name, int* n_out) {
    int dn = -1;
    ggml_backend_tensor_get(L.n, &dn, 0, sizeof(int));
    *n_out = dn;
    const int hn = tw.n_alive[l + 1];
    const int cn = (dn >= 0 && dn <= tw.n_alive[l]) ? std::min(dn, hn) : 0;
    std::vector<int> xyz((size_t)3 * cn), cnt(cn), px((size_t)8 * cn);
    if (cn > 0) {
        ggml_backend_tensor_get(L.xyz, xyz.data(), 0, xyz.size() * sizeof(int));
        ggml_backend_tensor_get(L.cnt, cnt.data(), 0, cnt.size() * sizeof(int));
        ggml_backend_tensor_get(L.pidx, px.data(), 0, px.size() * sizeof(int));
    }
    size_t bad = (dn != hn) ? 1 : 0;
    int first = -1;
    std::string what;
    for (int s = 0; s < cn; s++) {
        const int hx[3] = {tw.r[l + 1][s], tw.c[l + 1][s], tw.z[l + 1][s]};
        for (int i = 0; i < 3; i++)
            if (xyz[(size_t)3 * s + i] != hx[i]) {
                if (first < 0) { first = s; what = "xyz[" + std::to_string(i) + "]"; }
                bad++;
            }
        if (cnt[s] != tw.cnt[l][s]) {
            if (first < 0) { first = s; what = "cnt"; }
            bad++;
        }
        for (int k = 0; k < 8; k++)
            if (px[(size_t)8 * s + k] != tw.pidx[l][k][s]) {
                if (first < 0) { first = s; what = "pidx k=" + std::to_string(k); }
                bad++;
            }
    }
    printf("    L%d->%d n dev=%d host=%d members(sum)=%d mismatch=%zu %s\n", l, l + 1, dn, hn,
           [&] { int s = 0; for (int v : tw.cnt[l]) s += v; return s; }(), bad,
           bad == 0 ? "PASS" : "FAIL");
    if (bad && first >= 0)
        printf("      first mismatch slot=%d (%s): dev xyz={%d,%d,%d} cnt=%d\n", first,
               what.c_str(), xyz[(size_t)3 * first], xyz[(size_t)3 * first + 1],
               xyz[(size_t)3 * first + 2], cnt[first]);
    return bad;
}

// a full case: bins on device + `depth` chained pool levels
static bool run_case(ggml_backend_t be, const char* name, int H, int W,
                     const std::vector<int>& raw, int depth) {
    Twin tw;
    tw.init(raw, H, W);
    printf("  %-22s HxW=%dx%d n=%d zdom=%d,%d,%d,%d,%d\n", name, H, W, H * W, tw.zdom[0],
           tw.zdom[1], tw.zdom[2], tw.zdom[3], tw.zdom[4]);
    size_t bad = 0;

    // level-0 bins on device (exact: raw <= 4000 -> raw/256*256 is exact)
    Dev d0;
    const int N0 = H * W;
    ggml_tensor* ld = d0.add(GGML_TYPE_F32, N0);
    ggml_tensor* bins = d0.add(GGML_TYPE_I32, N0);
    ggml_tensor* mm = d0.add(GGML_TYPE_I32, 2);
    if (!d0.alloc(be)) { fprintf(stderr, "  device alloc failed\n"); return false; }
    std::vector<float> vld(N0);
    for (int t = 0; t < N0; t++) vld[t] = (float)raw[t] / 256.0f;
    int iv[2] = {INT32_MAX, INT32_MIN};
    ggml_backend_tensor_set(ld, vld.data(), 0, N0 * sizeof(float));
    ggml_backend_tensor_set(mm, iv, 0, 2 * sizeof(int));
    ggml_vk_refiner_bins(be, ld, bins, mm);

    std::unique_ptr<Level> prev;
    for (int l0 = 1; l0 <= depth; l0++) {
        tw.pool(l0 - 1, l0 == 1 ? N0 : 1000000 + l0);  // sentinel: distinct per level
        auto cur = std::make_unique<Level>();
        if (!run_level(be, tw, l0, bins, prev, tw.n_alive[l0 - 1], l0 == 1 ? N0 : 1000000 + l0, *cur))
            return false;
        int dn = 0;
        bad += cmp_level(be, *cur, tw, l0 - 1, name, &dn);
        prev = std::move(cur);
    }
    return bad == 0;
}

// S4 (patch 0019): the index FILL on the chain's outputs. Host twin = the
// loops of fill_refiner_indices (src/vggt_graph.cpp) written against the
// twin's find_slot / slot coords; cap[l] is the sentinel of level l
// (gb_caps) and every array is padded to capacity exactly like the host.
// Adversarial parts: capacities carry a non-empty padding tail, and every
// output tensor is POISONED before the fill so an unwritten element (a
// kernel that skips the tail, a wrong dispatch bound) cannot pass as zero.
struct FillTwin {
    std::vector<int> conv[5];                 // [l] {cap[l]*27} ([0]: N0*27)
    std::vector<int> pool[4][8], up[4], cond;
    std::vector<float> pinv[4], feat;
};

static void fill_twin(const Twin& tw, const std::vector<float>& vld,
                      const std::vector<float>& rx, const std::vector<float>& ry,
                      const int cap[5], int Wp, FillTwin& f) {
    const int N0 = tw.H * tw.W;
    const auto fs = [&](int l, int r, int c, int z, int s) {
        const int hit = tw.find_slot(l, r, c, z);
        return hit >= 0 ? hit : s;
    };
    for (int l = 1; l < 5; l++) {
        for (int k = 0; k < 8; k++) {
            auto& v = f.pool[l - 1][k];
            v.assign(cap[l], cap[l - 1]);
            for (int t = 0; t < tw.n_alive[l]; t++)
                v[t] = fs(l - 1, tw.r[l][t] * 2 + ((k >> 2) & 1),
                          tw.c[l][t] * 2 + ((k >> 1) & 1), tw.z[l][t] * 2 + (k & 1), cap[l - 1]);
        }
    }
    f.conv[0].assign((size_t)N0 * 27, 0);
    for (int t = 0; t < N0; t++) {
        const int r = t / tw.W, c = t % tw.W, z = tw.bins[t];
        for (int k = 0; k < 27; k++) {
            const int r2 = r + k / 9 - 1, c2 = c + (k / 3) % 3 - 1, z2 = z + k % 3 - 1;
            int hit = -1;
            if (r2 >= 0 && r2 < tw.H && c2 >= 0 && c2 < tw.W && z2 >= 0) {
                const int p2 = r2 * tw.W + c2;
                if (tw.bins[p2] == z2) hit = p2;
            }
            f.conv[0][(size_t)t * 27 + k] = hit >= 0 ? hit : N0;
        }
    }
    for (int l = 1; l < 5; l++) {
        auto& v = f.conv[l];
        v.assign((size_t)cap[l] * 27, cap[l]);
        for (int t = 0; t < tw.n_alive[l]; t++)
            for (int k = 0; k < 27; k++)
                v[(size_t)t * 27 + k] = fs(l, tw.r[l][t] + k / 9 - 1,
                                           tw.c[l][t] + (k / 3) % 3 - 1,
                                           tw.z[l][t] + k % 3 - 1, cap[l]);
    }
    for (int i = 0; i < 4; i++) {
        const int lt = 3 - i, ls = lt + 1;
        auto& v = f.up[i];
        v.assign(cap[lt], cap[ls]);
        for (int t = 0; t < tw.n_alive[lt]; t++)
            v[t] = fs(ls, tw.r[lt][t] >> 1, tw.c[lt][t] >> 1, tw.z[lt][t] >> 1, cap[ls]);
    }
    // the host's pool_cnt is SHARED across levels: read after the whole pool
    // loop it holds the count of the last level whose live set reaches t
    std::vector<int> shared(N0, 0);
    for (int l = 0; l < 4; l++)
        for (int t = 0; t < tw.n_alive[l + 1]; t++) shared[t] = tw.cnt[l][t];
    for (int l = 1; l < 5; l++) {
        auto& v = f.pinv[l - 1];
        v.assign(cap[l], 0.0f);
        for (int t = 0; t < tw.n_alive[l]; t++) v[t] = 1.0f / (float)shared[t];
    }
    f.cond.assign(cap[4], 0);
    for (int t = 0; t < tw.n_alive[4]; t++) f.cond[t] = tw.c[4][t] + Wp * tw.r[4][t];
    f.feat.assign((size_t)3 * N0, 0.0f);
    for (int n = 0; n < N0; n++) {
        f.feat[(size_t)3 * n + 0] = rx[n];
        f.feat[(size_t)3 * n + 1] = ry[n];
        f.feat[(size_t)3 * n + 2] = vld[n];
    }
}

template <typename T>
static size_t cmp_arr(const ggml_backend_t be, const ggml_tensor* t, const std::vector<T>& ref,
                      const char* what, int* first) {
    std::vector<T> got(ref.size());
    ggml_backend_tensor_get(t, got.data(), 0, ref.size() * sizeof(T));
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); i++)
        if (got[i] != ref[i]) {
            if (*first < 0) {
                *first = (int)i;
                if constexpr (std::is_same<T, float>::value)
                    printf("      %s first mismatch @%zu: dev=%.9g host=%.9g\n", what, i, (double)got[i], (double)ref[i]);
                else
                    printf("      %s first mismatch @%zu: dev=%d host=%d\n", what, i, (int)got[i], (int)ref[i]);
            }
            bad++;
        }
    return bad;
}

static void poison(const ggml_backend_t be, ggml_tensor* t) {
    std::vector<unsigned char> p(ggml_nbytes(t), 0x5A);
    ggml_backend_tensor_set(t, p.data(), 0, p.size());
}

// run ggml_vk_refiner_fill on the chain's buffers and compare all 47 output
// arrays element-by-element (ints exact, floats bit-exact) against the twin
static size_t run_fill(ggml_backend_t be, const Twin& tw, const ggml_tensor* bins,
                       const ggml_tensor* ld, ggml_tensor* pcnt, const Lv* lv,
                       const ggml_vk_refiner_chain_params& cp, const int cap[5]) {
    const int N0 = tw.H * tw.W;
    Dev d;
    ggml_tensor* rays = d.add(GGML_TYPE_F32, (int64_t)3 * N0);
    ggml_tensor* conv[5];
    ggml_tensor* pool[4][8];
    ggml_tensor* pinv[4];
    ggml_tensor* up[4];
    conv[0] = d.add(GGML_TYPE_I32, (int64_t)N0 * 27);
    for (int l = 1; l < 5; l++) {
        conv[l] = d.add(GGML_TYPE_I32, (int64_t)cap[l] * 27);
        for (int k = 0; k < 8; k++) pool[l - 1][k] = d.add(GGML_TYPE_I32, cap[l]);
        pinv[l - 1] = d.add(GGML_TYPE_F32, cap[l]);
    }
    for (int i = 0; i < 4; i++) up[i] = d.add(GGML_TYPE_I32, cap[3 - i]);
    ggml_tensor* cond = d.add(GGML_TYPE_I32, cap[4]);
    ggml_tensor* feat = d.add(GGML_TYPE_F32, (int64_t)3 * N0);
    if (!d.alloc(be)) { fprintf(stderr, "  device alloc failed\n"); return 1; }

    // point-head planes: x = plane 0, y = plane 1, plane 2 unused (garbage)
    std::vector<float> vrx(N0), vry(N0), vrays((size_t)3 * N0);
    for (int t = 0; t < N0; t++) {
        vrx[t] = (float)(int)(urand() % 2001 - 1000) / 64.0f;
        vry[t] = (float)(int)(urand() % 2001 - 1000) / 128.0f;
        vrays[t] = vrx[t]; vrays[N0 + t] = vry[t]; vrays[2 * N0 + t] = -12345.0f;
    }
    ggml_backend_tensor_set(rays, vrays.data(), 0, vrays.size() * sizeof(float));
    poison(be, conv[0]);
    poison(be, cond);
    poison(be, feat);
    for (int l = 1; l < 5; l++) {
        poison(be, conv[l]); poison(be, pinv[l - 1]);
        for (int k = 0; k < 8; k++) poison(be, pool[l - 1][k]);
        poison(be, up[l - 1]);
    }

    ggml_vk_refiner_fill_io f = {};
    f.bins = bins; f.pcnt = pcnt; f.rays = rays; f.ld = ld;
    f.out_cond = cond; f.out_feat = feat;
    for (int l = 0; l < 5; l++) {
        f.Hl[l] = cp.Hl[l]; f.Wl[l] = cp.Wl[l]; f.Rw[l] = cp.Rw[l]; f.zdom[l] = cp.zdom[l];
        f.cap[l] = cap[l];
        f.out_conv[l] = conv[l];
    }
    f.N0 = N0; f.H = tw.H; f.W = tw.W; f.Wp = tw.Wl[4];
    for (int l0 = 0; l0 < 4; l0++) lv[l0].bind(f.lv[l0]);
    f.n_alive[0] = N0;
    for (int l = 1; l < 5; l++) {
        // the live counts come from the DEVICE (out_n), as the runtime does
        ggml_backend_tensor_get(lv[l - 1].n, &f.n_alive[l], 0, sizeof(int));
        if (f.n_alive[l] < 0 || f.n_alive[l] > cap[l]) { printf("    FILL: n_alive[%d]=%d out of range FAIL\n", l, f.n_alive[l]); return 1; }
        f.out_pinv[l - 1] = pinv[l - 1];
        for (int k = 0; k < 8; k++) f.out_pool[l - 1][k] = pool[l - 1][k];
    }
    for (int i = 0; i < 4; i++) f.out_up[i] = up[i];
    ggml_vk_refiner_fill(be, &f);

    std::vector<float> vld(N0);
    ggml_backend_tensor_get(ld, vld.data(), 0, N0 * sizeof(float));
    FillTwin h;
    fill_twin(tw, vld, vrx, vry, cap, f.Wp, h);
    size_t bad = 0;
    int first = -1;
    const auto rep = [&](size_t b, const char* w) { if (b) printf("      %s: %zu mismatches\n", w, b); bad += b; return b; };
    rep(cmp_arr(be, conv[0], h.conv[0], "conv0", &first), "conv0");
    for (int l = 1; l < 5; l++) {
        const std::string cn = "conv" + std::to_string(l);
        rep(cmp_arr(be, conv[l], h.conv[l], cn.c_str(), &first), cn.c_str());
        const std::string pn = "pinv" + std::to_string(l);
        rep(cmp_arr(be, pinv[l - 1], h.pinv[l - 1], pn.c_str(), &first), pn.c_str());
        size_t pb = 0;
        for (int k = 0; k < 8; k++) {
            const std::string nn = "pool" + std::to_string(l) + " k=" + std::to_string(k);
            pb += cmp_arr(be, pool[l - 1][k], h.pool[l - 1][k], nn.c_str(), &first);
        }
        rep(pb, ("pool" + std::to_string(l)).c_str());
    }
    for (int i = 0; i < 4; i++) {
        const std::string un = "up" + std::to_string(i);
        rep(cmp_arr(be, up[i], h.up[i], un.c_str(), &first), un.c_str());
    }
    rep(cmp_arr(be, cond, h.cond, "cond", &first), "cond");
    rep(cmp_arr(be, feat, h.feat, "feat", &first), "feat");
    printf("    FILL n_alive=%d,%d,%d,%d cap=%d,%d,%d,%d mismatch=%zu %s\n", f.n_alive[1],
           f.n_alive[2], f.n_alive[3], f.n_alive[4], cap[1], cap[2], cap[3], cap[4], bad,
           bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// the CHAIN API on one set of buffers, `passes` depth fields in a row (the
// 2nd+ passes exercise stale slots: every level dispatches the full N0 while
// the parent's live count is data-dependent). Returns false on alloc failure.
static bool run_chain(ggml_backend_t be, const char* name, int H, int W,
                      const std::vector<std::vector<int>>& raws, int depth) {
    const int N0 = H * W;
    printf("  %-22s CHAIN HxW=%dx%d n=%d depth=%d passes=%zu\n", name, H, W, N0, depth, raws.size());
    bool ok = true;
    // one set of buffers, tables at the hard cap (the runtime's layout)
    std::unique_ptr<Dev> d = std::make_unique<Dev>();
    Lv lv[4];
    for (int l = 1; l <= 4; l++) {  // the chain always runs all four levels
        const int64_t cells = (int64_t)((H + (1 << l) - 1) >> l) * ((W + (1 << l) - 1) >> l) * 1024;
        lv[l - 1].da = d->add(GGML_TYPE_I32, cells);
        lv[l - 1].xyz = d->add(GGML_TYPE_I32, (int64_t)3 * N0);
        lv[l - 1].cnt = d->add(GGML_TYPE_I32, N0);
        lv[l - 1].pidx = d->add(GGML_TYPE_I32, (int64_t)8 * N0);
        lv[l - 1].n = d->add(GGML_TYPE_I32, 1);
    }
    const int nb = (N0 + 255) / 256;
    ggml_tensor* ld = d->add(GGML_TYPE_F32, N0);
    ggml_tensor* bins = d->add(GGML_TYPE_I32, N0);
    ggml_tensor* mm = d->add(GGML_TYPE_I32, 2);
    ggml_tensor* bsum = d->add(GGML_TYPE_I32, nb);
    ggml_tensor* boff = d->add(GGML_TYPE_I32, nb + 1);
    ggml_tensor* flags = d->add(GGML_TYPE_I32, N0);
    ggml_tensor* pcnt = d->add(GGML_TYPE_I32, N0);  // S4: shared pool_cnt mirror
    if (!d->alloc(be)) { fprintf(stderr, "  device alloc failed\n"); return false; }
    std::vector<float> vld(N0);

    for (size_t pass = 0; pass < raws.size(); pass++) {
        const std::vector<int>& raw = raws[pass];
        Twin tw;
        tw.init(raw, H, W);
        int cap[5];
        // capacity == sentinel (the runtime's gb_caps[l]), fixed BEFORE the
        // chain: the chain's member sentinels and the fill's must be the same
        // value. Headroom over N0 so the tail-padding paths are exercised.
        cap[0] = N0;
        for (int l = 1; l < 5; l++) cap[l] = N0 + N0 / 2 + 1 - 13 * l;
        ggml_vk_refiner_chain_level L[4];
        for (int l = 0; l < 4; l++) lv[l].bind(L[l]);
        ggml_vk_refiner_chain_params cp;
        chain_params(tw, cp, cap);
        cp.bsum = bsum; cp.boff = boff; cp.flags = flags; cp.pcnt = pcnt;

        // level-0 bins on device (exact: raw <= 4000 -> raw/256*256 is exact)
        for (int t = 0; t < N0; t++) vld[t] = (float)raw[t] / 256.0f;
        int iv[2] = {INT32_MAX, INT32_MIN};
        ggml_backend_tensor_set(ld, vld.data(), 0, N0 * sizeof(float));
        ggml_backend_tensor_set(mm, iv, 0, 2 * sizeof(int));
        ggml_vk_refiner_bins(be, ld, bins, mm);
        int bmm[2] = {0, 0};
        ggml_backend_tensor_get(mm, bmm, 0, 2 * sizeof(int));
        // the runtime derives zdom from the device {bmin, bmax}: check the
        // twin's span-based zdom against it (identical formula)
        const int span = bmm[1] - bmm[0];
        for (int l = 0; l < 5; l++) {
            const int zd = std::min(1024, (span >> l) + 1);
            if (zd != cp.zdom[l]) { printf("    zdom[%d] dev-span=%d twin=%d FAIL\n", l, zd, cp.zdom[l]); ok = false; }
        }
        ggml_vk_refiner_pool_chain(be, bins, L, &cp);

        printf("    pass %zu n_alive=", pass);
        size_t bad = 0;
        for (int l0 = 1; l0 <= depth; l0++) {
            tw.pool(l0 - 1, cap[l0 - 1]);
            Level view;  // cmp_level reads xyz/cnt/pidx/n only
            view.xyz = lv[l0 - 1].xyz; view.cnt = lv[l0 - 1].cnt;
            view.pidx = lv[l0 - 1].pidx; view.n = lv[l0 - 1].n;
            int dn = 0;
            bad += cmp_level(be, view, tw, l0 - 1, name, &dn);
        }
        // unclaimed cells must read INT_MAX (the next level's / the fill's
        // "absent" marker): probe the whole addressed prefix of every table.
        // Decode with the twin's RAW hashmap (same key as the device cell), not
        // find_slot: on odd grids the host stores child coords one past Hl/Wl
        // in the table too, and find_slot's bounds test would call them absent
        // (518x518: 129th row / 259th col of the level-2 table).
        for (int l = 1; l <= depth; l++) {
            const int64_t cells = (int64_t)tw.rh[l] * tw.rw[l] * tw.zdom[l];
            std::vector<int> tbl((size_t)cells);
            ggml_backend_tensor_get(lv[l - 1].da, tbl.data(), 0, cells * sizeof(int));
            size_t stale = 0, claimed = 0;
            for (int64_t i = 0; i < cells; i++) {
                const int v = tbl[(size_t)i];
                if (v == INT32_MAX) continue;
                claimed++;
                const auto it = tw.tbl[l].find(i);
                if (it == tw.tbl[l].end() || it->second != v) stale++;
            }
            if (stale || claimed != (size_t)tw.n_alive[l]) {
                printf("    L%d table: %zu cells hold a non-slot value, %zu claimed vs %zu slots FAIL\n", l, stale,
                       claimed, (size_t)tw.n_alive[l]);
                bad += stale + 1;
            }
        }
        // S4: pcnt mirror == the host's shared pool_cnt over every live prefix
        {
            std::vector<int> pc(N0);
            ggml_backend_tensor_get(pcnt, pc.data(), 0, N0 * sizeof(int));
            // shared semantics: pc[t] = count of the LAST level whose live
            // set reaches t (what the host reads after the whole pool loop)
            std::vector<int> shared(N0, 0);
            for (int l = 0; l < depth; l++)
                for (int t = 0; t < tw.n_alive[l + 1]; t++) shared[t] = tw.cnt[l][t];
            size_t pbad = 0;
            for (int t = 0; t < tw.n_alive[depth]; t++) pbad += pc[t] != shared[t];
            if (pbad) { printf("    pcnt: %zu mismatches FAIL\n", pbad); bad += pbad; }
        }
        if (depth == 4) bad += run_fill(be, tw, bins, ld, pcnt, lv, cp, cap);
        printf("%s\n", bad == 0 ? "PASS" : "FAIL");
        ok &= bad == 0;
    }
    return ok;
}

int main() {
    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(be));
    bool ok = true;
    const auto rnd = [](int H, int W, int mod) {
        std::vector<int> v((size_t)H * W);
        for (int& x : v) x = (int)(urand() % mod);
        return v;
    };

    ok &= run_case(be, "uniform", 64, 64, rnd(64, 64, 300), 4);            // 4-level chain
    ok &= run_case(be, "all-equal", 64, 64, std::vector<int>(64 * 64, 7), 4);  // 8 members everywhere
    ok &= run_case(be, "hard-cap", 16, 16, rnd(16, 16, 3000), 4);         // zdom == 1024 at every level
    {   // parents at z >= zdom[0] (hard cap): pooled but NOT pool members
        std::vector<int> v(32 * 32);
        for (int& x : v) x = (urand() & 1) ? 1023 : 1024;
        ok &= run_case(be, "zdomp-bound", 32, 32, v, 2);
    }
    {   // two z values per (r2, c2) column: 2 child slots share a column
        std::vector<int> v(64 * 64);
        for (int t = 0; t < 64 * 64; t++) v[t] = ((t / 64) & 1) * 500 + ((t % 64) & 1);
        ok &= run_case(be, "multi-z-col", 64, 64, v, 2);
    }
    ok &= run_case(be, "n=4", 2, 2, rnd(2, 2, 50), 1);
    ok &= run_case(be, "n=254", 2, 127, rnd(2, 127, 50), 1);
    ok &= run_case(be, "n=256", 2, 128, rnd(2, 128, 50), 1);
    ok &= run_case(be, "n=258", 2, 129, rnd(2, 129, 50), 1);
    {   // first-touchers all in the TAIL block (block 1, 2 live threads)
        std::vector<int> v(2 * 129, 5);
        v[256] = 7; v[257] = 9;
        ok &= run_case(be, "tail-first", 2, 129, v, 1);
    }
    {   // 518x518: n = 268324 -> nb = 1049 (root scan per = 3); level 1 = 259
        // rows -> the odd-parent bounds branch fires in the chain
        ok &= run_case(be, "518x518-chain", 518, 518, rnd(518, 518, 500), 4);
    }
    {   // production shape, heavy zdom drop (span ~ 4000)
        ok &= run_case(be, "512x512-sparse", 512, 512, rnd(512, 512, 4000), 4);
    }

    // ---- CHAIN API (patch 0018): every case runs several depth fields
    // through ONE set of buffers, so levels see real stale slots/coords
    ok &= run_chain(be, "uniform", 64, 64, { rnd(64, 64, 300), rnd(64, 64, 900), std::vector<int>(64 * 64, 7) }, 4);
    ok &= run_chain(be, "all-equal", 64, 64, { std::vector<int>(64 * 64, 7), rnd(64, 64, 300) }, 4);
    ok &= run_chain(be, "hard-cap", 16, 16, { rnd(16, 16, 3000), rnd(16, 16, 5000) }, 4);
    {   // pass 1: many live deep slots; pass 2: all-equal -> deep levels
        // shrink to a handful while the chain still dispatches N0 parents
        ok &= run_chain(be, "shrink", 64, 64, { rnd(64, 64, 2000), std::vector<int>(64 * 64, 3), rnd(64, 64, 2000) }, 4);
    }
    {   // odd grid: level 1 = 259 rows -> the odd-parent bounds branch in
        // the chain + the compounding reachable dims (259 -> 130 -> 65 -> 33)
        ok &= run_chain(be, "518x518-chain", 518, 518, { rnd(518, 518, 500), rnd(518, 518, 3000) }, 4);
    }
    {   // production shape, heavy zdom drop (span ~ 4000), twice
        ok &= run_chain(be, "512x512-sparse", 512, 512, { rnd(512, 512, 4000), rnd(512, 512, 4000) }, 4);
    }
    {   // tiny: n = 256 parents, 1 block; bound == n at level 1 (the grid
        // must stay >= 16 so that Hl[4] = 1 > 0 — the chain always runs 4 levels)
        ok &= run_chain(be, "n=256", 16, 16, { rnd(16, 16, 50), rnd(16, 16, 50) }, 4);
    }

    ggml_backend_free(be);
    printf("refiner_pool_vk_probe: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
