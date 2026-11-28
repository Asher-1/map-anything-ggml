// lev14 Gap1 S1 (patch 0016): ADVERSARIAL probe for ggml_vk_refiner_bins
// (tests-only, no ggml change). Not part of CMake; compile by hand:
//   g++ -O2 -std=c++17 -I third_party/ggml/include tests/refiner_bins_vk_probe.cpp \
//       -o /tmp/refiner_bins_vk_probe -L build-vulkan/lib \
//       -lggml -lggml-base -lggml-vulkan -Wl,-rpath,$PWD/build-vulkan/lib
//
// LAYOUT (iron rule #4, both sides verbatim):
//   ld      ggml {N} F32  flat n (current log-depth values)
//   bins    ggml {N} I32  flat n: int(roundEven(ld[n]*256)) - bmin
//   bminmax ggml {2} I32  in {INT_MAX, INT_MIN}; out {bmin, bmax} of RAW bins
//   host twin: the bins block of build_refiner_slots —
//     b = (int)std::nearbyintf(log_depth[n] * 256.0f); bmin/bmax; b -= bmin
//
// Why an adversarial probe: the gate-frame shadow probe (MAPGGML_VKBINS_DEBUG)
// compares ~6.3M real log-depth values, but real data practically never hits
// the ONE float rounding decision the kernel makes — an exact .5 tie — so a
// wrong-even / trunc / away-from-zero rounding would pass it (pitfall #38:
// benign data gives false negatives). This probe plants the boundaries:
//   ties       ld = (k + 0.5)/256 exactly, k even AND odd, positive and
//              negative (-2.5 -> -2, -3.5 -> -4 under roundEven)
//   near-ties  nextafterf(tie, -inf) and nextafterf(tie, +inf)
//   special    0, -0, +/- smallest subnormal (+/- scaled), +/- FLT_MIN, +/- 1e-30,
//              magnitudes up to |ld*256| ~ 2^21 (exact as int)
//   random     xorshift-uniform ld in [-8, 8] (bulk), and shifted variants so
//              the raw-bin range sits entirely above / below zero
//   shapes     N = 1, 255, 256, 257, 262144, 262144+37 (workgroup tail: the
//              tail invocations must contribute the reduction identities)
// PASS requires every element AND {bmin, bmax} to equal the host twin.

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include "ggml-vk-refiner.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static uint64_t g_xs = 0x9E3779B97F4A7C15ull;
static float frand() {  // xorshift64* -> uniform [-8, 8]
    g_xs ^= g_xs >> 12; g_xs ^= g_xs << 25; g_xs ^= g_xs >> 27;
    const uint64_t r = g_xs * 0x2545F4914F6CDD1Dull;
    return (float)((double)(r >> 11) / 9007199254740992.0 * 16.0 - 8.0);
}

static bool run_case(ggml_backend_t be, const char* name, std::vector<float> ld) {
    const size_t N = ld.size();
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* t_ld = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor* t_bins = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_tensor* t_mm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    // dedicated device buffer (no graph -> no gallocr; pitfall #16)
    size_t need = 0;
    for (ggml_tensor* t : {t_ld, t_bins, t_mm})
        need += (ggml_nbytes(t) + 255) & ~(size_t)255;
    ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(be, need);
    if (!buf) { fprintf(stderr, "device alloc failed\n"); return false; }
    char* base = (char*)ggml_backend_buffer_get_base(buf);
    size_t off = 0;
    for (ggml_tensor* t : {t_ld, t_bins, t_mm}) {
        ggml_backend_tensor_alloc(buf, t, base + off);
        off += (ggml_nbytes(t) + 255) & ~(size_t)255;
    }

    // host twin of the build_refiner_slots bins block (ld is read-only and
    // bins is a separate output, so the order vs the kernel is irrelevant)
    std::vector<int> ref(N);
    int bmin = INT32_MAX, bmax = INT32_MIN;
    for (size_t n = 0; n < N; n++) {
        const int b = (int)std::nearbyintf(ld[n] * 256.0f);
        ref[n] = b;
        if (b < bmin) bmin = b;
        if (b > bmax) bmax = b;
    }
    for (size_t n = 0; n < N; n++) ref[n] -= bmin;

    int mm[2] = {INT32_MAX, INT32_MIN};
    ggml_backend_tensor_set(t_ld, ld.data(), 0, N * sizeof(float));
    ggml_backend_tensor_set(t_mm, mm, 0, 2 * sizeof(int));
    ggml_vk_refiner_bins(be, t_ld, t_bins, t_mm);
    std::vector<int> dev(N);
    ggml_backend_tensor_get(t_bins, dev.data(), 0, N * sizeof(int));
    ggml_backend_tensor_get(t_mm, mm, 0, 2 * sizeof(int));

    size_t bad = 0, first = (size_t)-1;
    for (size_t n = 0; n < N; n++)
        if (dev[n] != ref[n]) { bad++; if (first == (size_t)-1) first = n; }
    const bool mm_ok = mm[0] == bmin && mm[1] == bmax;
    printf("  %-14s N=%7zu  %s  mismatch=%zu  bminmax dev={%d,%d} host={%d,%d}\n",
           name, N, (bad == 0 && mm_ok) ? "PASS" : "FAIL", bad, mm[0], mm[1],
           bmin, bmax);
    if (bad)
        printf("    first mismatch n=%zu: ld=%.9g ld*256=%.9g dev=%d host=%d\n",
               first, ld[first], ld[first] * 256.0f, dev[first], ref[first]);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad == 0 && mm_ok;
}

int main() {
    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(be));
    bool ok = true;

    {   // exact ties, both parities, both signs: ld = (k + 0.5) / 256
        std::vector<float> v;
        for (int k = -600; k <= 600; k++) v.push_back(((float)k + 0.5f) / 256.0f);
        ok &= run_case(be, "ties", v);
    }
    {   // one ulp either side of every tie
        std::vector<float> v;
        for (int k = -300; k <= 300; k++) {
            const float t = ((float)k + 0.5f) / 256.0f;
            v.push_back(std::nextafterf(t, -INFINITY));
            v.push_back(std::nextafterf(t, INFINITY));
        }
        ok &= run_case(be, "near-ties", v);
    }
    {   // specials: zeros, subnormals, FLT_MIN/MAX-scaled, big magnitudes
        const float sub = 1.401298464e-45f;  // smallest positive subnormal
        std::vector<float> v = {0.0f, -0.0f, sub, -sub, sub * 100, -sub * 100,
                                FLT_MIN, -FLT_MIN, 1.0f / 512.0f, -1.0f / 512.0f,
                                3.0f / 512.0f, 5.0f / 512.0f, 1e-30f, -1e-30f};
        for (float m : {1.0f, 4096.0f, 65536.0f, 1048576.0f, 2097152.0f})
            for (float s : {-1.0f, 1.0f}) {
                v.push_back(s * m / 256.0f);              // exact integer bin
                v.push_back(s * (m + 2.0f) / 256.0f);     // even + .5 tie -> even
                v.push_back(s * (m + 4.0f) / 256.0f);     // even + .5 tie -> even (m even)
                v.push_back(s * (m + 1.5f) / 256.0f);     // odd + .5 tie -> even (up)
                v.push_back(s * (m + 3.5f) / 256.0f);     // odd + .5 tie -> even (down)
            }
        ok &= run_case(be, "special", v);
    }
    {   // bulk random + shapes (workgroup tails at 255/257/+37)
        std::vector<float> v;
        for (int n = 0; n < 262144 + 37; n++) v.push_back(frand());
        ok &= run_case(be, "random+tail", v);
        std::vector<float> one(v.begin(), v.begin() + 1);
        ok &= run_case(be, "N=1", one);
        std::vector<float> s255(v.begin(), v.begin() + 255);
        ok &= run_case(be, "N=255", s255);
        std::vector<float> s256(v.begin(), v.begin() + 256);
        ok &= run_case(be, "N=256", s256);
        std::vector<float> s257(v.begin(), v.begin() + 257);
        ok &= run_case(be, "N=257", s257);
        std::vector<float> exact(v.begin(), v.begin() + 262144);
        ok &= run_case(be, "N=262144", exact);
    }
    {   // shifted ranges: raw bins entirely positive / entirely negative
        std::vector<float> hi, lo;
        for (int n = 0; n < 100000; n++) { hi.push_back(frand() + 10.0f); lo.push_back(frand() - 10.0f); }
        ok &= run_case(be, "all-positive", hi);
        ok &= run_case(be, "all-negative", lo);
        // all-equal bins (bmin == bmax -> every bin 0)
        std::vector<float> eq(5000, 1.2345678f);
        ok &= run_case(be, "all-equal", eq);
    }

    ggml_backend_free(be);
    printf("refiner_bins_vk_probe: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
