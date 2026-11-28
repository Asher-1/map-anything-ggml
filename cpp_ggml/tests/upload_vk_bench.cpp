// lev13 vk-4: Vulkan refiner-index UPLOAD microbench (tests-only, no ggml change).
//
// LAYOUT (iron rule #4): every buffer here is a flat 1-D byte blob — the
// production upload_refiner_indices() copies 47 host vectors verbatim into
// 47 I32/F32 leaf tensors (pool idx/inv, conv idx capc*27, up idx, cond,
// feat). No compute is involved; the bench isolates ggml_backend_tensor_set.
//
// Hypothesis under test: production refiner_upload = 43.96 ms for ~53 MB
// (~1.2 GB/s, far below PCIe). ggml_vk_buffer_write_2d on a DEVICE-LOCAL
// buffer does, PER CALL: temporary context + staging memcpy + transfer-queue
// submit + waitForFences + resetFences (ggml-vulkan.cpp ~8804-8838). 47
// blocking round trips could dominate over the bytes themselves.
//
// Arms (same tensor set, sizes = teaser 512x512 S=2 GB_TRACE caps):
//   a) 47-set pageable   : production mirror (full capacity, malloc'd host)
//   b) 1-set pageable    : same total bytes, ONE contiguous blob + ONE set
//   c) 47-set pinned     : host side in a vk host (pinned) buffer -> the
//                          write_async pinned fast path skips the staging
//                          memcpy but keeps 47 fence round trips
//   d) 1-set pinned      : one blob from pinned memory
//   e) 47-set prefix     : pageable, alive-prefix bytes only (~84-87% of cap)
// If (a) >> (b) the per-call overhead dominates -> batch/merge the upload.
// If (a) ~ (c) the staging memcpy is negligible -> fences are the cost.
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main() {
    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(be));

    // teaser 512x512 S=2: N0 = H*W; caps[1..4] from GB_TRACE (monotonic policy)
    const int N0 = 512 * 512;
    const int caps[5] = {N0, 100019, 28970, 7837, 2011};
    const int alive[5] = {N0, 86692, 24629, 6568, 1694};

    // enumerate the 45 production tensors: (bytes_full, bytes_prefix)
    struct Seg { size_t full, prefix; const char* name; };
    std::vector<Seg> segs;
    char nm[64][24];
    int nseg = 0;
    auto add = [&](size_t elems, size_t alive_elems, size_t es, const char* fmt,
                   int a, int b) {
        snprintf(nm[nseg], 24, fmt, a, b);
        segs.push_back({elems * es, alive_elems * es, nm[nseg]});
        nseg++;
    };
    for (int l = 0; l < 4; l++) {
        for (int k = 0; k < 8; k++)
            add(caps[l + 1], alive[l + 1], 4, "pool_idx%d.%d", l, k);
        add(caps[l + 1], alive[l + 1], 4, "pool_inv%d.%d", l, 0);
    }
    for (int l = 0; l < 5; l++)
        add((size_t)caps[l] * 27, (size_t)alive[l] * 27, 4, "conv_idx%d.%d", l, 0);
    for (int i = 0; i < 4; i++)
        add(caps[3 - i], alive[3 - i], 4, "up_idx%d.%d", i, 0);
    add(caps[4], alive[4], 4, "cond_idx%d.%d", 0, 0);
    add((size_t)3 * N0, (size_t)3 * N0, 4, "feat%d.%d", 0, 0);

    size_t total = 0, total_prefix = 0;
    for (auto& s : segs) { total += s.full; total_prefix += s.prefix; }
    printf("tensors=%zu  full=%.1f MB  prefix=%.1f MB\n",
           segs.size(), total / 1e6, total_prefix / 1e6);

    auto rnd = [](size_t n) { return (n + 255) & ~(size_t)255; };

    // device tensors in ONE dedicated device buffer (no graph -> no gallocr)
    size_t need = 0;
    for (auto& s : segs) need += rnd(s.full);
    ggml_init_params ip = {ggml_tensor_overhead() * 64, nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_backend_buffer_t dbuf = ggml_backend_alloc_buffer(be, need);
    if (!dbuf) { fprintf(stderr, "device alloc failed\n"); return 1; }
    printf("device buffer host-visible: %s\n",
           ggml_backend_buffer_is_host(dbuf) ? "YES (memcpy path!)" : "no");
    std::vector<ggml_tensor*> ts;
    {
        size_t off = 0;
        char* base = (char*)ggml_backend_buffer_get_base(dbuf);
        for (size_t i = 0; i < segs.size(); i++) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                                                segs[i].full / 4);
            ggml_backend_tensor_alloc(dbuf, t, base + off);
            ts.push_back(t);
            off += rnd(segs[i].full);
        }
    }
    // one big tensor aliasing the whole buffer for the single-set arms
    ggml_tensor* big = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total / 4);
    ggml_backend_tensor_alloc(dbuf, big, ggml_backend_buffer_get_base(dbuf));

    // host data: pageable blob + per-seg vectors, and a pinned mirror
    std::vector<char> blob(total), blob_prefix(total_prefix);
    for (size_t i = 0; i < total; i++) blob[i] = (char)(i * 31 + 7);
    {
        size_t of = 0, op = 0;
        for (auto& s : segs) {
            memcpy(blob_prefix.data() + op, blob.data() + of, s.prefix);
            of += s.full; op += s.prefix;
        }
    }
    ggml_backend_buffer_t hbuf = ggml_backend_buft_alloc_buffer(
        ggml_backend_vk_host_buffer_type(), total);
    if (!hbuf) { fprintf(stderr, "pinned alloc failed\n"); return 1; }
    char* pinned = (char*)ggml_backend_buffer_get_base(hbuf);
    memcpy(pinned, blob.data(), total);

    // per-seg offsets into the flat host blob (pageable AND pinned share it)
    std::vector<size_t> hoff;
    { size_t o = 0; for (auto& s : segs) { hoff.push_back(o); o += s.full; } }

    const int warmup = 2, iters = 10;
    auto bench = [&](const char* name, auto fn, size_t bytes) {
        for (int i = 0; i < warmup; i++) fn();
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        printf("%-18s  %8.2f MB  p50 %8.3f ms  %7.2f GB/s\n",
               name, bytes / 1e6, med, bytes / 1e6 / med);
    };

    bench("47-set pageable", [&] {
        for (size_t i = 0; i < ts.size(); i++)
            ggml_backend_tensor_set(ts[i], blob.data() + hoff[i], 0, segs[i].full);
    }, total);
    bench("1-set pageable", [&] {
        ggml_backend_tensor_set(big, blob.data(), 0, total);
    }, total);
    bench("47-set pinned", [&] {
        for (size_t i = 0; i < ts.size(); i++)
            ggml_backend_tensor_set(ts[i], pinned + hoff[i], 0, segs[i].full);
    }, total);
    bench("1-set pinned", [&] {
        ggml_backend_tensor_set(big, pinned, 0, total);
    }, total);
    bench("47-set prefix", [&] {
        for (size_t i = 0; i < ts.size(); i++)
            ggml_backend_tensor_set(ts[i], blob.data() + hoff[i], 0, segs[i].prefix);
    }, total_prefix);

    // correctness: read back one small tensor per arm path and compare
    {
        std::vector<char> got(segs.back().full);
        ggml_backend_tensor_get(ts.back(), got.data(), 0, got.size());
        // last arm wrote prefix-only; feat prefix == full so bytes match blob
        size_t o = hoff.back();
        bool ok = memcmp(got.data(), blob.data() + o, got.size()) == 0;
        printf("readback feat: %s\n", ok ? "EXACT" : "MISMATCH!");
        if (!ok) return 2;
    }

    ggml_backend_buffer_free(hbuf);
    ggml_backend_buffer_free(dbuf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}