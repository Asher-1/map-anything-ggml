// vggt-cli: run any of the six registered models from GGUF weights.
//
// Input paths (unified funnel — exactly one source; see load_frames):
//   --bin frames.bin --H h --W w --S n
//       raw f32 frames in [0,1], torch (S,3,H,W) order (the bit-exact
//       parity path, produced by the official Python loader)
//   --bin-list list.txt --H h --W w --S n
//       many frame files at ONE shape, one process: each line is
//       "<frames.bin> <out_prefix>" and the graph is built once (the
//       official-eval baseline path — a per-image process would reload the
//       1.3 GB GGUF for every sample)
//   --serve --H h --W w --S n
//       the stdin-driven variant of --bin-list: one "<frames.bin>
//       <out_prefix>" line in, one "OK" / "ERR ..." line out, weights and
//       graph stay resident across the whole session
//   --bin-u8 frames_u8.bin --H h --W w --S n
//       raw uint8 frames in [0,255] (same CHW order); a quarter of the
//       f32 payload for pipelines that already hold 8-bit captures
//   --images a.jpg [b.jpg ...] [--image-size 512]
//       [--resize-mode balanced|max_size]
//       image files (stb decode) or a directory (expanded to its image
//       files in sorted order — video frame-sequence dumps); the official
//       balanced preprocessing produces patch-multiple shapes
//
// --timing prints a JSON phase breakdown to stderr (load / build /
// stage1..3 / total) and mirrors it into <prefix>.meta.json.
// --dump-dir / --dot feed RuntimeOptions (stage dumps are effective only
// in MAPGGML_ENABLE_DUMP=ON builds; the graph .dot export works in all
// builds).
//
// Outputs (three contract families, dispatched by the GGUF architecture —
// see FEATURE_PARITY_AUDIT.md for the family tree):
//   vggt family (vggt-omega / vggt-1b): <prefix>.pose.bin (S*9 f32,
//     pose_enc), .depth.bin, .depth_conf.bin (+ .text_embedding.bin when
//     the GGUF carries the omega TextAlignmentHead weights)
//   pi3 family (pi3/pi3x/pi4/mapanything): .pose.bin = row-major c2w 4x4 stack
//     (translation in flat 3/7/11!), .pose_raw.bin, .local_points.bin,
//     .conf.bin, .depth.bin (= local_points camera-z, emitted for a uniform
//     cross-family contract), .points.bin (+ mapanything/pi4: .mask.bin,
//     .scale.bin — pi4 emits metric translations/points and keeps the
//     metric_scale factor in .scale.bin, like mapanything)
//   dust3r family (pair-wise, no pose head): .local_points.bin (both views
//     in view1's frame), .conf.bin, .depth.bin, .points.bin
//   moge2 family (monocular, no pose): .local_points.bin (metric camera-frame
//     point map), .depth.bin, .mask.bin, .intrinsics.bin (normalized 3x3),
//     .scale.bin (+ .normal.bin when the GGUF carries a normal head)
//     --out-size h w resizes the head output to the ORIGINAL image size
//     (the official model does exactly that; default = the input size)
// plus <prefix>.meta.json for every family.

#include "backend.hpp"
#include "common.hpp"
#include "gguf_loader.hpp"
#include "image_io.hpp"
#include "vggt_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace mapggml;

namespace {

double steady_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The one tensor the graph consumes: (S,3,H,W) f32 in [0,1], C order.
struct Frames {
    std::vector<float> data;
    int S = 0, H = 0, W = 0;
};

// Expand --images entries: a directory contributes its image files in
// sorted order (video frame-sequence dumps); anything else passes through
// as a single path.
bool expand_image_paths(const std::vector<std::string>& in,
                        std::vector<std::string>& out) {
    namespace fs = std::filesystem;
    static const char* kExts[] = {".jpg", ".jpeg", ".png", ".bmp",
                                  ".webp", ".tga", ".pgm", ".ppm"};
    for (const auto& p : in) {
        std::error_code ec;
        if (!fs::is_directory(p, ec)) {
            out.push_back(p);
            continue;
        }
        std::vector<std::string> hits;
        for (const auto& e : fs::directory_iterator(p, ec)) {
            if (!e.is_regular_file()) continue;
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            for (const char* k : kExts) {
                if (ext == k) {
                    hits.push_back(e.path().string());
                    break;
                }
            }
        }
        if (hits.empty()) {
            log_error("no image files in directory: %s", p.c_str());
            return false;
        }
        std::sort(hits.begin(), hits.end());
        out.insert(out.end(), hits.begin(), hits.end());
    }
    return true;
}

// Unified input funnel: every supported input source is normalized here,
// so nothing below this point knows where the frames came from. Exactly
// one source must be given. The checkpoint's own mean/std is applied as
// the first graph op inside the runtime (see Impl::init), NOT here —
// [0,1] is the funnel contract.
bool load_frames(const std::string& bin_f32, const std::string& bin_u8,
                 const std::vector<std::string>& image_entries, int H, int W,
                 int S_in, int image_size, int patch_size,
                 const std::string& resize_mode, Frames& fr) {
    const int n_sources = !bin_f32.empty() + !bin_u8.empty() +
                          !image_entries.empty();
    if (n_sources == 0) {
        log_error("no input: use --bin, --bin-u8 or --images");
        return false;
    }
    if (n_sources > 1) {
        log_error("--bin/--bin-u8/--images are mutually exclusive");
        return false;
    }

    if (!bin_f32.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_f32);
        const size_t want = (size_t)S_in * 3 * H * W * sizeof(float);
        if (raw.size() != want) {
            log_error("bin size %zu != expected %zu", raw.size(), want);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(want / sizeof(float));
        memcpy(fr.data.data(), raw.data(), want);
        return true;
    }

    if (!bin_u8.empty()) {
        if (H <= 0 || W <= 0 || S_in <= 0) {
            log_error("--bin-u8 requires --H/--W/--S");
            return false;
        }
        std::vector<uint8_t> raw = read_file_bytes(bin_u8);
        const size_t n = (size_t)S_in * 3 * H * W;
        if (raw.size() != n) {
            log_error("bin-u8 size %zu != expected %zu", raw.size(), n);
            return false;
        }
        fr.S = S_in;
        fr.H = H;
        fr.W = W;
        fr.data.resize(n);
        for (size_t i = 0; i < n; i++)
            fr.data[i] = (float)raw[i] / 255.0f;  // [0,255] -> [0,1]
        return true;
    }

    std::vector<std::string> paths;
    if (!expand_image_paths(image_entries, paths)) return false;
    // official load_and_preprocess_images equivalent; the patch size comes
    // from the GGUF so any checkpoint works
    if (!load_images_official(paths, image_size, patch_size, fr.data, fr.H,
                              fr.W, resize_mode))
        return false;
    fr.S = (int)paths.size();
    log_info("preprocessed %d image(s) -> %dx%d (%s, res=%d, patch=%d)",
             fr.S, fr.W, fr.H, resize_mode.c_str(), image_size, patch_size);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, bin_path, bin_u8_path, out_prefix = "/tmp/vggt";
    std::string bin_list;
    bool serve = false;
    std::vector<std::string> images;
    int H = 0, W = 0, S = 0;
    int image_size = 512;  // official demo default (per-checkpoint resolution)
    std::string resize_mode = "balanced";  // official default ("balanced"|"max_size")
    int repeats = 1, warmup = 0, cpu_threads = 0;
    bool timing = false;
    RuntimeOptions ropts;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                log_error("%s requires a value", what);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--bin") bin_path = next("--bin");
        else if (a == "--bin-u8") bin_u8_path = next("--bin-u8");
        else if (a == "--bin-list") bin_list = next("--bin-list");
        else if (a == "--serve") serve = true;
        else if (a == "--images") { images.push_back(next("--images")); }
        else if (a == "--H") H = std::stoi(next("--H"));
        else if (a == "--W") W = std::stoi(next("--W"));
        else if (a == "--S") S = std::stoi(next("--S"));
        else if (a == "--out-size") {  // moge2: head-output resize target
            ropts.out_height = std::stoi(next("--out-size"));
            ropts.out_width = std::stoi(next("--out-size"));
        }
        else if (a == "--image-size") image_size = std::stoi(next("--image-size"));
        else if (a == "--resize-mode") resize_mode = next("--resize-mode");
        else if (a == "--out-prefix") out_prefix = next("--out-prefix");
        else if (a == "--dump-dir") ropts.dump_dir = next("--dump-dir");
        else if (a == "--dot") ropts.dot_path = next("--dot");
        else if (a == "--timing") timing = true;
        else if (a == "--tracking") ropts.tracking = true;
        else if (a == "--f16-act") ropts.f16_activations = true;
        else if (a == "--query-frame")
            ropts.query_frame = std::stoi(next("--query-frame"));
        else if (a == "--f32-accuracy") {
            // parity mode: exact-F32 attention + no TF32 (CUDA); the flash
            // K/V F16 conversion otherwise seeds chaotic drift on quantized
            // tiers through deep decoder stacks (pi4 teaser q8_0 case).
            ropts.f32_accuracy = true;
        }
        else if (a == "--threads") cpu_threads = std::stoi(next("--threads"));
        else if (a == "--repeats") repeats = std::stoi(next("--repeats"));
        else if (a == "--warmup") warmup = std::stoi(next("--warmup"));
        else if (a == "--help" || a == "-h") {
            fprintf(stderr,
                    "usage: vggt-cli --model m.gguf (--bin frames.bin --H h "
                    "--W w --S n | --bin-u8 frames_u8.bin --H h --W w --S n |\n"
                    "                --images a.jpg [b.jpg ... | dir/])\n"
                    "                [--image-size 512] [--resize-mode balanced|max_size] "
                    "[--out-prefix p] "
                    "[--timing] [--warmup n] [--repeats n] [--threads n]\n"
                    "                [--f32-accuracy] [--f16-act] [--tracking] [--query-frame n] "
                    "[--out-size h w] [--bin-list list.txt] [--serve] "
                    "[--dump-dir d] [--dot graph.dot]\n");
            return 0;
        }
        else { log_error("unknown arg: %s", a.c_str()); return 1; }
    }
    if (model_path.empty()) {
        fprintf(stderr,
                "usage: vggt-cli --model m.gguf (--bin frames.bin --H h --W w "
                "--S n | --bin-u8 f.bin --H h --W w --S n | --images a.jpg "
                "[...|dir/]) [--image-size 512] [--resize-mode "
                "balanced|max_size] [--out-prefix p] [--timing] [--warmup n] "
                "[--repeats n] [--dump-dir d] [--dot g.dot]\n");
        return 1;
    }

    const double t0 = steady_ms();
    // The backend accuracy profiles (exact-F32 cuBLAS instead of TF32, the
    // Vulkan fp16/coopmat shader disable) follow --f32-accuracy exactly like
    // the graph-level flag: the default binary keeps the TF32 / Vulkan fp16
    // paths every published latency table and gate threshold was measured on.
    BackendOptions bopts;
    bopts.device = "auto";
    bopts.cpu_threads = cpu_threads;
    bopts.cuda_f32_accuracy = ropts.f32_accuracy;
    bopts.vulkan_f32_accuracy = ropts.f32_accuracy;
    Backend be = init_backend(bopts);
    log_info("backend: %s", be.name.c_str());

    auto model = load_gguf(model_path);
    if (!model) return 1;
    const double t1 = steady_ms();

    // unified input funnel: whatever the source, frames.data holds
    // (S,3,H,W) f32 in [0,1] from here on
    Frames frames;
    if (bin_list.empty() && !serve &&
        !load_frames(bin_path, bin_u8_path, images, H, W, S, image_size,
                     model->meta.patch_size, resize_mode, frames))
        return 1;
    if (bin_list.empty() && !serve) {
        S = frames.S;
        H = frames.H;
        W = frames.W;
    }
    const double t2 = steady_ms();

    VGGTOutputs out;
    if (!ropts.dump_dir.empty())
        log_info("dump-dir: %s (stage dumps are effective only in "
                 "MAPGGML_ENABLE_DUMP=ON builds)", ropts.dump_dir.c_str());
    VGGTRuntime rt(*model, be, S, H, W, ropts);

    // Output writer, shared by the single-shot path and --bin-list batches.
    auto write_outputs = [&](VGGTOutputs& o, const std::string& prefix) {
        auto dump = [&](const std::vector<float>& v, const std::string& suffix) {
            const std::string path = prefix + suffix;
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) {
                log_error("cannot write %s", path.c_str());
                return;
            }
            fwrite(v.data(), sizeof(float), v.size(), f);
            fclose(f);
            log_info("wrote %s (%zu floats)", path.c_str(), v.size());
        };
        if (model->meta.architecture == "moge2") {
            // monocular family (MoGe-2): NO pose. .local_points.bin is the
            // camera-frame METRIC point map (force_projection: rebuilt from depth
            // + intrinsics), .depth.bin the camera-z, .mask.bin the binary
            // validity (sigmoid > 0.5), .intrinsics.bin the NORMALIZED 3x3
            // (fx/fy relative to W/H, cx = cy = 0.5) recovered host-side, and
            // .scale.bin the metric factor exp(scale head).
            dump(o.local_points, ".local_points.bin");
            dump(o.depth, ".depth.bin");
            dump(o.mask, ".mask.bin");
            dump(o.intrinsics, ".intrinsics.bin");
            if (o.metric_scale > 0.0f) {
                std::vector<float> sc{o.metric_scale};
                dump(sc, ".scale.bin");
            }
            if (!o.normal.empty()) dump(o.normal, ".normal.bin");
        } else if (model->meta.architecture == "dust3r") {
            // pair-wise family (M5): the model has NO pose head (dust3r's
            // poses come from the out-of-network global-alignment optimizer,
            // not ported). Both pointmaps live in view1's frame: s0 = head1
            // pts3d_in_self_view, s1 = head2 pts3d_in_other_view; conf is
            // 1+exp; depth is the pts3d camera-frame z.
            dump(o.local_points, ".local_points.bin");
            dump(o.conf, ".conf.bin");
            dump(o.depth, ".depth.bin");
            dump(o.world_points, ".points.bin");
        } else if (o.camera_poses.empty()) {
            // vggt family contract: pose_enc(S,9) + dedicated depth head.
            // vggt-1b additionally fills world_points/world_points_conf (the
            // official point head, view0-frame world pointmap); vggt-omega has
            // no point head so the conditional dumps are skipped there.
            dump(o.pose_enc, ".pose.bin");
            dump(o.depth, ".depth.bin");
            dump(o.depth_conf, ".depth_conf.bin");
            if (!o.text_embedding.empty())
                dump(o.text_embedding, ".text_embedding.bin");
            if (!o.world_points.empty()) {
                dump(o.world_points, ".points.bin");
                dump(o.world_points_conf, ".points_conf.bin");
            }
        } else {
            // pi3/mapanything family: pose.bin is the camera-to-world 4x4 stack.
            // These models have no dedicated depth head; the official convention
            // (and every eval here) uses the camera-frame z of the local points,
            // so emit .depth.bin too for a uniform cross-family output contract.
            dump(o.camera_poses, ".pose.bin");
            dump(o.pose_raw, ".pose_raw.bin");
            dump(o.local_points, ".local_points.bin");
            if (o.depth.empty() && !o.local_points.empty()) {
                const size_t n = o.local_points.size() / 3;
                o.depth.resize(n);
                for (size_t i = 0; i < n; i++)
                    o.depth[i] = o.local_points[3 * i + 2];
            }
            dump(o.depth, ".depth.bin");
            dump(o.conf, ".conf.bin");
            dump(o.world_points, ".points.bin");
            if (!o.mask.empty()) dump(o.mask, ".mask.bin");
            if (o.metric_scale > 0.0f) {
                std::vector<float> sc{o.metric_scale};
                dump(sc, ".scale.bin");
            }
            // pi4 tracking (--tracking): motion-decoder patch tokens {C, P, S}
            // ne0-fast (flat addr = c + C*(p + P*s)); the tracker/motion-mask
            // graphs consume them in later phase-2 steps.
            if (!o.motion_tokens.empty()) dump(o.motion_tokens, ".motion.bin");
            // pi4 tracking head (--tracking): tracks {S,H,W,2} full-res pixel
            // coords relative to the query frame; visibility / track_conf
            // {S,H,W} sigmoid probabilities (official prediction convention).
            if (!o.tracks.empty()) {
                dump(o.tracks, ".tracks.bin");
                dump(o.visibility, ".visibility.bin");
                dump(o.track_conf, ".track_conf.bin");
            }
            // pi4 motion mask + lifted tracks (--tracking): dynamic_mask
            // {S,H,W} sigmoid; tracks_3d {S,H,W,3} metric world points at the
            // track coords, NaN outside the frame (official lift_tracks).
            if (!o.dynamic_mask.empty()) {
                dump(o.dynamic_mask, ".dynamic_mask.bin");
                dump(o.tracks_3d, ".tracks_3d.bin");
            }
        }
    };

    // --bin-list: many frame files at ONE shape, one process (the graph is
    // built once). Each line is "<frames.bin> <out_prefix>". This is what the
    // official-eval baseline uses so a benchmark's hundreds of images do not
    // each pay the ~1.3 GB GGUF load + graph build.
    if (!bin_list.empty()) {
        if (S <= 0 || H <= 0 || W <= 0) {
            log_error("--bin-list requires explicit --S/--H/--W");
            return 1;
        }
        const size_t want = (size_t)S * 3 * H * W;
        std::ifstream lf(bin_list);
        if (!lf) {
            log_error("cannot open --bin-list %s", bin_list.c_str());
            return 1;
        }
        std::string line;
        int done = 0;
        while (std::getline(lf, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t sp = line.find_first_of(" \t");
            if (sp == std::string::npos) {
                log_error("--bin-list line needs '<frames.bin> <out_prefix>': %s",
                          line.c_str());
                return 1;
            }
            const std::string fpath = line.substr(0, sp);
            const std::string prefix = line.substr(line.find_first_not_of(" \t", sp));
            std::ifstream ff(fpath, std::ios::binary);
            if (!ff) {
                log_error("cannot open %s", fpath.c_str());
                return 1;
            }
            frames.data.resize(want);
            ff.read(reinterpret_cast<char*>(frames.data.data()),
                    (std::streamsize)(want * sizeof(float)));
            if ((size_t)ff.gcount() != want * sizeof(float)) {
                log_error("%s: expected %zu f32, got %zu", fpath.c_str(), want,
                          (size_t)ff.gcount() / sizeof(float));
                return 1;
            }
            if (!rt.run(frames.data.data(), out)) return 1;
            write_outputs(out, prefix);
            done++;
        }
        log_info("batch done: %d frame file(s)", done);
        return 0;
    }

    // --serve: the stdin-driven variant of --bin-list. Same one-shape,
    // one-process contract, but each entry is answered with a single "OK" /
    // "ERR ..." line on stdout so a driver can keep the 1.3 GB weights and the
    // built graph alive across a whole benchmark instead of paying the load
    // per sample. Requires explicit --S/--H/--W.
    if (serve) {
        if (S <= 0 || H <= 0 || W <= 0) {
            log_error("--serve requires explicit --S/--H/--W");
            return 1;
        }
        const size_t want = (size_t)S * 3 * H * W;
        frames.data.resize(want);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t sp = line.find_first_of(" \t");
            if (sp == std::string::npos) {
                printf("ERR bad line\n");
                fflush(stdout);
                continue;
            }
            const std::string fpath = line.substr(0, sp);
            const std::string prefix =
                line.substr(line.find_first_not_of(" \t", sp));
            std::ifstream ff(fpath, std::ios::binary);
            if (!ff) {
                printf("ERR cannot open %s\n", fpath.c_str());
                fflush(stdout);
                continue;
            }
            ff.read(reinterpret_cast<char*>(frames.data.data()),
                    (std::streamsize)(want * sizeof(float)));
            if ((size_t)ff.gcount() != want * sizeof(float)) {
                printf("ERR %s expected %zu f32\n", fpath.c_str(), want);
                fflush(stdout);
                continue;
            }
            if (!rt.run(frames.data.data(), out)) {
                printf("ERR run failed\n");
                fflush(stdout);
                continue;
            }
            write_outputs(out, prefix);
            printf("OK\n");
            fflush(stdout);
        }
        return 0;
    }

    // Warmup iterations let ggml's CUDA graph replay engage: the CUDA backend
    // only starts capturing after two consecutive computes with unchanged
    // graph properties, and a fresh process would otherwise never reach
    // steady state (single-shot runs pay ~60 ms of kernel-launch overhead).
    // Timed repeats then report per-iteration latency from this same process.
    for (int i = 0; i < warmup; i++) {
        if (!rt.run(frames.data.data(), out)) return 1;
    }
    std::vector<double> iter_ms, iter_s1, iter_s2;
    for (int i = 0; i < repeats; i++) {
        if (!rt.run(frames.data.data(), out)) return 1;
        iter_ms.push_back(out.timing_ms["inference_total"]);
        if (out.timing_ms.count("stage1_backbone"))
            iter_s1.push_back(out.timing_ms["stage1_backbone"]);
        if (out.timing_ms.count("stage23_agg_heads"))
            iter_s2.push_back(out.timing_ms["stage23_agg_heads"]);
    }
    const double t3 = steady_ms();

    write_outputs(out, out_prefix);

    const double t4 = steady_ms();

    // timing JSON: phase breakdown, mirrored to stderr (--timing) and the
    // meta.json sidecar so benchmark scripts can parse either. The last
    // run's per-phase values are kept for compatibility; aggregates over the
    // timed iterations describe steady-state latency.
    std::vector<std::string> tparts;
    auto tpush = [&tparts](const std::string& k, double v) {
        char buf[96];
        snprintf(buf, sizeof(buf), "\"%s\":%.2f", k.c_str(), v);
        tparts.push_back(buf);
    };
    auto tpush_raw = [&tparts](const std::string& k, const std::string& v) {
        tparts.push_back("\"" + k + "\":" + v);
    };
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2 - (v.size() % 2 == 0 ? 1 : 0)];
    };
    auto pctl = [](std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0
                         : v[std::min((size_t)(p * (v.size() - 1) + 0.5),
                                      v.size() - 1)];
    };
    tpush("load_model", t1 - t0);
    tpush("preprocess", t2 - t1);
    for (const auto& [k, v] : out.timing_ms) tpush(k, v);
    tpush("write_outputs", t4 - t3);
    tpush("end_to_end", t4 - t0);
    if (repeats > 1 || warmup > 0) {
        tpush("warmup", warmup);
        tpush("repeats", repeats);
        tpush("inference_p50", med(iter_ms));
        tpush("inference_p95", pctl(iter_ms, 0.95));
        tpush("inference_mean", std::accumulate(iter_ms.begin(),
                                                iter_ms.end(), 0.0) /
                                   std::max(1, (int)iter_ms.size()));
        if (!iter_s1.empty()) tpush("stage1_p50", med(iter_s1));
        if (!iter_s2.empty()) tpush("stage2_p50", med(iter_s2));
        std::string arr = "[";
        for (size_t i = 0; i < iter_ms.size(); i++) {
            if (i) arr += ",";
            char buf[32];
            snprintf(buf, sizeof(buf), "%.2f", iter_ms[i]);
            arr += buf;
        }
        tpush_raw("iterations_ms", arr + "]");
    }
    std::string tj;
    for (size_t i = 0; i < tparts.size(); i++) {
        if (i) tj += ",";
        tj += tparts[i];
    }
    if (timing) {
        fprintf(stderr,
                "{\"backend\":\"%s\",\"S\":%d,\"H\":%d,\"W\":%d,"
                "\"image_size\":%d,\"resize_mode\":\"%s\",\"timing_ms\":{%s}}\n",
                be.name.c_str(), S, H, W, image_size, resize_mode.c_str(),
                tj.c_str());
    }

    const std::string meta_path = out_prefix + ".meta.json";
    FILE* f = fopen(meta_path.c_str(), "w");
    if (f) {
        // dense outputs may live at a patch-aligned resolution that differs
        // from the input (original-VGGT at non-multiple sizes); report the
        // actual geometry when the runtime provides it
        const int oH = out.out_h > 0 ? out.out_h : H;
        const int oW = out.out_w > 0 ? out.out_w : W;
        const bool is_pi3 = !out.camera_poses.empty();
        const char* pose_layout =
            (model->meta.architecture == "dust3r" ||
             model->meta.architecture == "moge2")
                ? "none"
                : (is_pi3 ? "S,16" : "S,9");
        fprintf(f,
                "{\"backend\":\"%s\",\"model\":\"%s\",\"S\":%d,\"H\":%d,"
                "\"W\":%d,\"image_size\":%d,"
                "\"layout\":{\"pose\":\"%s\",\"depth\":\"S,%d,%d\","
                "\"pts\":\"S,%d,%d,3\"},\"timing_ms\":{%s}}\n",
                be.name.c_str(), model_path.c_str(), S, H, W, image_size,
                pose_layout, oH, oW, oH, oW, tj.c_str());
        fclose(f);
    }
    return 0;
}
