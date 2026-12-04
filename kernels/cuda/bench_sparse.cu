// Benchmark + verify v11 Quest-style sparse decode attention against dense v10.
//
//   nvcc -O3 -std=c++17 -arch=sm_75 -Ikernels/common kernels/cuda/bench_sparse.cu -o bench_sparse
//   ./bench_sparse                                   # random data: (1, 32768) and (4, 16384)
//   ./bench_sparse --kv-file kv/layer18.kvd          # real Qwen3 K/V (notebooks/dump_qwen3_kv.py)
//   ./bench_sparse --budgets 512,1024,2048 --md results/attention-sparse-T4.md
//
// Per case, cache format (fp16, int8), selection policy and token budget, it checks:
//   - the selected pages are k distinct pages whose scores beat every skipped page
//   - the GPU per-head bounds match the CPU bounds
//   - the output matches exact CPU attention over the same pages (kernel correctness)
// and reports what the sparsity costs: error vs dense attention, and the share
// of the dense softmax weight inside the selected pages ("mass kept").
// On random data attention is flat, so mass kept ~ budget share: only real K/V
// says whether sparse reads are accurate.
//
// Each configuration runs three ways, and all must pass the same checks:
//   2 kernels  quest_score, then quest_select (which re-reads every bound for v2's logsumexp)
//   2k stats   quest_score<true> also writes per-block (max, sum of exp); quest_select merges those
//   fused      quest_fused: score + select in one launch
//
// Policies (QuestPolicy in sparse_ref.hpp):
//   v1  max over the 4 heads' raw bounds, nothing forced (the first version)
//   v2  max over heads of each head's estimated softmax share, plus the first
//       page (attention sink) and the last 4 pages (newest tokens) always kept
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "attention_ref.hpp"
#include "attention_sparse.cuh"
#include "common.cuh"
#include "gemv_ref.hpp"
#include "kv_file.hpp"
#include "sparse_ref.hpp"

using namespace inferlab;

constexpr int HQ = 32, HKV = 8, PG = attn::PAGE;

struct Opts {
    std::vector<std::pair<int, int>> shapes;
    std::vector<std::string> kv_files;
    std::vector<int> budgets{1024, 2048, 4096};  // tokens read per (seq, KV head)
    int iters = 20, target_blocks = 320;
    std::string md;
};

static std::vector<int> parse_ints(const std::string& v) {
    std::vector<int> out;
    size_t a = 0;
    while (a < v.size()) {
        size_t c = v.find(',', a);
        if (c == std::string::npos) c = v.size();
        out.push_back(std::atoi(v.substr(a, c - a).c_str()));
        a = c + 1;
    }
    return out;
}

static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--shape") {
            const auto v = parse_ints(next());
            o.shapes.push_back({v.at(0), v.at(1)});
        } else if (a == "--kv-file") o.kv_files.push_back(next());
        else if (a == "--budgets") o.budgets = parse_ints(next());
        else if (a == "--iters") o.iters = std::atoi(next().c_str());
        else if (a == "--md") o.md = next();
        else { std::fprintf(stderr, "unknown flag %s\n", a.c_str()); std::exit(2); }
    }
    if (o.shapes.empty() && o.kv_files.empty()) o.shapes = {{1, 32768}, {4, 16384}};
    return o;
}

template <typename T>
static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct Rng {
    uint64_t s;
    float next(float a) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return a * (float(uint32_t(s >> 40)) / float(1u << 24) * 2.f - 1.f);
    }
};

// splits of a logical length so B*Hkv*splits ~ target blocks, at least min_keys
// per split (one 8-key tile per warp = 64); chunk a multiple of `align`
static void split_sizes(int pairs, int len, int target, int min_keys, int align, int& splits, int& chunk) {
    splits = std::max(1, (target + pairs - 1) / pairs);
    splits = std::min(splits, std::max(1, len / min_keys));
    chunk = (len + splits - 1) / splits;
    chunk = (chunk + align - 1) / align * align;
    splits = (len + chunk - 1) / chunk;
}

int main(int argc, char** argv) {
    const Opts opt = parse(argc, argv);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto time_us = [&](const std::function<void()>& run) {
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
        double best = 1e30;
        for (int rd = 0; rd < 3; ++rd) {
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < opt.iters; ++i) run();
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaGetLastError());
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms * 1e3 / opt.iters);
        }
        return best;
    };

    struct Case { std::string name; int B, L; KvFile kv; bool real; };
    std::vector<Case> cases;
    for (auto [B, L] : opt.shapes) cases.push_back({"random B=" + std::to_string(B) + ", L=" + std::to_string(L), B, L, {}, false});
    for (const auto& f : opt.kv_files) {
        KvFile kv = read_kv_file(f);
        if (kv.Hq != HQ || kv.Hkv != HKV || kv.D != attn::D) {
            std::fprintf(stderr, "%s: kernels are compiled for %d/%d heads of dim %d\n", f.c_str(), HQ, HKV, attn::D);
            return 2;
        }
        cases.push_back({base_name(f) + " (B=" + std::to_string(kv.B) + ", L=" + std::to_string(kv.L) + ")", kv.B, kv.L, std::move(kv), true});
    }

    std::string md = "# Sparse (Quest-style) decode attention on " + std::string(prop.name) +
                     "\n\nv11 reads only the top-k pages (16 tokens each) of every (sequence, KV head), ranked by an "
                     "upper bound on q.k from per-page key min/max. Policy `v1` = max over the 4 query heads' raw "
                     "bounds; `v2` = max over heads of each head's estimated softmax share, with the first page and "
                     "the last 4 pages always kept. `dense` = v10 reading every page. `2 kernels` = score, select, "
                     "attend as separate launches (select re-reads every bound for v2's logsumexp); `2k stats` = the "
                     "same, but score also writes per-block (max, sum of exp) and select merges those (v1 needs "
                     "neither); `fused` = score + select in one launch (`s+s`). Speedup, mass kept and err are for "
                     "`2k stats`. `mass kept` = "
                     "share of the dense softmax weight inside the selected pages (mean / worst query head). "
                     "`err dense` = max abs difference from dense attention on the same cache. `check` = the kernel "
                     "matches exact CPU attention over the same pages and the selection is a true top-k. Random data "
                     "has flat attention (mass kept ~ budget share); real K/V is peaky.\n\n"
                     "| case | cache | policy | budget | dense us | 2 kernels us | 2k stats us | fused us | score + select | score + select (stats) | s+s fused | attend | speedup | mass kept | err dense | check |\n"
                     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    bool all_ok = true;
    char line[512];

    for (Case& cs : cases) {
        const int B = cs.B, L = cs.L, D = attn::D, pairs = B * HKV, P = num_pages(L, PG);
        const Shape s{B, HQ, HKV, L, D};
        const size_t kvrows = s.kv_elems() / D;
        std::printf("\n== %s: %d pages of %d tokens per (seq, KV head); building inputs + CPU reference...\n",
                    cs.name.c_str(), P, PG);
        fflush(stdout);
        std::vector<uint16_t> Qh, Kh, Vh;
        if (cs.real) {
            Qh = std::move(cs.kv.Q); Kh = std::move(cs.kv.K); Vh = std::move(cs.kv.V);
        } else {
            Rng rng{0x9e3779b97f4a7c15ull + uint64_t(B) * 131 + L};
            auto make = [&](size_t n, float a, std::vector<uint16_t>& h) {
                h.resize(n);
                for (auto& x : h) x = float_to_half(rng.next(a));
            };
            make(s.q_elems(), 1.7f, Qh);
            make(s.kv_elems(), 1.7f, Kh);
            make(s.kv_elems(), 1.0f, Vh);
        }
        auto to_f = [](const std::vector<uint16_t>& h) {
            std::vector<float> f(h.size());
            for (size_t i = 0; i < h.size(); ++i) f[i] = half_to_float(h[i]);
            return f;
        };
        const auto Qf = to_f(Qh), Kf = to_f(Kh), Vf = to_f(Vh);
        std::vector<int8_t> Kq(s.kv_elems()), Vq(s.kv_elems());
        std::vector<float> Ks(kvrows), Vs(kvrows), Kd(s.kv_elems()), Vd(s.kv_elems());
        quantize_kv8(Kf.data(), kvrows, D, Kq.data(), Ks.data());
        quantize_kv8(Vf.data(), kvrows, D, Vq.data(), Vs.data());
        dequantize_kv8(Kq.data(), Ks.data(), kvrows, D, Kd.data());
        dequantize_kv8(Vq.data(), Vs.data(), kvrows, D, Vd.data());
        std::vector<float> ref16(s.q_elems()), ref8(s.q_elems());
        decode_attention_online(s, Qf.data(), Kf.data(), Vf.data(), ref16.data());
        decode_attention_online(s, Qf.data(), Kd.data(), Vd.data(), ref8.data());
        float out_max = 1.f;  // error budget scales with the output size (real V isn't unit range)
        for (float v : ref16) out_max = std::max(out_max, std::fabs(v));
        // page summaries of the keys each cache format actually holds
        std::vector<uint16_t> min16, max16, min8, max8;
        page_summaries(s, Kf.data(), PG, min16, max16);
        page_summaries(s, Kd.data(), PG, min8, max8);

        half* dQ = reinterpret_cast<half*>(upload(Qh));
        half* dK = reinterpret_cast<half*>(upload(Kh));
        half* dV = reinterpret_cast<half*>(upload(Vh));
        int8_t* dKq = upload(Kq);
        int8_t* dVq = upload(Vq);
        float* dKs = upload(Ks);
        float* dVs = upload(Vs);
        half* dMin16 = reinterpret_cast<half*>(upload(min16));
        half* dMax16 = reinterpret_cast<half*>(upload(max16));
        half* dMin8 = reinterpret_cast<half*>(upload(min8));
        half* dMax8 = reinterpret_cast<half*>(upload(max8));
        float *dO, *dBounds;
        CUDA_CHECK(cudaMalloc(&dO, s.q_elems() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dBounds, size_t(pairs) * attn::G * P * sizeof(float)));  // [pair][head][page]
        const int max_k = P;
        int* dPages;
        CUDA_CHECK(cudaMalloc(&dPages, size_t(pairs) * max_k * sizeof(int)));
        const int max_splits = L / 64 + 1;
        const size_t slots = size_t(B) * HQ * max_splits;
        float *dPm, *dPl;
        float4* dPacc;
        CUDA_CHECK(cudaMalloc(&dPm, slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dPl, slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dPacc, slots * D * sizeof(float)));
        const int T = attn::THREADS;
        const int sblocks = std::max(1, (opt.target_blocks + pairs - 1) / pairs);
        float2* dStats;     // 2k stats / quest_fused: per-block (max, sum exp) per head
        unsigned* dCnt;     // quest_fused: arrivals per pair, reset by the kernel
        CUDA_CHECK(cudaMalloc(&dStats, size_t(pairs) * sblocks * attn::G * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&dCnt, pairs * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(dCnt, 0, pairs * sizeof(unsigned)));

        std::vector<float> out(s.q_elems());
        for (int q8 = 0; q8 < 2; ++q8) {
            const char* cache = q8 ? "int8" : "fp16";
            const auto& ref = q8 ? ref8 : ref16;
            const float* Kx = q8 ? Kd.data() : Kf.data();
            const float* Vx = q8 ? Vd.data() : Vf.data();
            const half* dMin = q8 ? dMin8 : dMin16;
            const half* dMax = q8 ? dMax8 : dMax16;
            const auto cpu_bounds = page_bounds_per_head(s, Qf.data(), q8 ? min8 : min16, q8 ? max8 : max16, PG);

            // dense v10 over the whole cache: the baseline the budget is compared to
            int dsplits, dchunk;
            split_sizes(pairs, L, opt.target_blocks, 256, 1, dsplits, dchunk);  // as bench_attention
            const attn::Params pd{B, HQ, HKV, L, s.scale(), dchunk, dsplits};
            auto dense = [&] {
                if (q8) attn::attn_v10<int8_t, false><<<pairs * dsplits, T>>>(dQ, dKq, dVq, dKs, dVs, pd, nullptr, 0, dPm, dPl, dPacc);
                else attn::attn_v10<half, false><<<pairs * dsplits, T>>>(dQ, dK, dV, nullptr, nullptr, pd, nullptr, 0, dPm, dPl, dPacc);
                attn::attn_reduce_log2<<<B * HQ, 32>>>(pd, dPm, dPl, dPacc, dO);
            };
            dense();
            CUDA_CHECK(cudaMemcpy(out.data(), dO, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const float dense_err = max_abs_diff(out.data(), ref.data(), out.size());
            const double dense_us = time_us(dense);
            std::printf("  %s dense v10: %8.1f us  err %.1e\n", cache, dense_us, dense_err);

            const std::pair<const char*, QuestPolicy> policies[] = {{"v1", kQuestV1}, {"v2", QuestPolicy{}}};
            for (const auto& [pol_name, pol] : policies)
            for (int budget : opt.budgets) {
                const int kp = budget / PG;
                if (kp < pol.sink + pol.recent || kp < 1 || kp >= P) continue;  // a budget >= the cache is just dense
                int splits, chunk;
                split_sizes(pairs, kp * PG, opt.target_blocks, 64, PG, splits, chunk);  // a small budget still fills the GPU
                const attn::Params ps{B, HQ, HKV, L, s.scale(), chunk, splits};
                const QuestPolicy pl = pol;  // C++17 lambdas can't capture structured bindings
                const char* pname = pol_name;
                auto score = [&] {
                    attn::quest_score<false><<<pairs * sblocks, T>>>(dQ, dMin, dMax, ps, P, sblocks, dBounds, nullptr);
                };
                auto select = [&] {
                    attn::quest_select<<<pairs, attn::SEL_THREADS, P * sizeof(uint32_t)>>>(
                        dBounds, nullptr, 0, P, kp, pl.sink, pl.recent, pl.per_head ? 1 : 0, ps.scale, dPages);
                };
                // v1 needs no logsumexp, so its "stats" pipeline is the plain one
                auto score_st = [&] {
                    if (pl.per_head) attn::quest_score<true><<<pairs * sblocks, T>>>(dQ, dMin, dMax, ps, P, sblocks, dBounds, dStats);
                    else score();
                };
                auto select_st = [&] {
                    attn::quest_select<<<pairs, attn::SEL_THREADS, P * sizeof(uint32_t)>>>(
                        dBounds, dStats, sblocks, P, kp, pl.sink, pl.recent, pl.per_head ? 1 : 0, ps.scale, dPages);
                };
                auto attend = [&] {
                    if (q8) attn::attn_v10<int8_t, true><<<pairs * splits, T>>>(dQ, dKq, dVq, dKs, dVs, ps, dPages, kp, dPm, dPl, dPacc);
                    else attn::attn_v10<half, true><<<pairs * splits, T>>>(dQ, dK, dV, nullptr, nullptr, ps, dPages, kp, dPm, dPl, dPacc);
                    attn::attn_reduce_log2<<<B * HQ, 32>>>(ps, dPm, dPl, dPacc, dO);
                };
                auto fused = [&] {
                    attn::quest_fused<<<pairs * sblocks, T, P * sizeof(uint32_t)>>>(
                        dQ, dMin, dMax, ps, P, sblocks, kp, pl.sink, pl.recent, pl.per_head ? 1 : 0, dBounds, dStats,
                        dCnt, dPages);
                };
                auto two = [&] { score(); select(); attend(); };
                auto two_st = [&] { score_st(); select_st(); attend(); };
                auto one = [&] { fused(); attend(); };

                // run one pipeline and check it: selection, bounds, output vs exact attention on its pages
                struct Check { bool ok; float err_dense, mmean, mmin; };
                auto verify = [&](const std::function<void()>& run, const char* how) {
                    CUDA_CHECK(cudaMemset(dO, 0xff, s.q_elems() * sizeof(float)));    // NaN: unwritten output fails
                    CUDA_CHECK(cudaMemset(dPages, 0xff, size_t(pairs) * kp * sizeof(int)));  // -1: unwritten page fails
                    run();
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<int> pages(size_t(pairs) * kp);
                    std::vector<float> gb(size_t(pairs) * attn::G * P);
                    CUDA_CHECK(cudaMemcpy(pages.data(), dPages, pages.size() * sizeof(int), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(gb.data(), dBounds, gb.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(out.data(), dO, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    // selection: k distinct in-range pages, a top-k of the scores the policy gives the
                    // GPU bounds (recomputed on the host; the GPU's fast exp/log can reorder near-ties)
                    const auto gsc = page_scores(gb, pairs, attn::G, P, pl, ps.scale);
                    bool sel_ok = true;
                    for (int pr = 0; pr < pairs; ++pr) {
                        std::set<int> chosen(pages.begin() + size_t(pr) * kp, pages.begin() + size_t(pr + 1) * kp);
                        sel_ok &= int(chosen.size()) == kp && *chosen.begin() >= 0 && *chosen.rbegin() < P;
                        if (!sel_ok) break;
                        float lo = INFINITY, hi = -INFINITY;
                        for (int pg = 0; pg < P; ++pg) {
                            const float sc = gsc[size_t(pr) * P + pg];
                            if (chosen.count(pg)) lo = std::min(lo, sc);
                            else hi = std::max(hi, sc);
                        }
                        sel_ok &= lo >= hi - 1e-3f * (1.f + std::fabs(hi));
                    }
                    float bound_err = 0;
                    for (size_t i = 0; i < gb.size(); ++i)
                        bound_err = std::max(bound_err, std::fabs(gb[i] - cpu_bounds[i]) / (1.f + std::fabs(cpu_bounds[i])));
                    if (!sel_ok) {
                        std::printf("  %s %s budget %d %s: bad selection\n", cache, pname, budget, how);
                        return Check{false, 0.f, 0.f, 0.f};
                    }
                    std::vector<float> sref(s.q_elems());
                    decode_attention_pages(s, Qf.data(), Kx, Vx, pages.data(), kp, PG, sref.data());
                    const bool finite = std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
                    const float kern_err = max_abs_diff(out.data(), sref.data(), out.size());
                    const auto mass = attention_mass(s, Qf.data(), Kx, pages.data(), kp, PG);
                    float mmean = 0, mmin = 1;
                    for (float m : mass) { mmean += m / mass.size(); mmin = std::min(mmin, m); }
                    const bool ok = finite && kern_err < 3e-3f * out_max && bound_err < 1e-3f;
                    std::printf("  %s %s budget %d %s: kernel err %.1e, bound err %.1e, mass %.3f / %.3f %s\n", cache,
                                pname, budget, how, kern_err, bound_err, mmean, mmin, ok ? "ok" : "FAIL");
                    return Check{ok, max_abs_diff(out.data(), ref.data(), out.size()), mmean, mmin};
                };
                const Check c2 = verify(two, "2 kernels"), cst = verify(two_st, "2k stats"), c1 = verify(one, "fused");
                const bool ok = c2.ok && cst.ok && c1.ok;
                all_ok &= ok;

                const double us2 = time_us(two), us_st = time_us(two_st), us1 = time_us(one), us_s = time_us(score),
                             us_sel = time_us(select), us_s2 = time_us(score_st), us_sel2 = time_us(select_st),
                             us_f = time_us(fused), us_a = time_us(attend);
                std::printf("  %s %s budget %5d (%3d/%d pages): 2 kernels %7.1f us (score %.1f, select %.1f), "
                            "2k stats %7.1f us (score %.1f, select %.1f), fused %7.1f us (score+select %.1f), "
                            "attend %.1f, %.2fx vs dense  %s\n",
                            cache, pol_name, budget, kp, P, us2, us_s, us_sel, us_st, us_s2, us_sel2, us1, us_f, us_a,
                            dense_us / us_st, ok ? "ok" : "FAIL");
                fflush(stdout);
                std::snprintf(line, sizeof line,
                              "| %s | %s | %s | %d (%.1f%%) | %.1f | %.1f | %.1f | %.1f | %.1f + %.1f | %.1f + %.1f | %.1f | %.1f | %.2fx | %.3f / %.3f | %.1e | %s |\n",
                              cs.name.c_str(), cache, pol_name, kp * PG, 100.0 * kp / P, dense_us, us2, us_st, us1, us_s,
                              us_sel, us_s2, us_sel2, us_f, us_a, dense_us / us_st, cst.mmean, cst.mmin, cst.err_dense,
                              ok ? "ok" : "**FAIL**");
                md += line;
            }
        }
        for (void* ptr : std::initializer_list<void*>{dQ, dK, dV, dKq, dVq, dKs, dVs, dMin16, dMax16, dMin8, dMax8,
                                                      dO, dBounds, dPages, dPm, dPl, dPacc, dStats, dCnt})
            cudaFree(ptr);
    }
    std::printf("\n%s", md.c_str());
    if (!opt.md.empty()) {
        FILE* fp = std::fopen(opt.md.c_str(), "w");
        if (!fp) { std::perror(opt.md.c_str()); return 1; }
        std::fputs(md.c_str(), fp);
        std::fclose(fp);
        std::printf("\nwrote %s\n", opt.md.c_str());
    }
    return all_ok ? 0 : 1;
}
