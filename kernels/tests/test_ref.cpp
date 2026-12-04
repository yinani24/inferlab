// Checks the two CPU references agree, including edge cases the GPU kernels must handle.
#include <cstdio>
#include <random>

#include "attention_ref.hpp"

using inferlab::Shape;

static int failures = 0;

static void check(const char* name, bool ok, float err) {
    std::printf("%-44s %s (max err %.2e)\n", name, ok ? "PASS" : "FAIL", err);
    if (!ok) ++failures;
}

static std::vector<float> random_vec(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

static float compare(const Shape& s, const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V) {
    std::vector<float> a(s.q_elems()), b(s.q_elems());
    inferlab::decode_attention_ref(s, Q.data(), K.data(), V.data(), a.data());
    inferlab::decode_attention_online(s, Q.data(), K.data(), V.data(), b.data());
    return inferlab::max_abs_diff(a.data(), b.data(), a.size());
}

int main() {
    {  // typical GQA shape (Qwen3-8B-like heads, short context)
        Shape s{2, 32, 8, 300, 128};
        auto Q = random_vec(s.q_elems(), -1, 1, 1), K = random_vec(s.kv_elems(), -1, 1, 2),
             V = random_vec(s.kv_elems(), -1, 1, 3);
        float e = compare(s, Q, K, V);
        check("two-pass == online softmax (GQA 32/8)", e < 1e-5f, e);
    }
    {  // L = 1: output must equal the single V row
        Shape s{1, 4, 1, 1, 128};
        auto Q = random_vec(s.q_elems(), -1, 1, 4), K = random_vec(s.kv_elems(), -1, 1, 5),
             V = random_vec(s.kv_elems(), -1, 1, 6);
        std::vector<float> o(s.q_elems());
        inferlab::decode_attention_online(s, Q.data(), K.data(), V.data(), o.data());
        float e = 0;
        for (int h = 0; h < s.Hq; ++h)
            e = std::max(e, inferlab::max_abs_diff(o.data() + h * s.D, V.data(), s.D));
        check("L=1 returns V row", e < 1e-6f, e);
    }
    {  // huge scores: naive exp() would overflow; both must stay finite
        Shape s{1, 8, 8, 64, 128};
        auto Q = random_vec(s.q_elems(), 30, 40, 7), K = random_vec(s.kv_elems(), 30, 40, 8),
             V = random_vec(s.kv_elems(), -1, 1, 9);
        float e = compare(s, Q, K, V);
        check("large scores stay finite and agree", std::isfinite(e) && e < 1e-4f, e);
    }
    {  // GQA mapping: heads in one group share KV, so with equal queries outputs match
        Shape s{1, 8, 2, 50, 128};
        auto K = random_vec(s.kv_elems(), -1, 1, 10), V = random_vec(s.kv_elems(), -1, 1, 11);
        auto q1 = random_vec(s.D, -1, 1, 12);
        std::vector<float> Q(s.q_elems());
        for (int h = 0; h < s.Hq; ++h) std::copy(q1.begin(), q1.end(), Q.begin() + h * s.D);
        std::vector<float> o(s.q_elems());
        inferlab::decode_attention_ref(s, Q.data(), K.data(), V.data(), o.data());
        float same = inferlab::max_abs_diff(o.data(), o.data() + 3 * s.D, s.D);   // heads 0,3: KV 0
        float diff = inferlab::max_abs_diff(o.data(), o.data() + 4 * s.D, s.D);   // head 4: KV 1
        check("GQA: heads 0-3 share KV head 0, head 4 does not", same < 1e-7f && diff > 1e-3f, same);
    }
    {  // int8 KV cache: round-trip error within half a step, and attention stays close to fp32
        Shape s{2, 32, 8, 512, 128};
        auto Q = random_vec(s.q_elems(), -1, 1, 13), K = random_vec(s.kv_elems(), -1, 1, 14),
             V = random_vec(s.kv_elems(), -1, 1, 15);
        const size_t rows = s.kv_elems() / s.D;
        std::vector<int8_t> Kq(s.kv_elems()), Vq(s.kv_elems());
        std::vector<float> Ks(rows), Vs(rows), Kd(s.kv_elems()), Vd(s.kv_elems());
        inferlab::quantize_kv8(K.data(), rows, s.D, Kq.data(), Ks.data());
        inferlab::quantize_kv8(V.data(), rows, s.D, Vq.data(), Vs.data());
        inferlab::dequantize_kv8(Kq.data(), Ks.data(), rows, s.D, Kd.data());
        inferlab::dequantize_kv8(Vq.data(), Vs.data(), rows, s.D, Vd.data());
        float worst = 0;
        for (size_t i = 0; i < K.size(); ++i)
            worst = std::max(worst, std::fabs(Kd[i] - K[i]) / Ks[i / s.D]);
        check("int8 KV round-trip error <= half a step", worst <= 0.5001f, worst);
        std::vector<float> o(s.q_elems()), o8(s.q_elems());
        inferlab::decode_attention_online(s, Q.data(), K.data(), V.data(), o.data());
        inferlab::decode_attention_online(s, Q.data(), Kd.data(), Vd.data(), o8.data());
        float e = inferlab::max_abs_diff(o.data(), o8.data(), o.size());
        check("attention on int8 KV within 1e-2 of fp32", e < 1e-2f, e);
    }
    std::printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
    return failures ? 1 : 0;
}
