// Checks the Quest-style sparse attention reference (sparse_ref.hpp).
#include <cstdio>
#include <random>
#include <set>

#include "sparse_ref.hpp"

using namespace inferlab;

static int failures = 0;

static void check(const char* name, bool ok, double v) {
    std::printf("%-52s %s (%.3e)\n", name, ok ? "PASS" : "FAIL", v);
    if (!ok) ++failures;
}

static std::vector<float> random_vec(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

int main() {
    constexpr int PG = 16;
    {  // fp16 outward rounding brackets the value
        bool ok = true;
        for (float x : {0.f, 1e-8f, -1e-8f, 0.1f, -0.1f, 1.f / 3, -1.f / 3, 123.456f, -65000.f})
            ok &= half_to_float(half_down(x)) <= x && half_to_float(half_up(x)) >= x;
        check("half_down(x) <= x <= half_up(x)", ok, 0);
    }
    // L = 100 is not a multiple of the page size: the last page has 4 tokens
    const Shape s{2, 8, 2, 100, 128};
    const int P = num_pages(s.L, PG);
    const auto Q = random_vec(s.q_elems(), -1, 1, 1), K = random_vec(s.kv_elems(), -1, 1, 2),
               V = random_vec(s.kv_elems(), -1, 1, 3);
    std::vector<uint16_t> kmin, kmax;
    page_summaries(s, K.data(), PG, kmin, kmax);
    const auto bounds = page_bounds(s, Q.data(), kmin, kmax, PG);
    const size_t pairs = size_t(s.B) * s.Hkv;
    {  // the bound is >= every real score in its page, for every query head of the group
        double worst = 1e30;
        for (int b = 0; b < s.B; ++b)
            for (int h = 0; h < s.Hq; ++h) {
                const size_t pr = size_t(b) * s.Hkv + h / s.group();
                for (int t = 0; t < s.L; ++t) {
                    double dot = 0;
                    for (int d = 0; d < s.D; ++d)
                        dot += Q[(size_t(b) * s.Hq + h) * s.D + d] * K[(pr * s.L + t) * s.D + d];
                    worst = std::min(worst, bounds[pr * P + t / PG] - dot);
                }
            }
        check("page bound >= every q.k in the page", worst >= -1e-4, worst);
    }
    {  // all pages selected: sparse attention == dense attention, mass == 1
        const auto all = top_k_pages(bounds, pairs, P, P);
        std::vector<float> a(s.q_elems()), b(s.q_elems());
        decode_attention_online(s, Q.data(), K.data(), V.data(), a.data());
        decode_attention_pages(s, Q.data(), K.data(), V.data(), all.data(), P, PG, b.data());
        const float e = max_abs_diff(a.data(), b.data(), a.size());
        check("all pages selected == dense attention", e < 1e-5f, e);
        const auto mass = attention_mass(s, Q.data(), K.data(), all.data(), P, PG);
        check("all pages selected: attention mass == 1", std::abs(*std::min_element(mass.begin(), mass.end()) - 1) < 1e-6,
              *std::min_element(mass.begin(), mass.end()));
    }
    {  // top-k returns k distinct pages, each with a bound >= every unselected page
        const int k = 3;
        const auto sel = top_k_pages(bounds, pairs, P, k);
        bool ok = true;
        for (size_t pr = 0; pr < pairs; ++pr) {
            std::set<int> chosen(sel.begin() + pr * k, sel.begin() + (pr + 1) * k);
            ok &= int(chosen.size()) == k;
            float lo = INFINITY, hi = -INFINITY;
            for (int pg = 0; pg < P; ++pg) {
                const float bd = bounds[pr * P + pg];
                if (chosen.count(pg)) lo = std::min(lo, bd);  // weakest selected page
                else hi = std::max(hi, bd);                   // strongest skipped page
            }
            ok &= lo >= hi;
        }
        check("top-k: k distinct pages, all >= the unselected", ok, 0);
    }
    {  // peaky attention (what real models look like): one key per head dominates.
       // A 1-page budget must find that page and keep almost all of the mass.
        const Shape p{1, 4, 1, 256, 128};
        const int Pp = num_pages(p.L, PG);
        auto q = random_vec(p.q_elems(), -0.1f, 0.1f, 4), k = random_vec(p.kv_elems(), -0.1f, 0.1f, 5);
        const auto v = random_vec(p.kv_elems(), -1, 1, 6);
        const int hot = 173;  // page 10
        for (int h = 0; h < p.Hq; ++h)
            for (int d = 0; d < p.D; ++d) q[h * p.D + d] = (d % 2 ? 1.f : -1.f);
        for (int d = 0; d < p.D; ++d) k[size_t(hot) * p.D + d] = (d % 2 ? 2.f : -2.f);  // scaled score 256 / sqrt(128) = 22.6 vs ~0.06 for the rest
        std::vector<uint16_t> lo, hi;
        page_summaries(p, k.data(), PG, lo, hi);
        const auto bd = page_bounds(p, q.data(), lo, hi, PG);
        const auto sel = top_k_pages(bd, 1, Pp, 1);
        check("peaky: the 1-page budget picks the hot key's page", sel[0] == hot / PG, sel[0]);
        const auto mass = attention_mass(p, q.data(), k.data(), sel.data(), 1, PG);
        check("peaky: 1 of 16 pages keeps > 99% of the weight", mass[0] > 0.99f, mass[0]);
        std::vector<float> dense(p.q_elems()), sparse(p.q_elems());
        decode_attention_online(p, q.data(), k.data(), v.data(), dense.data());
        decode_attention_pages(p, q.data(), k.data(), v.data(), sel.data(), 1, PG, sparse.data());
        const float e = max_abs_diff(dense.data(), sparse.data(), dense.size());
        check("peaky: sparse output within 1e-2 of dense", e < 1e-2f, e);
    }
    {  // flat attention (random data): a 4-of-7 page budget keeps roughly 4/7 of the mass
        const auto sel = top_k_pages(bounds, pairs, P, 4);
        const auto mass = attention_mass(s, Q.data(), K.data(), sel.data(), 4, PG);
        float mean = 0;
        for (float m : mass) mean += m / mass.size();
        check("flat: mass ~ budget share (random data isn't peaky)", mean > 0.4f && mean < 0.9f, mean);
    }
    {  // policy: a loud head (big scores), a quiet head, each with one important page,
       // and two flat heads (all pages equal). v1 (max over heads) spends the budget
       // on the loud head's two pages; per-head shares keep each peaky head's top
       // page, and the flat heads (1/10 per page) don't crowd them out.
        const int G = 4, Pq = 10;
        std::vector<float> ph(G * Pq, 0.f);
        ph[0 * Pq + 3] = 100, ph[0 * Pq + 5] = 95;  // loud head 0: pages 3, 5
        ph[1 * Pq + 7] = 10;                        // quiet head 1: page 7
        const QuestPolicy plain{0, 0, false}, fair{0, 0, true};
        auto chosen = [&](const QuestPolicy& pol, int k) {
            const auto sel = top_k_pages(page_scores(ph, 1, G, Pq, pol, 1.f), 1, Pq, k);
            return std::set<int>(sel.begin(), sel.end());
        };
        check("policy v1: loud head takes both slots (3, 5)", chosen(plain, 2) == std::set<int>{3, 5}, 0);
        check("policy per-head: each head's top page (3, 7)", chosen(fair, 2) == std::set<int>{3, 7}, 0);
        const QuestPolicy forced{1, 2, true};  // sink page 0, recent pages 8, 9
        check("policy sink + recent pages always selected", chosen(forced, 5) == std::set<int>{0, 3, 7, 8, 9}, 0);
    }
    std::printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
    return failures ? 1 : 0;
}
