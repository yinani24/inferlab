// Real Q/K/V captured from a model (notebooks/dump_qwen3_kv.py), so the benches
// can measure accuracy on real attention instead of uniform random data.
//
// File layout, little-endian:
//   char[4] "KVD1"; int32 B, Hq, Hkv, L, D;
//   fp16 Q [B][Hq][D]       the next token's query (after q_norm and RoPE)
//   fp16 K [B][Hkv][L][D]   the cache, including that token (after k_norm and RoPE)
//   fp16 V [B][Hkv][L][D]
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace inferlab {

struct KvFile {
    int B = 0, Hq = 0, Hkv = 0, L = 0, D = 0;
    std::vector<uint16_t> Q, K, V;  // fp16 bits
};

inline KvFile read_kv_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    KvFile kv;
    char magic[4];
    int32_t dims[5];
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("short read in " + path);
        }
    };
    rd(magic, 4);
    if (std::memcmp(magic, "KVD1", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error(path + " is not a KVD1 file");
    }
    rd(dims, sizeof dims);
    kv.B = dims[0], kv.Hq = dims[1], kv.Hkv = dims[2], kv.L = dims[3], kv.D = dims[4];
    kv.Q.resize(size_t(kv.B) * kv.Hq * kv.D);
    kv.K.resize(size_t(kv.B) * kv.Hkv * kv.L * kv.D);
    kv.V.resize(kv.K.size());
    rd(kv.Q.data(), kv.Q.size() * 2);
    rd(kv.K.data(), kv.K.size() * 2);
    rd(kv.V.data(), kv.V.size() * 2);
    std::fclose(f);
    return kv;
}

inline std::string base_name(const std::string& path) {
    const size_t s = path.find_last_of('/');
    return s == std::string::npos ? path : path.substr(s + 1);
}

}  // namespace inferlab
