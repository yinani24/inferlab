# Decode attention on Tesla T4

Qwen3-4B heads (32 query, 8 KV, dim 128). Measured bandwidth ceiling **278 GB/s** (87% of the 320 GB/s spec). `36 layers` = one decode step's attention. `err` is against the CPU reference for the same cache format; `vs fp16` is the int8 cache's distance from fp16 attention.

| shape | kernel | idea | us | GB/s | % ceiling | 36 layers ms | err | vs fp16 | check |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_L0_16384.kvd (B=1, L=16384) | v0_naive | thread per (seq, q head) | 108956.3 | 1 | 0 | 3922.43 | 3.0e-08 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v1_warp | block per q head; lanes split dims, warps split keys | 1205.5 | 56 | 20 | 43.40 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v2_gqa | block per KV head: each row read once for 4 q heads | 1516.8 | 44 | 16 | 54.60 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v3_split(40) | v2 + sequence split across blocks, then merge | 295.7 | 227 | 82 | 10.65 | 6.9e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v4_unroll2(40) | v3 + 2 rows in flight per warp | 281.5 | 238 | 86 | 10.14 | 6.9e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v4_unroll4(40) | v3 + 4 rows in flight per warp | 336.7 | 199 | 72 | 12.12 | 6.9e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 509.1 | 68 | 24 | 18.33 | 4.5e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 498.1 | 135 | 48 | 17.93 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v6_tile_int8(40) | v6 on the int8 cache | 482.1 | 72 | 26 | 17.35 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 283.8 | 237 | 85 | 10.22 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v7_xred_int8(40) | v7 on the int8 cache | 204.6 | 169 | 61 | 7.37 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 235.7 | 147 | 53 | 8.49 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v9_pf(40) | v7 + prefetch next tile during this tile's math | 293.3 | 229 | 82 | 10.56 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v9_pf_int8(40) | v9_pf on the int8 cache | 284.7 | 122 | 44 | 10.25 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 313.9 | 110 | 40 | 11.30 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v9_pf_fuse(40) | prefetch + fused merge | 343.0 | 196 | 70 | 12.35 | 6.7e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 321.8 | 108 | 39 | 11.59 | 4.2e-07 | 0.03076 | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 294.1 | 228 | 82 | 10.59 | 7.0e-07 |  | ok |
| qwen3_L0_16384.kvd (B=1, L=16384) | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 209.6 | 165 | 59 | 7.54 | 4.2e-07 | 0.03076 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v0_naive | thread per (seq, q head) | 108455.3 | 1 | 0 | 3904.39 | 3.6e-07 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v1_warp | block per q head; lanes split dims, warps split keys | 1206.0 | 56 | 20 | 43.41 | 4.5e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v2_gqa | block per KV head: each row read once for 4 q heads | 1517.1 | 44 | 16 | 54.61 | 4.5e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v3_split(40) | v2 + sequence split across blocks, then merge | 296.3 | 227 | 81 | 10.67 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v4_unroll2(40) | v3 + 2 rows in flight per warp | 275.2 | 244 | 88 | 9.91 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v4_unroll4(40) | v3 + 4 rows in flight per warp | 286.6 | 234 | 84 | 10.32 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 508.6 | 68 | 24 | 18.31 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 520.6 | 129 | 46 | 18.74 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v6_tile_int8(40) | v6 on the int8 cache | 461.7 | 75 | 27 | 16.62 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 283.8 | 237 | 85 | 10.22 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v7_xred_int8(40) | v7 on the int8 cache | 205.1 | 169 | 61 | 7.38 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 246.2 | 141 | 51 | 8.86 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v9_pf(40) | v7 + prefetch next tile during this tile's math | 298.7 | 225 | 81 | 10.75 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v9_pf_int8(40) | v9_pf on the int8 cache | 275.5 | 126 | 45 | 9.92 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 327.7 | 106 | 38 | 11.80 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v9_pf_fuse(40) | prefetch + fused merge | 350.5 | 192 | 69 | 12.62 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 327.2 | 106 | 38 | 11.78 | 5.2e-05 | 0.02836 | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 294.2 | 228 | 82 | 10.59 | 5.2e-05 |  | ok |
| qwen3_L18_16384.kvd (B=1, L=16384) | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 209.4 | 165 | 59 | 7.54 | 5.2e-05 | 0.02836 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v0_naive | thread per (seq, q head) | 109181.2 | 1 | 0 | 3930.52 | 4.8e-07 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v1_warp | block per q head; lanes split dims, warps split keys | 1209.7 | 55 | 20 | 43.55 | 2.7e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v2_gqa | block per KV head: each row read once for 4 q heads | 1516.2 | 44 | 16 | 54.58 | 2.7e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v3_split(40) | v2 + sequence split across blocks, then merge | 296.2 | 227 | 81 | 10.66 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v4_unroll2(40) | v3 + 2 rows in flight per warp | 275.9 | 243 | 87 | 9.93 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v4_unroll4(40) | v3 + 4 rows in flight per warp | 284.9 | 236 | 85 | 10.26 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 509.5 | 68 | 24 | 18.34 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 509.6 | 132 | 47 | 18.34 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v6_tile_int8(40) | v6 on the int8 cache | 461.7 | 75 | 27 | 16.62 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 283.9 | 236 | 85 | 10.22 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v7_xred_int8(40) | v7 on the int8 cache | 200.5 | 173 | 62 | 7.22 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 231.2 | 150 | 54 | 8.32 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v9_pf(40) | v7 + prefetch next tile during this tile's math | 290.7 | 231 | 83 | 10.47 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v9_pf_int8(40) | v9_pf on the int8 cache | 247.3 | 140 | 50 | 8.90 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 301.6 | 115 | 41 | 10.86 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v9_pf_fuse(40) | prefetch + fused merge | 349.9 | 192 | 69 | 12.60 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 325.1 | 107 | 38 | 11.70 | 3.1e-05 | 0.03555 | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 294.5 | 228 | 82 | 10.60 | 3.0e-05 |  | ok |
| qwen3_L27_16384.kvd (B=1, L=16384) | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 210.0 | 165 | 59 | 7.56 | 3.1e-05 | 0.03555 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v0_naive | thread per (seq, q head) | 108460.0 | 1 | 0 | 3904.56 | 1.4e-06 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v1_warp | block per q head; lanes split dims, warps split keys | 1205.7 | 56 | 20 | 43.40 | 1.8e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v2_gqa | block per KV head: each row read once for 4 q heads | 1507.2 | 45 | 16 | 54.26 | 1.8e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v3_split(40) | v2 + sequence split across blocks, then merge | 296.2 | 227 | 81 | 10.66 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v4_unroll2(40) | v3 + 2 rows in flight per warp | 280.7 | 239 | 86 | 10.10 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v4_unroll4(40) | v3 + 4 rows in flight per warp | 309.5 | 217 | 78 | 11.14 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 509.0 | 68 | 24 | 18.33 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 494.8 | 136 | 49 | 17.81 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v6_tile_int8(40) | v6 on the int8 cache | 462.4 | 75 | 27 | 16.65 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 283.2 | 237 | 85 | 10.20 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v7_xred_int8(40) | v7 on the int8 cache | 202.9 | 171 | 61 | 7.30 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 231.0 | 150 | 54 | 8.32 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v9_pf(40) | v7 + prefetch next tile during this tile's math | 292.4 | 230 | 83 | 10.52 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v9_pf_int8(40) | v9_pf on the int8 cache | 262.8 | 132 | 47 | 9.46 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 309.1 | 112 | 40 | 11.13 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v9_pf_fuse(40) | prefetch + fused merge | 349.8 | 192 | 69 | 12.59 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 327.8 | 106 | 38 | 11.80 | 2.0e-04 | 0.47034 | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 293.1 | 229 | 82 | 10.55 | 2.0e-04 |  | ok |
| qwen3_L35_16384.kvd (B=1, L=16384) | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 204.0 | 170 | 61 | 7.34 | 2.0e-04 | 0.47034 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v0_naive | thread per (seq, q head) | 108456.8 | 1 | 0 | 3904.44 | 1.2e-07 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v1_warp | block per q head; lanes split dims, warps split keys | 1205.9 | 56 | 20 | 43.41 | 3.2e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v2_gqa | block per KV head: each row read once for 4 q heads | 1505.5 | 45 | 16 | 54.20 | 3.2e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v3_split(40) | v2 + sequence split across blocks, then merge | 295.9 | 227 | 82 | 10.65 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v4_unroll2(40) | v3 + 2 rows in flight per warp | 273.1 | 246 | 88 | 9.83 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v4_unroll4(40) | v3 + 4 rows in flight per warp | 286.9 | 234 | 84 | 10.33 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 497.1 | 70 | 25 | 17.90 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 503.5 | 133 | 48 | 18.13 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v6_tile_int8(40) | v6 on the int8 cache | 452.4 | 77 | 28 | 16.29 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 284.1 | 236 | 85 | 10.23 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v7_xred_int8(40) | v7 on the int8 cache | 210.0 | 165 | 59 | 7.56 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 237.0 | 146 | 53 | 8.53 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v9_pf(40) | v7 + prefetch next tile during this tile's math | 290.2 | 231 | 83 | 10.45 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v9_pf_int8(40) | v9_pf on the int8 cache | 251.2 | 138 | 50 | 9.04 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 315.6 | 110 | 39 | 11.36 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v9_pf_fuse(40) | prefetch + fused merge | 345.2 | 194 | 70 | 12.43 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 314.5 | 110 | 40 | 11.32 | 3.3e-05 | 0.01560 | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 292.8 | 229 | 82 | 10.54 | 3.6e-05 |  | ok |
| qwen3_L9_16384.kvd (B=1, L=16384) | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 204.4 | 169 | 61 | 7.36 | 3.3e-05 | 0.01560 | ok |
