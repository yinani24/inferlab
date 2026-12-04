# Decode attention on Tesla T4

Qwen3-4B heads (32 query, 8 KV, dim 128). Measured bandwidth ceiling **276 GB/s** (86% of the 320 GB/s spec). `36 layers` = one decode step's attention. `err` is against the CPU reference for the same cache format; `vs fp16` is the int8 cache's distance from fp16 attention.

| shape | kernel | idea | us | GB/s | % ceiling | 36 layers ms | err | vs fp16 | check |
|---|---|---|---|---|---|---|---|---|---|
| B=8, L=4096 | v0_naive | thread per (seq, q head) | 73114.3 | 2 | 1 | 2632.11 | 3.0e-08 |  | ok |
| B=8, L=4096 | v1_warp | block per q head; lanes split dims, warps split keys | 738.0 | 182 | 66 | 26.57 | 2.3e-07 |  | ok |
| B=8, L=4096 | v2_gqa | block per KV head: each row read once for 4 q heads | 822.0 | 164 | 59 | 29.59 | 2.3e-07 |  | ok |
| B=8, L=4096 | v3_split(5) | v2 + sequence split across blocks, then merge | 596.6 | 225 | 82 | 21.48 | 2.2e-07 |  | ok |
| B=8, L=4096 | v4_unroll2(5) | v3 + 2 rows in flight per warp | 635.5 | 212 | 77 | 22.88 | 2.2e-07 |  | ok |
| B=8, L=4096 | v4_unroll4(5) | v3 + 4 rows in flight per warp | 718.5 | 187 | 68 | 25.87 | 2.2e-07 |  | ok |
| B=8, L=4096 | v5_int8kv(5) | v4 (4 rows in flight) on an int8 KV cache | 688.4 | 101 | 37 | 24.78 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v6_tile(5) | v3 + softmax max updated once per 4-row tile, ex2 | 725.5 | 185 | 67 | 26.12 | 2.2e-07 |  | ok |
| B=8, L=4096 | v6_tile_int8(5) | v6 on the int8 cache | 682.5 | 102 | 37 | 24.57 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v7_xred(5) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 545.0 | 247 | 89 | 19.62 | 2.2e-07 |  | ok |
| B=8, L=4096 | v7_xred_int8(5) | v7 on the int8 cache | 308.9 | 225 | 81 | 11.12 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v8_cvt_int8(5) | v7 int8 + byte-permute int8->float (no I2F) | 352.5 | 197 | 71 | 12.69 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v9_pf(5) | v7 + prefetch next tile during this tile's math | 536.6 | 250 | 91 | 19.32 | 2.2e-07 |  | ok |
| B=8, L=4096 | v9_pf_int8(5) | v9_pf on the int8 cache | 375.3 | 185 | 67 | 13.51 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v9_fuse_int8(5) | v7 int8 + last block merges splits (no reduce kernel) | 409.4 | 170 | 61 | 14.74 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v9_pf_fuse(5) | prefetch + fused merge | 563.8 | 238 | 86 | 20.30 | 2.2e-07 |  | ok |
| B=8, L=4096 | v9_pf_fuse_int8(5) | prefetch + fused merge on the int8 cache | 436.2 | 159 | 58 | 15.70 | 2.3e-07 | 0.00034 | ok |
| B=8, L=4096 | v10_tc(5) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 528.1 | 255 | 92 | 19.01 | 2.2e-07 |  | ok |
| B=8, L=4096 | v10_tc_int8(5) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 295.1 | 235 | 85 | 10.63 | 2.3e-07 | 0.00034 | ok |
| B=1, L=32768 | v0_naive | thread per (seq, q head) | 218893.4 | 1 | 0 | 7880.16 | 2.0e-08 |  | ok |
| B=1, L=32768 | v1_warp | block per q head; lanes split dims, warps split keys | 2416.9 | 56 | 20 | 87.01 | 1.5e-07 |  | ok |
| B=1, L=32768 | v2_gqa | block per KV head: each row read once for 4 q heads | 2947.2 | 46 | 17 | 106.10 | 1.5e-07 |  | ok |
| B=1, L=32768 | v3_split(40) | v2 + sequence split across blocks, then merge | 537.2 | 250 | 91 | 19.34 | 1.5e-07 |  | ok |
| B=1, L=32768 | v4_unroll2(40) | v3 + 2 rows in flight per warp | 545.6 | 246 | 89 | 19.64 | 1.5e-07 |  | ok |
| B=1, L=32768 | v4_unroll4(40) | v3 + 4 rows in flight per warp | 701.7 | 191 | 69 | 25.26 | 1.5e-07 |  | ok |
| B=1, L=32768 | v5_int8kv(40) | v4 (4 rows in flight) on an int8 KV cache | 705.2 | 98 | 36 | 25.39 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v6_tile(40) | v3 + softmax max updated once per 4-row tile, ex2 | 717.0 | 187 | 68 | 25.81 | 1.4e-07 |  | ok |
| B=1, L=32768 | v6_tile_int8(40) | v6 on the int8 cache | 694.1 | 100 | 36 | 24.99 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v7_xred(40) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 549.0 | 245 | 89 | 19.76 | 1.4e-07 |  | ok |
| B=1, L=32768 | v7_xred_int8(40) | v7 on the int8 cache | 320.3 | 216 | 78 | 11.53 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v8_cvt_int8(40) | v7 int8 + byte-permute int8->float (no I2F) | 345.1 | 201 | 73 | 12.42 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v9_pf(40) | v7 + prefetch next tile during this tile's math | 539.3 | 249 | 90 | 19.42 | 1.4e-07 |  | ok |
| B=1, L=32768 | v9_pf_int8(40) | v9_pf on the int8 cache | 388.7 | 178 | 65 | 13.99 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v9_fuse_int8(40) | v7 int8 + last block merges splits (no reduce kernel) | 433.3 | 160 | 58 | 15.60 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v9_pf_fuse(40) | prefetch + fused merge | 574.9 | 234 | 85 | 20.70 | 1.4e-07 |  | ok |
| B=1, L=32768 | v9_pf_fuse_int8(40) | prefetch + fused merge on the int8 cache | 451.0 | 154 | 56 | 16.23 | 1.5e-07 | 0.00010 | ok |
| B=1, L=32768 | v10_tc(40) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 531.7 | 252 | 91 | 19.14 | 1.4e-07 |  | ok |
| B=1, L=32768 | v10_tc_int8(40) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 298.2 | 232 | 84 | 10.73 | 1.5e-07 | 0.00010 | ok |
| B=32, L=1024 | v0_naive | thread per (seq, q head) | 16244.7 | 8 | 3 | 584.81 | 5.2e-08 |  | ok |
| B=32, L=1024 | v1_warp | block per q head; lanes split dims, warps split keys | 666.4 | 203 | 73 | 23.99 | 2.2e-07 |  | ok |
| B=32, L=1024 | v2_gqa | block per KV head: each row read once for 4 q heads | 616.8 | 219 | 79 | 22.21 | 2.2e-07 |  | ok |
| B=32, L=1024 | v3_split(2) | v2 + sequence split across blocks, then merge | 564.3 | 239 | 87 | 20.32 | 2.2e-07 |  | ok |
| B=32, L=1024 | v4_unroll2(2) | v3 + 2 rows in flight per warp | 545.1 | 248 | 90 | 19.62 | 2.2e-07 |  | ok |
| B=32, L=1024 | v4_unroll4(2) | v3 + 4 rows in flight per warp | 727.1 | 186 | 67 | 26.18 | 2.2e-07 |  | ok |
| B=32, L=1024 | v5_int8kv(2) | v4 (4 rows in flight) on an int8 KV cache | 701.5 | 100 | 36 | 25.25 | 2.0e-07 | 0.00083 | ok |
| B=32, L=1024 | v6_tile(2) | v3 + softmax max updated once per 4-row tile, ex2 | 764.5 | 177 | 64 | 27.52 | 2.3e-07 |  | ok |
| B=32, L=1024 | v6_tile_int8(2) | v6 on the int8 cache | 669.2 | 105 | 38 | 24.09 | 2.0e-07 | 0.00083 | ok |
| B=32, L=1024 | v7_xred(2) | v6 + one butterfly sums all 16 dots: 16 shuffles not 80 | 555.3 | 243 | 88 | 19.99 | 2.2e-07 |  | ok |
| B=32, L=1024 | v7_xred_int8(2) | v7 on the int8 cache | 363.1 | 193 | 70 | 13.07 | 2.2e-07 | 0.00083 | ok |
| B=32, L=1024 | v8_cvt_int8(2) | v7 int8 + byte-permute int8->float (no I2F) | 346.6 | 202 | 73 | 12.48 | 2.2e-07 | 0.00083 | ok |
| B=32, L=1024 | v9_pf(2) | v7 + prefetch next tile during this tile's math | 545.3 | 248 | 90 | 19.63 | 2.2e-07 |  | ok |
| B=32, L=1024 | v9_pf_int8(2) | v9_pf on the int8 cache | 319.7 | 219 | 79 | 11.51 | 2.2e-07 | 0.00083 | ok |
| B=32, L=1024 | v9_fuse_int8(2) | v7 int8 + last block merges splits (no reduce kernel) | 346.8 | 202 | 73 | 12.49 | 2.2e-07 | 0.00083 | ok |
| B=32, L=1024 | v9_pf_fuse(2) | prefetch + fused merge | 565.2 | 239 | 87 | 20.35 | 2.2e-07 |  | ok |
| B=32, L=1024 | v9_pf_fuse_int8(2) | prefetch + fused merge on the int8 cache | 442.6 | 158 | 57 | 15.93 | 2.2e-07 | 0.00083 | ok |
| B=32, L=1024 | v10_tc(2) | Q.K on tensor cores (4 heads x 8 keys per mma), P.V on CUDA cores | 545.6 | 247 | 90 | 19.64 | 2.2e-07 |  | ok |
| B=32, L=1024 | v10_tc_int8(2) | v10 on the int8 cache (int8 -> fp16 by the 0x6400 trick) | 294.1 | 238 | 86 | 10.59 | 2.2e-07 | 0.00083 | ok |
