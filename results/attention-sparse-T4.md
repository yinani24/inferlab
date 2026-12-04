# Sparse (Quest-style) decode attention on Tesla T4

v11 reads only the top-k pages (16 tokens each) of every (sequence, KV head), ranked by an upper bound on q.k from per-page key min/max. Policy `v1` = max over the 4 query heads' raw bounds; `v2` = max over heads of each head's estimated softmax share, with the first page and the last 4 pages always kept. `dense` = v10 reading every page. `2 kernels` = score, select, attend as separate launches (select re-reads every bound for v2's logsumexp); `2k stats` = the same, but score also writes per-block (max, sum of exp) and select merges those (v1 needs neither); `fused` = score + select in one launch (`s+s`). Speedup, mass kept and err are for `2k stats`. `mass kept` = share of the dense softmax weight inside the selected pages (mean / worst query head). `err dense` = max abs difference from dense attention on the same cache. `check` = the kernel matches exact CPU attention over the same pages and the selection is a true top-k. Random data has flat attention (mass kept ~ budget share); real K/V is peaky.

| case | cache | policy | budget | dense us | 2 kernels us | 2k stats us | fused us | score + select | score + select (stats) | s+s fused | attend | speedup | mass kept | err dense | check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random B=1, L=32768 | fp16 | v1 | 1024 (3.1%) | 526.3 | 99.6 | 99.5 | 122.3 | 40.3 + 21.5 | 40.6 + 21.6 | 86.0 | 35.9 | 5.29x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | fp16 | v1 | 2048 (6.2%) | 526.3 | 118.5 | 118.4 | 141.2 | 40.5 + 21.6 | 40.3 + 21.5 | 86.6 | 54.8 | 4.45x | 0.066 / 0.060 | 9.1e-02 | ok |
| random B=1, L=32768 | fp16 | v1 | 4096 (12.5%) | 526.3 | 151.6 | 151.9 | 175.0 | 40.5 + 21.8 | 40.4 + 21.8 | 86.1 | 88.5 | 3.47x | 0.132 / 0.123 | 4.9e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 1024 (3.1%) | 526.3 | 107.1 | 106.7 | 121.3 | 40.5 + 30.1 | 45.3 + 24.2 | 85.0 | 36.1 | 4.93x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | fp16 | v2 | 2048 (6.2%) | 526.3 | 126.0 | 125.4 | 140.4 | 40.6 + 30.1 | 45.3 + 24.2 | 85.2 | 54.9 | 4.20x | 0.067 / 0.062 | 8.3e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 4096 (12.5%) | 526.3 | 159.6 | 159.5 | 174.7 | 40.5 + 30.3 | 45.4 + 24.4 | 84.9 | 88.2 | 3.30x | 0.132 / 0.128 | 4.8e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 1024 (3.1%) | 298.3 | 94.1 | 94.0 | 117.1 | 40.2 + 21.6 | 40.1 + 21.5 | 84.7 | 28.6 | 3.17x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | int8 | v1 | 2048 (6.2%) | 298.3 | 112.1 | 112.1 | 134.9 | 40.1 + 21.8 | 40.1 + 21.8 | 86.1 | 46.9 | 2.66x | 0.066 / 0.060 | 8.0e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 4096 (12.5%) | 298.3 | 134.6 | 134.4 | 157.4 | 40.2 + 21.9 | 40.2 + 21.9 | 85.4 | 70.9 | 2.22x | 0.132 / 0.123 | 5.3e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 1024 (3.1%) | 298.3 | 102.2 | 102.3 | 116.1 | 40.2 + 30.2 | 45.2 + 24.4 | 84.0 | 28.4 | 2.92x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | int8 | v2 | 2048 (6.2%) | 298.3 | 119.8 | 118.8 | 133.6 | 40.3 + 30.2 | 45.2 + 24.3 | 85.5 | 47.4 | 2.51x | 0.067 / 0.062 | 9.1e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 4096 (12.5%) | 298.3 | 142.3 | 142.4 | 156.9 | 40.2 + 30.2 | 45.1 + 24.4 | 85.9 | 70.7 | 2.10x | 0.132 / 0.127 | 4.6e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 1024 (6.2%) | 1036.2 | 181.2 | 182.0 | 197.4 | 73.2 + 19.3 | 73.3 + 19.2 | 108.8 | 85.7 | 5.69x | 0.067 / 0.058 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v1 | 2048 (12.5%) | 1036.2 | 249.0 | 249.8 | 265.8 | 73.3 + 19.3 | 73.1 + 19.3 | 109.5 | 152.1 | 4.15x | 0.132 / 0.119 | 7.1e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 4096 (25.0%) | 1036.2 | 374.7 | 375.4 | 392.0 | 73.2 + 19.3 | 73.0 + 19.3 | 108.6 | 274.8 | 2.76x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 1024 (6.2%) | 1036.2 | 178.2 | 179.8 | 183.5 | 71.0 + 19.8 | 75.2 + 16.5 | 95.8 | 80.5 | 5.76x | 0.067 / 0.060 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v2 | 2048 (12.5%) | 1036.2 | 256.1 | 258.9 | 266.3 | 73.4 + 25.3 | 79.8 + 21.0 | 108.7 | 151.3 | 4.00x | 0.132 / 0.125 | 8.1e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 4096 (25.0%) | 1036.2 | 382.9 | 385.4 | 392.7 | 73.3 + 25.5 | 79.5 + 21.2 | 108.7 | 276.5 | 2.69x | 0.262 / 0.251 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 1024 (6.2%) | 566.1 | 148.3 | 148.5 | 158.6 | 71.7 + 15.3 | 71.5 + 15.2 | 96.0 | 56.1 | 3.81x | 0.067 / 0.058 | 1.1e-01 | ok |
| random B=4, L=16384 | int8 | v1 | 2048 (12.5%) | 566.1 | 201.5 | 201.4 | 217.6 | 73.6 + 19.5 | 73.5 + 19.4 | 109.6 | 102.9 | 2.81x | 0.132 / 0.118 | 6.8e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 4096 (25.0%) | 566.1 | 268.6 | 268.7 | 284.7 | 73.4 + 19.3 | 73.3 + 19.3 | 108.7 | 169.5 | 2.11x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 1024 (6.2%) | 566.1 | 171.6 | 173.6 | 180.3 | 73.7 + 25.3 | 80.1 + 20.9 | 108.5 | 67.8 | 3.26x | 0.067 / 0.060 | 1.3e-01 | ok |
| random B=4, L=16384 | int8 | v2 | 2048 (12.5%) | 566.1 | 207.0 | 209.7 | 217.4 | 73.2 + 25.3 | 79.8 + 21.0 | 108.6 | 103.3 | 2.70x | 0.132 / 0.124 | 7.7e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 4096 (25.0%) | 566.1 | 274.8 | 277.7 | 284.2 | 73.6 + 25.4 | 79.9 + 21.2 | 109.4 | 169.8 | 2.04x | 0.262 / 0.250 | 4.9e-02 | ok |
