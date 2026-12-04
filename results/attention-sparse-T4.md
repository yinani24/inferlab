# Sparse (Quest-style) decode attention on Tesla T4

v11 reads only the top-k pages (16 tokens each) of every (sequence, KV head), ranked by an upper bound on q.k from per-page key min/max. Policy `v1` = max over the 4 query heads' raw bounds; `v2` = max over heads of each head's estimated softmax share, with the first page and the last 4 pages always kept. `dense` = v10 reading every page. `2 kernels` = score, select, attend as separate launches; `fused` = score + select in one launch (`s+s`). `mass kept` = share of the dense softmax weight inside the selected pages (mean / worst query head). `err dense` = max abs difference from dense attention on the same cache. `check` = the kernel matches exact CPU attention over the same pages and the selection is a true top-k. Random data has flat attention (mass kept ~ budget share); real K/V is peaky.

| case | cache | policy | budget | dense us | 2 kernels us | fused us | score | select | s+s fused | attend | speedup (fused) | mass kept | err dense | check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random B=1, L=32768 | fp16 | v1 | 1024 (3.1%) | 526.3 | 100.5 | 122.0 | 40.8 | 22.7 | 85.6 | 36.1 | 4.32x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | fp16 | v1 | 2048 (6.2%) | 526.3 | 119.4 | 141.2 | 40.7 | 22.9 | 86.8 | 55.3 | 3.73x | 0.066 / 0.060 | 9.1e-02 | ok |
| random B=1, L=32768 | fp16 | v1 | 4096 (12.5%) | 526.3 | 152.9 | 174.2 | 40.5 | 22.9 | 85.8 | 88.2 | 3.02x | 0.132 / 0.123 | 4.9e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 1024 (3.1%) | 526.3 | 108.2 | 121.4 | 40.6 | 30.9 | 85.0 | 36.2 | 4.33x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | fp16 | v2 | 2048 (6.2%) | 526.3 | 126.9 | 141.2 | 40.6 | 30.9 | 84.9 | 54.8 | 3.73x | 0.067 / 0.062 | 8.3e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 4096 (12.5%) | 526.3 | 160.4 | 174.1 | 40.5 | 31.1 | 85.7 | 88.3 | 3.02x | 0.132 / 0.128 | 4.8e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 1024 (3.1%) | 298.2 | 95.0 | 116.8 | 40.2 | 22.6 | 85.7 | 28.5 | 2.55x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | int8 | v1 | 2048 (6.2%) | 298.2 | 113.1 | 134.4 | 40.4 | 22.8 | 85.8 | 47.0 | 2.22x | 0.066 / 0.060 | 8.0e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 4096 (12.5%) | 298.2 | 135.4 | 157.7 | 40.3 | 22.9 | 86.1 | 70.7 | 1.89x | 0.132 / 0.123 | 5.3e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 1024 (3.1%) | 298.2 | 102.9 | 116.1 | 40.1 | 30.9 | 84.8 | 28.6 | 2.57x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | int8 | v2 | 2048 (6.2%) | 298.2 | 120.2 | 134.3 | 40.5 | 30.9 | 84.8 | 47.1 | 2.22x | 0.067 / 0.062 | 9.1e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 4096 (12.5%) | 298.2 | 143.4 | 157.1 | 40.3 | 31.1 | 85.3 | 70.8 | 1.90x | 0.132 / 0.127 | 4.6e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 1024 (6.2%) | 1035.0 | 178.0 | 192.8 | 72.9 | 18.9 | 106.0 | 83.4 | 5.37x | 0.067 / 0.058 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v1 | 2048 (12.5%) | 1035.0 | 246.4 | 260.5 | 72.7 | 19.0 | 106.3 | 149.4 | 3.97x | 0.132 / 0.119 | 7.1e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 4096 (25.0%) | 1035.0 | 375.6 | 392.9 | 73.3 | 20.2 | 109.7 | 275.6 | 2.63x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 1024 (6.2%) | 1035.0 | 190.5 | 199.4 | 73.4 | 26.2 | 108.3 | 85.6 | 5.19x | 0.067 / 0.060 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v2 | 2048 (12.5%) | 1035.0 | 257.1 | 266.2 | 73.5 | 26.4 | 109.6 | 151.6 | 3.89x | 0.132 / 0.125 | 8.1e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 4096 (25.0%) | 1035.0 | 383.6 | 392.7 | 73.1 | 26.4 | 109.1 | 276.3 | 2.64x | 0.262 / 0.251 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 1024 (6.2%) | 566.5 | 162.9 | 176.6 | 73.0 | 19.3 | 106.5 | 64.9 | 3.21x | 0.067 / 0.058 | 1.1e-01 | ok |
| random B=4, L=16384 | int8 | v1 | 2048 (12.5%) | 566.5 | 197.9 | 212.8 | 73.2 | 19.5 | 107.2 | 99.7 | 2.66x | 0.132 / 0.118 | 6.8e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 4096 (25.0%) | 566.5 | 269.6 | 286.1 | 73.4 | 20.2 | 110.1 | 169.4 | 1.98x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 1024 (6.2%) | 566.5 | 172.3 | 180.9 | 73.5 | 26.2 | 109.4 | 67.6 | 3.13x | 0.067 / 0.060 | 1.3e-01 | ok |
| random B=4, L=16384 | int8 | v2 | 2048 (12.5%) | 566.5 | 208.3 | 218.6 | 73.6 | 26.3 | 108.6 | 103.7 | 2.59x | 0.132 / 0.124 | 7.7e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 4096 (25.0%) | 566.5 | 275.8 | 286.1 | 73.4 | 26.5 | 109.3 | 170.3 | 1.98x | 0.262 / 0.250 | 4.9e-02 | ok |
