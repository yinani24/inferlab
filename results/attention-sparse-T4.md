# Sparse (Quest-style) decode attention on Tesla T4

v11 reads only the top-k pages (16 tokens each) of every (sequence, KV head), ranked by an upper bound on q.k from per-page key min/max. Policy `v1` = max over the 4 query heads' raw bounds; `v2` = max over heads of each head's estimated softmax share, with the first page and the last 4 pages always kept. `dense` = v10 reading every page. `mass kept` = share of the dense softmax weight inside the selected pages (mean / worst query head). `err dense` = max abs difference from dense attention on the same cache. `check` = the kernel matches exact CPU attention over the same pages and the selection is a true top-k. Random data has flat attention (mass kept ~ budget share); real K/V is peaky.

| case | cache | policy | budget | dense us | sparse us | score | select | attend | speedup | mass kept | err dense | check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random B=1, L=32768 | fp16 | v1 | 1024 (3.1%) | 525.7 | 99.9 | 40.6 | 22.3 | 35.7 | 5.26x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | fp16 | v1 | 2048 (6.2%) | 525.7 | 118.7 | 40.6 | 22.3 | 55.2 | 4.43x | 0.066 / 0.060 | 9.1e-02 | ok |
| random B=1, L=32768 | fp16 | v1 | 4096 (12.5%) | 525.7 | 152.1 | 40.5 | 22.4 | 87.8 | 3.46x | 0.132 / 0.123 | 4.9e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 1024 (3.1%) | 525.7 | 106.2 | 40.6 | 29.2 | 35.8 | 4.95x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | fp16 | v2 | 2048 (6.2%) | 525.7 | 125.2 | 40.4 | 29.1 | 55.2 | 4.20x | 0.067 / 0.062 | 8.3e-02 | ok |
| random B=1, L=32768 | fp16 | v2 | 4096 (12.5%) | 525.7 | 158.3 | 40.6 | 29.4 | 88.5 | 3.32x | 0.132 / 0.128 | 4.8e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 1024 (3.1%) | 298.2 | 94.8 | 40.1 | 22.4 | 28.3 | 3.15x | 0.034 / 0.030 | 1.1e-01 | ok |
| random B=1, L=32768 | int8 | v1 | 2048 (6.2%) | 298.2 | 112.3 | 40.1 | 22.5 | 46.9 | 2.66x | 0.066 / 0.060 | 8.0e-02 | ok |
| random B=1, L=32768 | int8 | v1 | 4096 (12.5%) | 298.2 | 135.8 | 40.2 | 22.6 | 70.4 | 2.20x | 0.132 / 0.123 | 5.3e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 1024 (3.1%) | 298.2 | 101.1 | 40.0 | 29.1 | 28.5 | 2.95x | 0.034 / 0.030 | 1.2e-01 | ok |
| random B=1, L=32768 | int8 | v2 | 2048 (6.2%) | 298.2 | 118.6 | 40.4 | 29.4 | 47.3 | 2.51x | 0.067 / 0.062 | 9.1e-02 | ok |
| random B=1, L=32768 | int8 | v2 | 4096 (12.5%) | 298.2 | 141.8 | 40.1 | 29.4 | 70.4 | 2.10x | 0.132 / 0.127 | 4.6e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 1024 (6.2%) | 1035.8 | 180.1 | 72.9 | 19.4 | 84.5 | 5.75x | 0.067 / 0.058 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v1 | 2048 (12.5%) | 1035.8 | 248.4 | 72.9 | 19.4 | 150.5 | 4.17x | 0.132 / 0.119 | 7.1e-02 | ok |
| random B=4, L=16384 | fp16 | v1 | 4096 (25.0%) | 1035.8 | 374.0 | 73.0 | 19.4 | 274.2 | 2.77x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 1024 (6.2%) | 1035.8 | 188.2 | 73.0 | 24.5 | 84.9 | 5.50x | 0.067 / 0.060 | 1.2e-01 | ok |
| random B=4, L=16384 | fp16 | v2 | 2048 (12.5%) | 1035.8 | 255.8 | 73.3 | 25.3 | 150.9 | 4.05x | 0.132 / 0.125 | 8.1e-02 | ok |
| random B=4, L=16384 | fp16 | v2 | 4096 (25.0%) | 1035.8 | 382.0 | 73.3 | 25.3 | 274.8 | 2.71x | 0.262 / 0.251 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 1024 (6.2%) | 565.5 | 166.4 | 73.2 | 19.8 | 67.7 | 3.40x | 0.067 / 0.058 | 1.1e-01 | ok |
| random B=4, L=16384 | int8 | v1 | 2048 (12.5%) | 565.5 | 202.2 | 73.4 | 19.8 | 103.0 | 2.80x | 0.132 / 0.118 | 6.8e-02 | ok |
| random B=4, L=16384 | int8 | v1 | 4096 (25.0%) | 565.5 | 269.1 | 73.5 | 19.8 | 169.2 | 2.10x | 0.260 / 0.242 | 5.0e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 1024 (6.2%) | 565.5 | 171.7 | 73.3 | 25.1 | 67.8 | 3.29x | 0.067 / 0.060 | 1.3e-01 | ok |
| random B=4, L=16384 | int8 | v2 | 2048 (12.5%) | 565.5 | 207.6 | 73.4 | 25.1 | 103.1 | 2.72x | 0.132 / 0.124 | 7.7e-02 | ok |
| random B=4, L=16384 | int8 | v2 | 4096 (25.0%) | 565.5 | 275.0 | 73.3 | 25.3 | 169.2 | 2.06x | 0.262 / 0.250 | 4.9e-02 | ok |
