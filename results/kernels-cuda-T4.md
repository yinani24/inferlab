# Decode matmul kernels on Tesla T4

Measured bandwidth ceiling: **277 GB/s** (87% of the 320 GB/s spec). Weights are cold in L2 on every launch. `% ceiling` = achieved / measured ceiling.

| kernel | idea |
|---|---|
| fp16_v0_naive | one thread per row (uncoalesced) |
| fp16_v1_warp | warp per row, 16-byte coalesced loads |
| fp16_v2_rows4 | warp per 4 rows, activations reused |
| fp16_v3_mma | tensor cores (mma m16n8k8), 4 warps split K |
| fp16_v4_mma_wide | v3 with 32-byte reads per thread per row |
| w4_v0_simple | unpack: shift, mask, int->float per weight |
| w4_v1_fast | magic-number unpack, half2 math |
| w4_v2_rows4 | v1 + 4 rows per warp |
| w4_v3_mma | unpack in registers, tensor cores do the math |
| w4_v4_mma_wide | v3 with a whole 128-weight group per step |
| w8a8_v0_dp4a | int8 x int8, __dp4a |
| w8a8_v1_rows4 | v0 + 4 rows per warp |

| shape | B | kernel | us | GB/s | % ceiling | max rel err | check |
|---|---|---|---|---|---|---|---|
| qkv_proj | 1 | fp16_v0_naive | 1887.9 | 17 | 6 | 1.6e-06 | ok |
| qkv_proj | 1 | fp16_v1_warp | 119.4 | 264 | 95 | 1.8e-07 | ok |
| qkv_proj | 1 | fp16_v2_rows4 | 135.2 | 233 | 84 | 1.8e-07 | ok |
| qkv_proj | 1 | fp16_v3_mma | 180.8 | 174 | 63 | 1.2e-06 | ok |
| qkv_proj | 1 | fp16_v4_mma_wide | 152.1 | 207 | 75 | 1.3e-06 | ok |
| qkv_proj | 1 | w4_v0_simple | 104.0 | 79 | 29 | 1.2e-07 | ok |
| qkv_proj | 1 | w4_v1_fast | 102.9 | 80 | 29 | 3.8e-04 | ok |
| qkv_proj | 1 | w4_v2_rows4 | 46.7 | 177 | 64 | 3.8e-04 | ok |
| qkv_proj | 1 | w4_v3_mma | 53.9 | 153 | 55 | 2.3e-04 | ok |
| qkv_proj | 1 | w4_v4_mma_wide | 53.8 | 154 | 55 | 2.3e-04 | ok |
| qkv_proj | 1 | w8a8_v0_dp4a | 65.1 | 242 | 88 | 0.0e+00 | ok |
| qkv_proj | 1 | w8a8_v1_rows4 | 71.2 | 222 | 80 | 0.0e+00 | ok |
| qkv_proj | 4 | fp16_v0_naive | 2091.8 | 15 | 5 | 1.4e-06 | ok |
| qkv_proj | 4 | fp16_v1_warp | 130.1 | 243 | 88 | 1.5e-07 | ok |
| qkv_proj | 4 | fp16_v2_rows4 | 139.8 | 226 | 81 | 1.5e-07 | ok |
| qkv_proj | 4 | fp16_v3_mma | 182.5 | 173 | 62 | 1.2e-06 | ok |
| qkv_proj | 4 | fp16_v4_mma_wide | 162.6 | 194 | 70 | 1.1e-06 | ok |
| qkv_proj | 4 | w4_v0_simple | 368.3 | 23 | 8 | 1.1e-07 | ok |
| qkv_proj | 4 | w4_v1_fast | 367.8 | 23 | 8 | 3.5e-04 | ok |
| qkv_proj | 4 | w4_v2_rows4 | 118.2 | 71 | 25 | 3.5e-04 | ok |
| qkv_proj | 4 | w4_v3_mma | 56.6 | 147 | 53 | 2.0e-04 | ok |
| qkv_proj | 4 | w4_v4_mma_wide | 56.7 | 147 | 53 | 2.0e-04 | ok |
| qkv_proj | 4 | w8a8_v0_dp4a | 76.3 | 208 | 75 | 0.0e+00 | ok |
| qkv_proj | 4 | w8a8_v1_rows4 | 83.5 | 190 | 69 | 0.0e+00 | ok |
| qkv_proj | 8 | fp16_v0_naive | 2463.2 | 13 | 5 | 1.8e-06 | ok |
| qkv_proj | 8 | fp16_v1_warp | 227.3 | 139 | 50 | 1.5e-07 | ok |
| qkv_proj | 8 | fp16_v2_rows4 | 183.8 | 172 | 62 | 1.5e-07 | ok |
| qkv_proj | 8 | fp16_v3_mma | 183.0 | 173 | 62 | 1.2e-06 | ok |
| qkv_proj | 8 | fp16_v4_mma_wide | 168.3 | 188 | 68 | 1.1e-06 | ok |
| qkv_proj | 8 | w4_v0_simple | 723.1 | 12 | 4 | 1.2e-07 | ok |
| qkv_proj | 8 | w4_v1_fast | 722.2 | 12 | 4 | 3.5e-04 | ok |
| qkv_proj | 8 | w4_v2_rows4 | 222.0 | 38 | 14 | 3.5e-04 | ok |
| qkv_proj | 8 | w4_v3_mma | 56.7 | 149 | 54 | 2.0e-04 | ok |
| qkv_proj | 8 | w4_v4_mma_wide | 57.3 | 148 | 53 | 2.0e-04 | ok |
| qkv_proj | 8 | w8a8_v0_dp4a | 136.6 | 117 | 42 | 0.0e+00 | ok |
| qkv_proj | 8 | w8a8_v1_rows4 | 96.5 | 166 | 60 | 0.0e+00 | ok |
| o_proj | 1 | fp16_v0_naive | 643.7 | 33 | 12 | 2.0e-06 | ok |
| o_proj | 1 | fp16_v1_warp | 78.9 | 266 | 96 | 2.0e-07 | ok |
| o_proj | 1 | fp16_v2_rows4 | 82.7 | 254 | 92 | 2.0e-07 | ok |
| o_proj | 1 | fp16_v3_mma | 93.2 | 225 | 81 | 2.2e-06 | ok |
| o_proj | 1 | fp16_v4_mma_wide | 86.0 | 244 | 88 | 2.0e-06 | ok |
| o_proj | 1 | w4_v0_simple | 44.0 | 125 | 45 | 2.1e-07 | ok |
| o_proj | 1 | w4_v1_fast | 42.8 | 129 | 46 | 5.0e-04 | ok |
| o_proj | 1 | w4_v2_rows4 | 25.8 | 213 | 77 | 5.0e-04 | ok |
| o_proj | 1 | w4_v3_mma | 30.2 | 182 | 66 | 2.6e-04 | ok |
| o_proj | 1 | w4_v4_mma_wide | 28.9 | 190 | 69 | 2.6e-04 | ok |
| o_proj | 1 | w8a8_v0_dp4a | 42.6 | 247 | 89 | 0.0e+00 | ok |
| o_proj | 1 | w8a8_v1_rows4 | 42.7 | 246 | 89 | 0.0e+00 | ok |
| o_proj | 4 | fp16_v0_naive | 722.3 | 29 | 11 | 2.4e-06 | ok |
| o_proj | 4 | fp16_v1_warp | 83.1 | 253 | 91 | 1.7e-07 | ok |
| o_proj | 4 | fp16_v2_rows4 | 85.1 | 247 | 89 | 1.7e-07 | ok |
| o_proj | 4 | fp16_v3_mma | 91.8 | 229 | 83 | 2.1e-06 | ok |
| o_proj | 4 | fp16_v4_mma_wide | 88.2 | 239 | 86 | 1.9e-06 | ok |
| o_proj | 4 | w4_v0_simple | 147.8 | 38 | 14 | 2.0e-07 | ok |
| o_proj | 4 | w4_v1_fast | 147.7 | 38 | 14 | 4.3e-04 | ok |
| o_proj | 4 | w4_v2_rows4 | 48.3 | 115 | 42 | 4.3e-04 | ok |
| o_proj | 4 | w4_v3_mma | 31.3 | 177 | 64 | 2.3e-04 | ok |
| o_proj | 4 | w4_v4_mma_wide | 30.7 | 181 | 65 | 2.3e-04 | ok |
| o_proj | 4 | w8a8_v0_dp4a | 43.0 | 246 | 89 | 0.0e+00 | ok |
| o_proj | 4 | w8a8_v1_rows4 | 46.6 | 226 | 82 | 0.0e+00 | ok |
| o_proj | 8 | fp16_v0_naive | 1116.1 | 19 | 7 | 2.3e-06 | ok |
| o_proj | 8 | fp16_v1_warp | 93.6 | 226 | 81 | 1.7e-07 | ok |
| o_proj | 8 | fp16_v2_rows4 | 92.5 | 228 | 82 | 1.7e-07 | ok |
| o_proj | 8 | fp16_v3_mma | 91.7 | 230 | 83 | 2.2e-06 | ok |
| o_proj | 8 | fp16_v4_mma_wide | 89.8 | 235 | 85 | 1.9e-06 | ok |
| o_proj | 8 | w4_v0_simple | 289.3 | 19 | 7 | 1.8e-07 | ok |
| o_proj | 8 | w4_v1_fast | 289.3 | 19 | 7 | 4.0e-04 | ok |
| o_proj | 8 | w4_v2_rows4 | 85.5 | 66 | 24 | 4.0e-04 | ok |
| o_proj | 8 | w4_v3_mma | 31.8 | 177 | 64 | 2.4e-04 | ok |
| o_proj | 8 | w4_v4_mma_wide | 29.2 | 193 | 70 | 2.4e-04 | ok |
| o_proj | 8 | w8a8_v0_dp4a | 53.9 | 197 | 71 | 0.0e+00 | ok |
| o_proj | 8 | w8a8_v1_rows4 | 51.3 | 207 | 75 | 0.0e+00 | ok |
| gate_up_proj | 1 | fp16_v0_naive | 4686.8 | 21 | 8 | 1.6e-06 | ok |
| gate_up_proj | 1 | fp16_v1_warp | 366.7 | 272 | 98 | 1.4e-07 | ok |
| gate_up_proj | 1 | fp16_v2_rows4 | 381.1 | 262 | 94 | 1.4e-07 | ok |
| gate_up_proj | 1 | fp16_v3_mma | 620.1 | 161 | 58 | 1.2e-06 | ok |
| gate_up_proj | 1 | fp16_v4_mma_wide | 549.0 | 182 | 66 | 1.3e-06 | ok |
| gate_up_proj | 1 | w4_v0_simple | 312.3 | 84 | 30 | 1.3e-07 | ok |
| gate_up_proj | 1 | w4_v1_fast | 311.1 | 84 | 30 | 3.5e-04 | ok |
| gate_up_proj | 1 | w4_v2_rows4 | 120.4 | 217 | 78 | 3.5e-04 | ok |
| gate_up_proj | 1 | w4_v3_mma | 140.0 | 187 | 67 | 1.9e-04 | ok |
| gate_up_proj | 1 | w4_v4_mma_wide | 130.4 | 201 | 72 | 1.9e-04 | ok |
| gate_up_proj | 1 | w8a8_v0_dp4a | 187.1 | 267 | 96 | 0.0e+00 | ok |
| gate_up_proj | 1 | w8a8_v1_rows4 | 196.1 | 255 | 92 | 0.0e+00 | ok |
| gate_up_proj | 4 | fp16_v0_naive | 3253.1 | 31 | 11 | 1.6e-06 | ok |
| gate_up_proj | 4 | fp16_v1_warp | 384.0 | 260 | 94 | 1.3e-07 | ok |
| gate_up_proj | 4 | fp16_v2_rows4 | 388.1 | 258 | 93 | 1.3e-07 | ok |
| gate_up_proj | 4 | fp16_v3_mma | 619.2 | 161 | 58 | 1.2e-06 | ok |
| gate_up_proj | 4 | fp16_v4_mma_wide | 582.0 | 172 | 62 | 1.3e-06 | ok |
| gate_up_proj | 4 | w4_v0_simple | 719.2 | 37 | 13 | 1.5e-07 | ok |
| gate_up_proj | 4 | w4_v1_fast | 718.9 | 37 | 13 | 3.8e-04 | ok |
| gate_up_proj | 4 | w4_v2_rows4 | 221.9 | 119 | 43 | 3.8e-04 | ok |
| gate_up_proj | 4 | w4_v3_mma | 133.2 | 198 | 72 | 1.8e-04 | ok |
| gate_up_proj | 4 | w4_v4_mma_wide | 126.5 | 209 | 75 | 1.8e-04 | ok |
| gate_up_proj | 4 | w8a8_v0_dp4a | 188.2 | 267 | 96 | 0.0e+00 | ok |
| gate_up_proj | 4 | w8a8_v1_rows4 | 204.5 | 246 | 89 | 0.0e+00 | ok |
| gate_up_proj | 8 | fp16_v0_naive | 2211.4 | 45 | 16 | 1.5e-06 | ok |
| gate_up_proj | 8 | fp16_v1_warp | 390.9 | 257 | 93 | 1.2e-07 | ok |
| gate_up_proj | 8 | fp16_v2_rows4 | 394.5 | 254 | 92 | 1.2e-07 | ok |
| gate_up_proj | 8 | fp16_v3_mma | 621.8 | 161 | 58 | 1.1e-06 | ok |
| gate_up_proj | 8 | fp16_v4_mma_wide | 623.2 | 161 | 58 | 1.2e-06 | ok |
| gate_up_proj | 8 | w4_v0_simple | 1123.8 | 24 | 9 | 1.4e-07 | ok |
| gate_up_proj | 8 | w4_v1_fast | 1003.4 | 27 | 10 | 3.6e-04 | ok |
| gate_up_proj | 8 | w4_v2_rows4 | 276.9 | 97 | 35 | 3.6e-04 | ok |
| gate_up_proj | 8 | w4_v3_mma | 132.5 | 202 | 73 | 1.8e-04 | ok |
| gate_up_proj | 8 | w4_v4_mma_wide | 130.3 | 205 | 74 | 1.8e-04 | ok |
| gate_up_proj | 8 | w8a8_v0_dp4a | 188.9 | 267 | 97 | 0.0e+00 | ok |
| gate_up_proj | 8 | w8a8_v1_rows4 | 208.8 | 242 | 87 | 0.0e+00 | ok |
| down_proj | 1 | fp16_v0_naive | 962.2 | 52 | 19 | 2.6e-06 | ok |
| down_proj | 1 | fp16_v1_warp | 182.1 | 274 | 99 | 2.2e-07 | ok |
| down_proj | 1 | fp16_v2_rows4 | 192.4 | 259 | 93 | 2.2e-07 | ok |
| down_proj | 1 | fp16_v3_mma | 227.7 | 219 | 79 | 4.1e-06 | ok |
| down_proj | 1 | fp16_v4_mma_wide | 198.3 | 251 | 91 | 3.7e-06 | ok |
| down_proj | 1 | w4_v0_simple | 59.3 | 220 | 80 | 2.5e-07 | ok |
| down_proj | 1 | w4_v1_fast | 57.9 | 226 | 81 | 4.1e-04 | ok |
| down_proj | 1 | w4_v2_rows4 | 54.1 | 241 | 87 | 4.1e-04 | ok |
| down_proj | 1 | w4_v3_mma | 66.4 | 197 | 71 | 2.1e-04 | ok |
| down_proj | 1 | w4_v4_mma_wide | 60.1 | 217 | 78 | 2.1e-04 | ok |
| down_proj | 1 | w8a8_v0_dp4a | 94.7 | 263 | 95 | 0.0e+00 | ok |
| down_proj | 1 | w8a8_v1_rows4 | 96.3 | 259 | 93 | 0.0e+00 | ok |
| down_proj | 4 | fp16_v0_naive | 1710.3 | 29 | 11 | 2.8e-06 | ok |
| down_proj | 4 | fp16_v1_warp | 192.7 | 259 | 93 | 2.6e-07 | ok |
| down_proj | 4 | fp16_v2_rows4 | 200.6 | 249 | 90 | 2.6e-07 | ok |
| down_proj | 4 | fp16_v3_mma | 217.4 | 230 | 83 | 3.9e-06 | ok |
| down_proj | 4 | fp16_v4_mma_wide | 201.8 | 247 | 89 | 4.0e-06 | ok |
| down_proj | 4 | w4_v0_simple | 354.3 | 37 | 13 | 2.7e-07 | ok |
| down_proj | 4 | w4_v1_fast | 352.5 | 37 | 13 | 3.8e-04 | ok |
| down_proj | 4 | w4_v2_rows4 | 105.8 | 124 | 45 | 3.8e-04 | ok |
| down_proj | 4 | w4_v3_mma | 73.2 | 180 | 65 | 2.0e-04 | ok |
| down_proj | 4 | w4_v4_mma_wide | 66.4 | 198 | 72 | 2.0e-04 | ok |
| down_proj | 4 | w8a8_v0_dp4a | 102.1 | 245 | 88 | 0.0e+00 | ok |
| down_proj | 4 | w8a8_v1_rows4 | 101.3 | 247 | 89 | 0.0e+00 | ok |
| down_proj | 8 | fp16_v0_naive | 3985.5 | 13 | 5 | 3.0e-06 | ok |
| down_proj | 8 | fp16_v1_warp | 327.5 | 153 | 55 | 2.5e-07 | ok |
| down_proj | 8 | fp16_v2_rows4 | 268.0 | 187 | 67 | 2.5e-07 | ok |
| down_proj | 8 | fp16_v3_mma | 217.4 | 230 | 83 | 4.4e-06 | ok |
| down_proj | 8 | fp16_v4_mma_wide | 207.4 | 241 | 87 | 4.0e-06 | ok |
| down_proj | 8 | w4_v0_simple | 703.0 | 19 | 7 | 2.6e-07 | ok |
| down_proj | 8 | w4_v1_fast | 697.9 | 19 | 7 | 3.7e-04 | ok |
| down_proj | 8 | w4_v2_rows4 | 196.4 | 68 | 24 | 3.7e-04 | ok |
| down_proj | 8 | w4_v3_mma | 76.1 | 175 | 63 | 2.2e-04 | ok |
| down_proj | 8 | w4_v4_mma_wide | 69.4 | 191 | 69 | 2.2e-04 | ok |
| down_proj | 8 | w8a8_v0_dp4a | 116.5 | 215 | 78 | 0.0e+00 | ok |
| down_proj | 8 | w8a8_v1_rows4 | 105.8 | 237 | 86 | 0.0e+00 | ok |
| lm_head | 1 | fp16_v0_naive | 21687.1 | 36 | 13 | 2.0e-06 | ok |
| lm_head | 1 | fp16_v1_warp | 2837.4 | 274 | 99 | 2.0e-07 | ok |
| lm_head | 1 | fp16_v2_rows4 | 2932.6 | 265 | 96 | 2.0e-07 | ok |
| lm_head | 1 | fp16_v3_mma | 5092.6 | 153 | 55 | 1.4e-06 | ok |
| lm_head | 1 | fp16_v4_mma_wide | 4736.2 | 164 | 59 | 1.2e-06 | ok |
| lm_head | 1 | w4_v0_simple | 1200.2 | 170 | 61 | 1.6e-07 | ok |
| lm_head | 1 | w4_v1_fast | 1416.9 | 144 | 52 | 4.1e-04 | ok |
| lm_head | 1 | w4_v2_rows4 | 812.6 | 251 | 91 | 4.1e-04 | ok |
| lm_head | 1 | w4_v3_mma | 1025.8 | 199 | 72 | 2.2e-04 | ok |
| lm_head | 1 | w4_v4_mma_wide | 963.0 | 212 | 77 | 2.2e-04 | ok |
| lm_head | 1 | w8a8_v0_dp4a | 1392.9 | 280 | 101 | 0.0e+00 | ok |
| lm_head | 1 | w8a8_v1_rows4 | 1467.2 | 266 | 96 | 0.0e+00 | ok |
| lm_head | 4 | fp16_v0_naive | 17241.0 | 45 | 16 | 1.8e-06 | ok |
| lm_head | 4 | fp16_v1_warp | 3011.3 | 259 | 94 | 1.8e-07 | ok |
| lm_head | 4 | fp16_v2_rows4 | 3031.7 | 257 | 93 | 1.8e-07 | ok |
| lm_head | 4 | fp16_v3_mma | 5200.6 | 150 | 54 | 1.3e-06 | ok |
| lm_head | 4 | fp16_v4_mma_wide | 6455.5 | 121 | 44 | 1.3e-06 | ok |
| lm_head | 4 | w4_v0_simple | 4041.8 | 51 | 18 | 1.6e-07 | ok |
| lm_head | 4 | w4_v1_fast | 3820.8 | 54 | 19 | 4.2e-04 | ok |
| lm_head | 4 | w4_v2_rows4 | 1206.5 | 171 | 62 | 4.2e-04 | ok |
| lm_head | 4 | w4_v3_mma | 1126.5 | 183 | 66 | 2.1e-04 | ok |
| lm_head | 4 | w4_v4_mma_wide | 1035.3 | 199 | 72 | 2.1e-04 | ok |
| lm_head | 4 | w8a8_v0_dp4a | 1495.9 | 262 | 95 | 0.0e+00 | ok |
| lm_head | 4 | w8a8_v1_rows4 | 1563.9 | 251 | 90 | 0.0e+00 | ok |
| lm_head | 8 | fp16_v0_naive | 19094.6 | 41 | 15 | 2.2e-06 | ok |
| lm_head | 8 | fp16_v1_warp | 4096.0 | 191 | 69 | 1.8e-07 | ok |
| lm_head | 8 | fp16_v2_rows4 | 3370.8 | 232 | 84 | 1.8e-07 | ok |
| lm_head | 8 | fp16_v3_mma | 5329.0 | 147 | 53 | 1.4e-06 | ok |
| lm_head | 8 | fp16_v4_mma_wide | 6846.2 | 114 | 41 | 1.5e-06 | ok |
| lm_head | 8 | w4_v0_simple | 7459.9 | 28 | 10 | 1.6e-07 | ok |
| lm_head | 8 | w4_v1_fast | 6889.7 | 30 | 11 | 4.2e-04 | ok |
| lm_head | 8 | w4_v2_rows4 | 2537.4 | 82 | 30 | 4.2e-04 | ok |
| lm_head | 8 | w4_v3_mma | 1262.0 | 165 | 60 | 2.3e-04 | ok |
| lm_head | 8 | w4_v4_mma_wide | 1097.0 | 190 | 69 | 2.3e-04 | ok |
| lm_head | 8 | w8a8_v0_dp4a | 2063.5 | 191 | 69 | 0.0e+00 | ok |
| lm_head | 8 | w8a8_v1_rows4 | 1585.0 | 249 | 90 | 0.0e+00 | ok |

## One Qwen3-4B decode step, matmuls only

36 x (qkv + o + gate_up + down) + lm_head (fp16 in every format). Floor = bytes / measured ceiling. vLLM measured 37.4 ms (fp16) and 15.9 ms (AWQ) per token end to end at B=1; the gap to these numbers is attention, norms, sampling and scheduling.

| format | B | matmul ms/step | floor ms | % of floor |
|---|---|---|---|---|
| fp16 | 1 | 29.73 | 29.05 | 98% |
| w4 | 1 | 11.73 | 9.69 | 83% |
| w8a8 | 1 | 16.86 | 15.96 | 95% |
| fp16 | 4 | 31.45 | 29.12 | 93% |
| w4 | 4 | 13.10 | 9.76 | 75% |
| w8a8 | 4 | 17.73 | 16.02 | 90% |
| fp16 | 8 | 34.20 | 29.22 | 85% |
| w4 | 8 | 13.65 | 9.86 | 72% |
| w8a8 | 8 | 19.30 | 16.10 | 83% |
