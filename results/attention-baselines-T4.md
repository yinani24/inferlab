# Decode attention baselines on Tesla T4

Same shapes and fp16 cache as `attention-cuda-T4.md`; read ceiling 271 GB/s (256 MB reduction). torch 2.14.0+cu130, flashinfer 0.7.3, vllm 0.34.0. `36 layers` = time x 36. `err` vs exact fp32 attention.

| shape | baseline | how | us | GB/s | % ceiling | 36 layers ms | err | check |
|---|---|---|---|---|---|---|---|---|
| B=8, L=4096 | torch-sdpa-gqa | PyTorch SDPA with enable_gqa | 2948.2 | 46 | 17 | 106.13 | 2.3e-05 | ok |
| B=8, L=4096 | torch-sdpa-repeat | repeat_kv + SDPA (Hugging Face transformers' path) | 6053.5 | 22 | 8 | 217.93 | 2.3e-05 | ok |
| B=8, L=4096 | torch-matmul | cuBLAS q.K^T, softmax, P.V; GQA folded into the matmul | 982.3 | 137 | 50 | 35.36 | 3.7e-05 | ok |
| B=8, L=4096 | flashinfer | FlashInfer batch decode, paged KV (16) |  |  |  |  |  | unavailable (RuntimeError: Ninja build failed. Ninja output:) |
| B=8, L=4096 | vllm-triton | vLLM Triton unified_attention, paged KV (16) | 3882.3 | 35 | 13 | 139.76 | 2.3e-05 | ok |
| B=1, L=32768 | torch-sdpa-gqa | PyTorch SDPA with enable_gqa | 1945.6 | 69 | 25 | 70.04 | 6.0e-06 | ok |
| B=1, L=32768 | torch-sdpa-repeat | repeat_kv + SDPA (Hugging Face transformers' path) | 7791.9 | 17 | 6 | 280.51 | 6.0e-06 | ok |
| B=1, L=32768 | torch-matmul | cuBLAS q.K^T, softmax, P.V; GQA folded into the matmul | 1602.5 | 84 | 31 | 57.69 | 1.0e-05 | ok |
| B=1, L=32768 | flashinfer | FlashInfer batch decode, paged KV (16) |  |  |  |  |  | unavailable (RuntimeError: Ninja build failed. Ninja output:) |
| B=1, L=32768 | vllm-triton | vLLM Triton unified_attention, paged KV (16) | 8829.7 | 15 | 6 | 317.87 | 6.0e-06 | ok |
| B=32, L=1024 | torch-sdpa-gqa | PyTorch SDPA with enable_gqa | 983.7 | 137 | 51 | 35.41 | 4.5e-05 | ok |
| B=32, L=1024 | torch-sdpa-repeat | repeat_kv + SDPA (Hugging Face transformers' path) | 6123.1 | 22 | 8 | 220.43 | 4.5e-05 | ok |
| B=32, L=1024 | torch-matmul | cuBLAS q.K^T, softmax, P.V; GQA folded into the matmul | 1188.3 | 113 | 42 | 42.78 | 9.6e-05 | ok |
| B=32, L=1024 | flashinfer | FlashInfer batch decode, paged KV (16) |  |  |  |  |  | unavailable (RuntimeError: Ninja build failed. Ninja output:) |
| B=32, L=1024 | vllm-triton | vLLM Triton unified_attention, paged KV (16) | 3135.6 | 43 | 16 | 112.88 | 4.5e-05 | ok |
