VENV ?= .venv
BIN := $(VENV)/bin
VARIANTS ?= bf16,fp8,fp8_kv
GPU ?= H100
WORKLOAD ?= chat

.PHONY: setup test local cloud compare results modal-login clean-logs keygen serve deploy stop chat bench-remote kernels-test kernels-bench cuda-bench cuda-attention-bench cuda-sparse-bench kaggle-notebook kaggle-cuda-notebook plots

setup:            ## create venv and install everything
	python3 -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e ".[mac,cloud,dev,plots]"

test:             ## unit tests (no GPU, no network)
	$(BIN)/pytest -q

local:            ## benchmark [local] variants on this Mac
	$(BIN)/inferlab-local

modal-login:      ## one-time: opens browser to link your Modal account
	$(BIN)/modal setup

cloud:            ## benchmark [cloud] variants on a Modal GPU: make cloud VARIANTS=fp8,sglang_fp8 GPU=H100
	$(BIN)/modal run -m inferlab.modal_app --variants $(VARIANTS) --gpu $(GPU) --workload $(WORKLOAD)

VARIANT ?= fp8
MODEL ?= Qwen/Qwen3-8B
APP := inferlab-serve-$(subst _,-,$(VARIANT))

keygen:           ## once: random API key into .env (gitignored)
	@test -f .env && echo ".env exists, keeping it" || \
	  (echo "INFERLAB_API_KEY=$$(openssl rand -hex 24)" > .env && chmod 600 .env && echo "wrote .env")

serve: keygen     ## dev endpoint, lives until Ctrl-C: make serve VARIANT=fp8
	VARIANT=$(VARIANT) GPU=$(GPU) $(BIN)/modal serve -m inferlab.modal_serve

deploy: keygen    ## persistent endpoint, scales to zero after 5 idle min
	VARIANT=$(VARIANT) GPU=$(GPU) $(BIN)/modal deploy -m inferlab.modal_serve

stop:             ## remove a deployed endpoint: make stop VARIANT=fp8
	$(BIN)/modal app stop $(APP)

chat:             ## one streamed request: make chat URL=https://...modal.run
	@set -a; . ./.env; set +a; curl -sN $(URL)/v1/chat/completions \
	  -H "Authorization: Bearer $$INFERLAB_API_KEY" -H "Content-Type: application/json" \
	  -d '{"model":"$(MODEL)","stream":true,"max_tokens":200,"messages":[{"role":"user","content":"Explain why LLM decode is memory-bound, in 3 sentences."}]}' \
	  | sed -n 's/^data: //p' | grep -v DONE | $(BIN)/python -c "import sys,json;[print((json.loads(l)['choices'] or [{}])[0].get('delta',{}).get('content') or '',end='',flush=True) for l in sys.stdin]"; echo

bench-remote:     ## benchmark a live endpoint from this Mac: make bench-remote URL=https://...
	@set -a; . ./.env; set +a; $(BIN)/inferlab-bench --url $(URL) --model $(MODEL) \
	  --concurrency 1,8,32,128 --max-tokens 256 --label remote-$(VARIANT) \
	  --out results/remote-$(VARIANT)-chat.json

compare:          ## print tables of every result file
	$(BIN)/inferlab-compare results/*.json

results:          ## rebuild results/README.md from the result files
	$(BIN)/inferlab-compare results/*.json --md results/README.md

plots:            ## redraw results/plots/*.png from the attention result tables (needs .[plots])
	$(BIN)/python notebooks/plot_attention.py

clean-logs:
	rm -rf logs

# ---------------------------------------------------------------- C++ / Metal kernels
KB := kernels/build
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Ikernels/common

$(KB)/test_ref: kernels/tests/test_ref.cpp kernels/common/attention_ref.hpp
	@mkdir -p $(KB)
	clang++ $(CXXFLAGS) $< -o $@

$(KB)/bench_metal: kernels/metal/bench_metal.mm kernels/common/attention_ref.hpp
	@mkdir -p $(KB)
	clang++ $(CXXFLAGS) -fobjc-arc $< -framework Metal -framework Foundation -o $@

$(KB)/test_gemv_ref: kernels/tests/test_gemv_ref.cpp kernels/common/gemv_ref.hpp
	@mkdir -p $(KB)
	clang++ $(CXXFLAGS) $< -o $@

$(KB)/test_sparse_ref: kernels/tests/test_sparse_ref.cpp kernels/common/sparse_ref.hpp kernels/common/attention_ref.hpp
	@mkdir -p $(KB)
	clang++ $(CXXFLAGS) $< -o $@

kernels-test: $(KB)/test_ref $(KB)/test_gemv_ref $(KB)/test_sparse_ref   ## C++ reference self-tests
	./$(KB)/test_ref
	./$(KB)/test_gemv_ref
	./$(KB)/test_sparse_ref

kernels-bench: $(KB)/bench_metal   ## run + verify every Metal kernel, write results table
	./$(KB)/bench_metal --md results/kernels-metal-M4.md

# CUDA (NVIDIA GPU + nvcc; default target T4 = sm_75, e.g. make cuda-bench ARCH=sm_89)
NVCC ?= nvcc
ARCH ?= sm_75
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Ikernels/common

$(KB)/bench_gemv: kernels/cuda/bench_gemv.cu kernels/cuda/gemv_kernels.cuh kernels/cuda/common.cuh kernels/common/gemv_ref.hpp
	@mkdir -p $(KB)
	$(NVCC) $(NVCCFLAGS) $< -o $@

ATTN_DEPS := kernels/cuda/attention_kernels.cuh kernels/cuda/attention_tc.cuh kernels/cuda/common.cuh \
             kernels/common/attention_ref.hpp kernels/common/kv_file.hpp

$(KB)/bench_attention: kernels/cuda/bench_attention.cu $(ATTN_DEPS)
	@mkdir -p $(KB)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(KB)/bench_sparse: kernels/cuda/bench_sparse.cu kernels/cuda/attention_sparse.cuh kernels/common/sparse_ref.hpp $(ATTN_DEPS)
	@mkdir -p $(KB)
	$(NVCC) $(NVCCFLAGS) $< -o $@

cuda-bench: $(KB)/bench_gemv   ## run + verify every CUDA matmul kernel, write results table
	./$(KB)/bench_gemv --md results/kernels-cuda-T4.md

cuda-attention-bench: $(KB)/bench_attention   ## run + verify every CUDA attention kernel
	./$(KB)/bench_attention --md results/attention-cuda-T4.md

cuda-sparse-bench: $(KB)/bench_sparse   ## run + verify v11 sparse (Quest) attention vs dense v10
	./$(KB)/bench_sparse --md results/attention-sparse-T4.md

# ---------------------------------------------------------------- Kaggle (free T4 GPUs)
kaggle-notebook:   ## regenerate notebooks/kaggle_vllm_t4.ipynb from the current bench code
	$(BIN)/python notebooks/build_kaggle.py

kaggle-cuda-notebook:   ## regenerate notebooks/kaggle_cuda_t4.ipynb from kernels/
	$(BIN)/python notebooks/build_kaggle_cuda.py
