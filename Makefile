VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: setup test local compare results clean-logs kernels-test kernels-bench cuda-bench cuda-attention-bench cuda-sparse-bench kaggle-notebook kaggle-cuda-notebook plots

setup:            ## create venv and install everything
	python3 -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e ".[mac,dev,plots]"

test:             ## unit tests (no GPU, no network)
	$(BIN)/pytest -q

local:            ## benchmark [local] variants on this Mac
	$(BIN)/inferlab-local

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
