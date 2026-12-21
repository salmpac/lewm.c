CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -ffp-contract=fast
NVCC ?= nvcc
ARCH ?= native
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
CUDA_LIBS ?= -lcublas
OMPFLAGS ?= -fopenmp
BLAS ?= $(if $(filter Darwin,$(shell uname -s)),-framework Accelerate,-lopenblas)

.PHONY: all demo cuda check verify lint
all: train_lewm

train_lewm: src/train_lewm.c
	$(CC) $(CFLAGS) $< -lm -o $@

demo.bin:
	$(PYTHON) scripts/pack.py --demo $@

demo: train_lewm demo.bin
	./train_lewm --data demo.bin --model tiny --batch 8 --steps 40 --log 10

train_lewm_blas: src/train_lewm.c
	$(CC) $(CFLAGS) -DUSE_BLAS $< $(BLAS) -lm -o $@

train_lewm_omp: src/train_lewm.c
	$(CC) $(CFLAGS) $< $(OMPFLAGS) -lm -o $@

cuda: train_lewm_native train_lewm_native_fp16 train_lewm_cuda train_lewm_fp16 train_lewm_tf32

train_lewm_native_fp16: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 $< -o $@

train_lewm_hopper: src/train_lewm.cu src/split_k_experiment.h
	$(NVCC) $(filter-out -arch=%,$(NVFLAGS)) -gencode arch=compute_90a,code=sm_90a -DFP16 -DHOPPER $< -o $@

train_lewm_native: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) $< -o $@

train_lewm_cuda: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_fp16: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DFP16 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

train_lewm_tf32: src/train_lewm.cu
	$(NVCC) $(NVFLAGS) -DTF32 -DUSE_CUBLAS $< $(CUDA_LIBS) -o $@

check: train_lewm
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m pre_commit run --all-files

DATA ?= test.bin
verify: train_lewm
	$(PYTHON) scripts/verify.py ./train_lewm "$(DATA)" --model lewm --dropout 0.1
