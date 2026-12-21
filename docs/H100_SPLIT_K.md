# H100 split-K experiments

Run these instructions on a reserved NVIDIA H100 with CUDA Toolkit 13.0 or a compatible newer toolkit, `nvcc`, `make`, and Python 3. NumPy is required for the gradient preflight. Run one training process at a time and keep the same device, clocks, input and environment across both branches.

| Fork branch | Kernel under test | Build targets |
|---|---|---|
| `h100/portable-splitk` | Portable FP16 tensor-core GEMM, `sm_90` | `train_lewm_native_fp16 train_lewm_fp16` |
| `h100/hopper-splitk` | Hopper WGMMA/TMA GEMM, `sm_90a` | `train_lewm_hopper train_lewm_fp16` |

Use a separate checkout per branch so that `make` cannot reuse a CUDA binary built from the other branch.

```bash
git clone --branch h100/portable-splitk https://github.com/salmpac/lewm.c.git lewm-portable
git clone --branch h100/hopper-splitk https://github.com/salmpac/lewm.c.git lewm-hopper
```

Prepare or reuse one packed Push-T input with 224×224 source frames. Save its digest with the run. The same file should be used in both checkouts. [`README.md`](../README.md) explains how to pack Push-T. A small subset of expert replays can be packed with `scripts/pack.py --demos 3 --replays 1`.

```bash
export CUDA_VISIBLE_DEVICES=0  # Select the reserved H100.
export DATA=/absolute/path/to/packed-pusht.bin
sha256sum "$DATA"
nvcc --version

# Inside lewm-portable
make ARCH=sm_90 train_lewm_native_fp16 train_lewm_fp16
./train_lewm_native_fp16 --model lewm --batch 128 --split-k 4 --plan
python3 scripts/benchmark_h100_splitk.py --mode portable --data "$DATA" --check-gradients

# After that sweep finishes, inside lewm-hopper
make ARCH=sm_90 train_lewm_hopper train_lewm_fp16
./train_lewm_hopper --model lewm --batch 128 --split-k 4 --plan
python3 scripts/benchmark_h100_splitk.py --mode hopper --data "$DATA" --check-gradients
```

`--split-k auto` preserves the branch's original heuristic. The explicit `1,2,4,8,16` cases change only eligible weight-gradient GEMMs and clamp the requested count to the number of available reduction tiles. `1` avoids the split reduction. The cuBLAS FP16 binary is a separate reference. CUDA Graphs stay enabled in the normal run. Keep `LEWM_NO_GRAPH`, `LEWM_NO_FLASH`, `LEWM_PROFILE`, and `LEWM_STREAM` unset for the main comparison.

The numerical preflight compares each variant with the same branch's `auto` at batch 7, including a partial tile, and checks the relative L2 distance of FP32 parameter gradients. It stops before timing if the error exceeds `0.003`. Split-K changes the order of atomic accumulation, so compare using tolerance. Logs report the actual min/max partitions on host dispatches, including those captured into CUDA Graphs. The dispatch count is independent of the number of graph replays.

The timed sweep uses batch 128, seed 3072, 60 total steps, 10 warmup steps and three repeats. Every process starts with the same initialization and sample order. The runner rotates the case order and ranks median full optimizer-step time. If batch 128 exceeds the GPU's memory budget, pick a smaller common batch with `--batch` and record it. If two candidates finish close together, repeat the sweep with `--repeat 5` before choosing. Return `metadata.json`, `runs.csv`, `medians.csv`, `gradient-check.csv`, the raw logs and the input digest. Report the lower median relative to `auto` and cuBLAS on the same GPU. Keep separate results for other H100 variants or clock settings.

To inspect commands without a GPU, add `--dry-run`. The trainer's `--plan` also runs without an NVIDIA device after a CUDA build.
