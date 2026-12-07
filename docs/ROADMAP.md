# Roadmap

## Goal

Build a collection of fast, tested Metal kernels for Apple silicon that anyone can install from Python or Swift. Every kernel has a NumPy reference, a Metal implementation checked against it, a Swift host, and a benchmark against the built-in op.

Kernels are picked from real workloads. Profile a model, find where the built-in Metal ops in MPS or MLX fall back to the CPU or lose clearly, and write a kernel there. A kernel that cannot beat or fill in for a built-in op does not belong here.

## Per-kernel workflow

Start from `kernels/_template`. The `.metal` file is the only copy of the shader.

Before writing a kernel, check whether MPS or MLX already covers the op. The benchmark against that built-in op is how a custom kernel justifies itself.

### 1. NumPy reference

Put a NumPy implementation in `reference/<name>.py`. NumPy only: no MLX and no PyTorch. The function documents the shapes and dtypes it accepts and is the oracle the tests compare against.

### 2. Metal kernel from Python

Add `kernels/<name>/<name>.metal` and a `README.md` that states inputs, outputs, shapes, dtypes, and threadgroup assumptions.

Call that source from Python with MLX `mx.fast.metal_kernel` and/or PyTorch MPS `torch.mps.compile_shader`. Compare outputs to the NumPy reference on Apple silicon, and record the tolerance in the kernel README. The pytest that launches the kernel uses the `metal` marker so it skips when no Metal device is available.

### 3. Swift host

After the Python check matches the reference, add a Swift API on the `MetalKernels` package that loads the same `.metal` file. The Swift package does not wrap the Python package. Both hosts read the file in `kernels/`.

### 4. Benchmark

Add a script under `bench/` that times the kernel against the built-in framework implementation (MPS, MLX, or Metal Performance Shaders) when one exists. Publish the command, the shapes, the dtypes, and the machine. Leave the script out when there is no built-in op to compare, and say that in the kernel README.

## Kernels

### FlashAttention hd32

Fused FlashAttention-style scaled dot-product attention for head dim 32. The SAM 3 detector encoder calls it at `[1, 8, 5184, 32]` in bfloat16, six times per image. The collection currently has this one kernel; more get added when profiling finds a gap.

Benchmarking uses `bench/flash_attention_hd32.py` and `bench/run_mac.sh`. The JSONL and results table are committed in the repo. Through v6 the harness timed a frozen copy of v1 (`bench/baselines/flash_attention_hd32_v1.metal`); from v7 it times a frozen copy of v6 (`bench/baselines/flash_attention_hd32_v6.metal`, the kernel merged in `b2e6847`) interleaved with the candidate and the built-in on every iteration, in a position- and order-balanced rotation, at 102 timed iterations plus 12 warmup by default, and records a speed gate. From v7.1 it also times fp32, and pairs bf16 against a frozen v7 (`bench/baselines/flash_attention_hd32_v7.metal`, the kernel merged in `8917b5a`) and fp32 against the frozen v6, with one record per dtype; see [bench/README.md](../bench/README.md) for the v7.1 rules (CI upper bound ≤ 1.01 for both dtypes). Through v7, same-iteration samples are paired: the candidate passes only if the bootstrap 95% CI (10,000 resamples, fixed seed) of the median candidate/baseline time ratio lies entirely below 1. The earlier rule (median below v1's and outside v1's p10–p90 range) flagged a true 5% gain only about half the time, because v1's MLX p10–p90 is about ±4%. The same paired CI of the MPS candidate over MPS SDPA is the M3 target check and does not gate the version.


## Workloads

### SAM 3

[SAM 3](https://github.com/facebookresearch/sam3) is Meta's promptable segmentation model for images and video. Its published implementation is PyTorch and targets CUDA. It is the first workload profiled here, and the aim for it is a full image and video pass on Metal with no CUDA dependency.

#### Op inventory

Traced in [sam3-op-inventory.md](sam3-op-inventory.md). One random-init forward pass at 1008px is 6.379e12 rank FLOPs: matmul 75.8%, attention 18.4%, convolution 5.7%. The vision encoder is 84.6% of that. The write-up has the shapes, the CUDA blockers, and the source review of PyTorch MPS 2.15.0 and MLX 0.32.4.

MPS and MLX already have matmul, SDPA, convolution, layer norm, and GELU. The M3 Max timings in [bench/sam3_shapes/results](../bench/sam3_shapes/results/m3-max-2026-11-18.md) show no CPU fallbacks. The collection currently has one kernel, FlashAttention hd32: MLX is about 2x slower than PyTorch on the detector attention at head size 32, and MLX fused SDPA falls back at that head dim. More kernels get added when profiling finds a gap. A 3×3 convolution kernel was started earlier because PyTorch MPS is about 2x slower than MLX on the 3×3 and transposed 2×2 convolutions; that kernel is no longer in the repository. `aten._addmm_activation` is a call to split into linear plus GELU, not a new kernel, until a profile says otherwise.

#### MPS baseline

`metal_kernels.integrations.sam3.install()` patches the pinned SAM 3 checkout so the image path and the tracker run on CPU or MPS with built-in ops. It does not fork SAM 3. The Mac timings for the inventory's top shapes are [bench/sam3_shapes](../bench/sam3_shapes/README.md).

#### Later

Weight loading and a demo sit on top of the baseline above.

## Distribution

The `.metal` shader in `kernels/` is the source of truth. Python and Swift hosts load that file.

The Python package is registered on PyPI early as a source-plus-shader wheel: the sdist and wheel vendor the `.metal` sources, which compile on first launch. A later macOS arm64 wheel can add a precompiled `.metallib`.

### Source release

v0.1.0 is the first source release: FlashAttention for head dim 32. Install from a checkout, as the README describes, or from PyPI with `pip install metal-kernels` once that package is published.

### PyPI

The `metal-kernels` package ships the shared `.metal` sources. Publishing each version to PyPI is a separate, versioned step. A later macOS arm64 wheel can bundle a precompiled `.metallib` with the same PyTorch MPS and MLX entry points.

### Swift package

The in-repo `MetalKernels` package already loads the shared shader. A versioned SwiftPM distribution of that package is optional, and only worth doing if someone needs to depend on it without a checkout.

### Upstreaming

The higher-impact path is to take the small-head-dim attention kernel upstream: an MLX change, or a PyTorch MPS SDPA path for small head dims. This repository stays the place to build and measure the kernel.
