# Changelog

## 0.5.0 (2026-12-27)

- `Sequence::export` and `Sequence::import` copy keys and values out of and into a sequence, for example to store a conversation in a file
- `Sequence::unique_bytes` counts memory shared by branches once, and `Sequence::release_gpu_copy` frees the GPU memory of an idle conversation
- `EngineBuilder::probe_command` starts the probe with arguments, for extension modules of other languages
- A machine without a GPU is no longer remembered as such for seven days, so a newly installed driver is found at the next start

## 0.4.1 (2026-12-27)

- Documentation only: installation from PyPI with offline machines, embedding into a server, weights from GGUF files, and the release procedure

## 0.4.0 (2026-12-27)

- Python package with NumPy arrays, type stubs, and wheels for Windows, Linux, and macOS
- The probe works from Python without setup: it runs in a second interpreter
- `python` feature for the extension module; the library is now also built as a `cdylib`
- Programs without a console no longer open a window while the GPU is tested on Windows
- `ProbeReport::failure` no longer starts with a repeated "unsupported:"

## 0.3.0 (2026-12-26)

- `ProgramBuilder::attention`: causal attention with grouped key heads and rotary position embedding, on the CPU and the GPU
- `Sequence`, `Kernel::sequence`, `Kernel::extend`, and `Kernel::extend_with` for the keys and values of earlier rows. A sequence can be cloned and truncated, and can change devices between calls.
- `ProgramBuilder::grouped_rms_norm`
- A long GPU program is sent in several submissions, so that a whole model in one program does not run into the time limit of the driver
- `gpu_memory_budget` also counts keys and values
- The probe tests attention
- The benchmark has a transformer layer: `bench -- layer`

## 0.2.0 (2026-12-26)

- 8-bit integer kernels for Q4_K and Q6_K on the GPU. The probe adopts them only if they pass the self test and beat the `f32` kernels.
- `Precision::Fast` now means the same integer arithmetic on both devices. Rows computed by the GPU change slightly from 0.1.0; use `Precision::Exact` for `f32` activations.
- Common shaders ship precompiled for DirectX 12, which makes the integer instructions available on Windows and shortens the first run
- The GPU part of a split is a multiple of 32 rows, previously 16
- `Policy::Auto` accounts for the power that the CPU takes away from an integrated GPU. It splits only when both devices have similar speed and otherwise prefers the GPU.
- Measurements are refined separately for short and long calls. They are no longer written back to the cache when the engine is dropped.
- `ProbeReport::integer` and the environment variable `ACE_GPU_INTEGER`
- Fixed a delay of about one second per shader on some Intel drivers
- Fixed a race that reported a working GPU as lost when one thread compiled a program while another ran a kernel
- Fixed `Policy::Auto` trying losing options far more often than the intended 1 percent
- Fixed the probe giving up after 20 seconds regardless of `gpu_timeout`
- Fixed compiler warnings on ARM

## 0.1.0 (2026-12-26)

First version.

- `ProgramBuilder` for row-wise computations, with fusion of elementwise operations
- CPU backend: `f32` kernels and 8-bit integer kernels for Q4_K and Q6_K, selected at run time among AVX-512, AVX2, and portable code
- GPU backend on `wgpu`: `f32`, Q4_K, and Q6_K products, one submission per program
- Automatic choice of the CPU, the GPU, or a split, with a cost model that keeps learning
- GPU probe in a child process that detects crashes, hangs, and wrong answers before the device is opened
- Recovery on the CPU when the GPU fails during a call
- `Region` and `run_split` for custom kernels
- `ace-probe` diagnostic program and a benchmark example
