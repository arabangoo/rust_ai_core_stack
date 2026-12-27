# rust_adaptive_compute_engine

A library for Rust and Python that runs one computation on the CPU, the GPU, or both at the same time, whichever is fastest on the current machine. It is also called ACE, the Adaptive Compute Engine.

You describe what happens to one row of data: matrix products, normalization, elementwise functions, and attention to earlier rows. The engine compiles that description for both devices, measures them, and decides for each call which device gets which rows. If no GPU is usable, the same program runs on the CPU.

This document is the complete developer manual. It covers installation, the execution model, both APIs, embedding, measured performance, limits, and how the package is built and released.

| Property | Current source tree |
| --- | --- |
| Package version | `0.5.0`, alpha; see [CHANGELOG.md](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/CHANGELOG.md) |
| Rust | Edition 2024, Rust 1.89 or later |
| Python | CPython 3.9 or later with NumPy 1.21 or later; wheels need no Rust toolchain |
| Default dependencies | `rayon`, `half`, and, through the `gpu` feature, `wgpu` 30, `pollster`, `bytemuck` |
| GPU access | DirectX 12, Vulkan, or Metal through `wgpu`; no vendor toolkit |
| Published package | [PyPI](https://pypi.org/project/rust_adaptive_compute_engine/) for Python. Not on crates.io; Rust projects depend on the Git repository |
| License | Apache-2.0 |

On the laptop used for development, a language model reads a 512-token prompt 3.2 times as fast with this library as with optimized CPU kernels. The GPU of that laptop is two to three times as fast as its CPU, so the engine mostly picks the GPU alone for long calls and the CPU for short ones; splitting pays off when the two have similar speed. [Performance](#14-performance) has the conditions, a faster alternative for Intel graphics, and the cases that do not gain.

## Research foundations

These references motivate the design. They do not certify results on other hardware.

| Reference | Connection to this library |
| --- | --- |
| Luk, Hong, and Kim, [Qilin](https://www.doi.org/10.1145/1669112.1669121), MICRO 2009 | Choosing the CPU and GPU shares of one kernel from measured execution times |
| Nozal and Bosque, [Exploiting co-execution with oneAPI](https://arxiv.org/abs/2106.01726), Euro-Par 2021 | One kernel shared by an Intel CPU and its integrated GPU; co-execution pays off with dynamic policies |
| [FusionML](https://arxiv.org/abs/2607.22785), 2026 preprint | Row splits for transformer prefill, ratios calibrated under contention, and a gate that keeps the baseline as an option |
| [Dispatch Overhead, Not Kernel Quality](https://arxiv.org/abs/2608.08730), 2026 preprint | The number of GPU dispatches can dominate; motivates one submission per program |
| [GPU Goldmines](https://arxiv.org/abs/2610.17321), 2026 preprint | Tuned settings transfer poorly between devices; motivates measuring on each machine |
| [Optimizing LLM Inference on Heterogeneous Edge SoCs](https://arxiv.org/abs/2612.05714), 2026 preprint | A device call can succeed and return a wrong answer; motivates the self test in the probe |

## Contents

1. [Capabilities and scope](#1-capabilities-and-scope)
2. [Quick start](#2-quick-start)
3. [Installation and features](#3-installation-and-features)
4. [Execution model](#4-execution-model)
5. [Describing a program](#5-describing-a-program)
6. [Weights](#6-weights)
7. [Policies, precision, and reproducibility](#7-policies-precision-and-reproducibility)
8. [Opening a GPU safely](#8-opening-a-gpu-safely)
9. [Failures and reports](#9-failures-and-reports)
10. [Rust API reference](#10-rust-api-reference)
11. [Python API reference](#11-python-api-reference)
12. [Embedding into a program or service](#12-embedding-into-a-program-or-service)
13. [Bringing your own kernel](#13-bringing-your-own-kernel)
14. [Performance](#14-performance)
15. [Platform support, limits, and troubleshooting](#15-platform-support-limits-and-troubleshooting)
16. [Build and test](#16-build-and-test)
17. [Repository layout](#17-repository-layout)
18. [License](#18-license)

## 1. Capabilities and scope

- Compile a chain of row-wise operations once and run it on the CPU, the GPU, or both.
- Run whole transformer layers, including causal attention with a key and value cache, on either device. The cache can move between devices from one call to the next.
- Multiply by `f32`, Q4_K, and Q6_K weights. The quantized layouts match GGUF files byte for byte.
- Decide per call how many rows each device gets, from times measured on this machine, and keep adjusting as the machine heats up or gets busy.
- Test each GPU backend in a separate process first, so that a driver that crashes or computes wrong answers is found before your process touches it.
- Recompute the GPU's rows on the CPU when the GPU fails during a call.
- Plug in your own device code through the `Region` trait and use only the splitter.
- Do all of this from Python with NumPy arrays, except for custom `Region` code.

| Good fit | Poor fit |
| --- | --- |
| Work where each output row depends on one input row: dense layers, activations, projections, feature transforms | Work that mixes rows in other ways than causal attention: sorting, prefix sums, bidirectional attention |
| Transformer layers that read many positions at once, such as a prompt | Speeding up one row per call, such as token-by-token text generation; it works, on the CPU, at CPU speed |
| CPU and GPU of comparable speed, typically an integrated GPU | A GPU many times faster than the CPU; the engine will mostly pick the GPU alone |

Programs with attention use one device per call. For all others, the gain of a split cannot exceed `1 + slower speed / faster speed`: 2 for equal devices, 1.2 when one is five times faster.

The library does not read model files, tokenize text, or generate tokens. It is the compute layer such a program calls.

## 2. Quick start

### Rust

```rust,no_run
use rust_adaptive_compute_engine::*;

fn main() -> Result<()> {
    // Must come first: the engine may start this program again to test the GPU.
    probe_hook();
    let engine = Engine::default();

    // y = tanh(x * W + bias)
    let (inputs, outputs) = (768, 1024);
    let weight = Weight::from_f32(inputs, outputs, &vec![0.001; inputs * outputs])?;
    let mut b = ProgramBuilder::new(inputs);
    let x = b.input();
    let y = b.matmul(x, &weight)?;
    let bias = b.constant(vec![0.1; outputs]);
    let y = b.binary(Binary::Add, y, bias)?;
    let y = b.unary(Unary::Tanh, y)?;
    let kernel = engine.compile(&b.finish(y)?)?;

    let rows = 256;
    let input = vec![0.5; rows * inputs];
    let mut output = vec![0.0; rows * outputs];
    let report = kernel.run(&input, &mut output)?;
    println!("{:?}, {} rows on the GPU", report.elapsed, report.gpu_rows);
    Ok(())
}
```

Input and output are row-major `f32` slices. The number of rows follows from their length, so one kernel serves calls of any size.

[examples/quickstart.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/examples/quickstart.rs) is a runnable version.

### Python

```bash
pip install rust_adaptive_compute_engine
```

```python
import numpy as np
import rust_adaptive_compute_engine as ace

engine = ace.Engine()

# y = tanh(x @ w.T + bias)
w = np.full((1024, 768), 0.001, dtype=np.float32)  # (outputs, inputs)
b = ace.ProgramBuilder(768)
y = b.matmul(b.input(), ace.Weight.from_f32(w))
y = b.binary("add", y, b.constant(np.full(1024, 0.1, dtype=np.float32)))
kernel = engine.compile(b.finish(b.unary("tanh", y)))

x = np.full((256, 768), 0.5, dtype=np.float32)
out, report = kernel.run(x)
print(out.shape, report)
```

No probe setup is needed. See the [Python API reference](#11-python-api-reference).

### The first run

In both languages the first run takes a few seconds to test the GPU, compile shaders, and measure both devices. The results go to a [cache directory](#10-rust-api-reference) and are reused by later runs.

## 3. Installation and features

### Python from PyPI

```bash
pip install rust_adaptive_compute_engine             # or -U to upgrade
pip install rust_adaptive_compute_engine==0.5.0      # alpha: pin the version in projects
python -c "import rust_adaptive_compute_engine as ace; print(*ace.Engine(cache=False).probe_reports, sep='\n')"
```

The last command tests the GPU and prints what the engine can use, or why it cannot. The package needs only NumPy.

| Platform | What pip installs |
| --- | --- |
| Windows x86-64 | Wheel |
| Linux x86-64 and ARM64, glibc 2.17 or later | Wheel |
| macOS 10.12 or later on Intel, 11 or later on Apple silicon | Wheel |
| Others, such as Alpine Linux or Windows on ARM | Source distribution; needs Rust 1.89 or later and is not tested |

One wheel serves all versions of CPython from 3.9 (`abi3`). PyPy and the free-threaded builds of CPython are not tested.

For a machine without Internet access, download on a connected one with the same platform and Python version, then copy the directory:

```bash
pip download -d wheels rust_adaptive_compute_engine==0.5.0
pip install --no-index --find-links wheels rust_adaptive_compute_engine
```

### What the GPU needs

Windows and macOS need nothing besides the graphics driver. Linux needs a Vulkan driver and the loader `libvulkan.so.1`; minimal container images have neither, and the engine then uses the CPU.

### Rust from Git

```toml
[dependencies]
rust_adaptive_compute_engine = { git = "https://github.com/arabangoo/rust_adaptive_compute_engine", tag = "v0.5.0" }
```

| Feature | Default | Effect |
| --- | --- | --- |
| `gpu` | on | Adds the `wgpu` backend, `probe_hook`, `Backend`, `ProbeReport`, the GPU methods of `EngineBuilder`, and the `ace-probe` program |
| `python` | off | The Python extension module; used by the wheel build, not by Rust programs |

With `default-features = false` the crate is a CPU engine without graphics dependencies. Programs, weights, policies, and `run_split` stay the same.

No compiler flags are needed. CPU kernels for AVX-512 and AVX2 are chosen at run time. On Windows the crate carries the common shaders in compiled form, because the shader compiler that ships with the system does not know the integer dot-product instructions of modern GPUs. Your users install nothing. Elementwise combinations that are not included are compiled by the system on first use.

## 4. Execution model

1. **Lowering.** Unused operations are dropped, consecutive elementwise operations are fused, and intermediate values are assigned to reusable buffers. Both devices execute the same list of stages.
2. **Compilation.** The CPU backend repacks quantized weights for its integer kernels. The GPU backend uploads its own copy of the weights and builds the shaders.
3. **Measurement.** When a program shape is seen for the first time, both devices are timed at 32 and 128 rows. Programs with the same structure, widths, and formats share one record, so the repeated layers of a model are measured once.
4. **Choosing.** A program without attention can be split: the first rows go to the GPU, in multiples of 32, and the rest to the CPU. Each device writes to its own part of the caller's output. All stages of the GPU part are sent in one submission, or in a few for programs as large as a whole model, so that none runs into the time limit of the driver. Only the final result is copied back. A program with [attention](#attention-and-sequences) goes to one device as a whole, because its rows depend on each other.
5. **Learning.** Every call with `Policy::Auto` refines the record, separately for each power of two in the number of rows. What a process learns stays in that process; the cache keeps only the first measurement.

### How the automatic policy decides

Each device is modeled as a fixed cost plus a cost per row. Extra factors record how much each device slows down when both run, and how long it takes to start and join them.

- Time that involves the CPU, alone or in a split, counts 1.5 times when it is compared with the GPU alone. An integrated GPU shares its power budget with the CPU, so a split can win a single call and still slow down all the calls after it. Timing one call does not show this; [Performance](#14-performance) has a measurement. A split therefore needs devices of similar speed.
- Small calls stay on the CPU because the fixed cost of a GPU call, about 4 ms on the test laptop, outweighs the work.
- Options that were not chosen are measured again now and then, because a record made on a cold, idle machine misleads on a hot, busy one. This costs about 1 percent of the run time.
- While both devices work, the CPU part leaves one thread free. With every core busy the graphics driver is not scheduled in time and the GPU part can take several times as long.

### Why programs matter

Splitting each matrix product separately pays the fixed GPU cost every time and moves every intermediate result between devices. Put as much row-wise work as you can into one program. For a gated feed-forward block, that means one program with three products instead of three programs. For a transformer, it means one program per layer. Several layers in one program save little more and take longer to compile.

## 5. Describing a program

`ProgramBuilder` records operations on one row. Every method returns a `Value` that later operations can use any number of times.

| Method | Result |
| --- | --- |
| `input()` | The input row |
| `constant(values)` | A vector shared by all rows, for biases and per-channel gains |
| `matmul(x, &weight)` | Matrix product with a [weight](#6-weights) |
| `rms_norm(x, eps)` | `x / sqrt(mean(x²) + eps)`; multiply by a constant to add a learned gain |
| `grouped_rms_norm(x, groups, eps)` | The same for each of `groups` equal parts of the row, such as attention heads |
| `attention(q, k, v, shape)` | Causal attention to this row and all earlier rows of the [sequence](#attention-and-sequences) |
| `unary(op, x)` | `Silu`, `GeluTanh`, `Relu`, `Sigmoid`, `Tanh`, `Exp`, `Abs`, `Square`, `Scale(c)`, `Offset(c)` |
| `binary(op, a, b)` | `Add`, `Sub`, `Mul`, `Min`, `Max` on values of equal width |
| `finish(output)` | The `Program` |

`Program::matmul(&weight)` and `Program::gated_ffn(&gate, &up, &down)` build two common shapes. The second computes `down(silu(gate(x)) * up(x))`.

Width mismatches are reported by the method that causes them. A `Value` belongs to the builder that made it.

A pre-normalized feed-forward block with its residual connection:

```rust
use rust_adaptive_compute_engine::*;

fn block(gain: Vec<f32>, gate: &Weight, up: &Weight, down: &Weight) -> Result<Program> {
    let mut b = ProgramBuilder::new(gain.len());
    let x = b.input();
    let n = b.rms_norm(x, 1e-6)?;
    let gain = b.constant(gain);
    let n = b.binary(Binary::Mul, n, gain)?;
    let g = b.matmul(n, gate)?;
    let g = b.unary(Unary::Silu, g)?;
    let u = b.matmul(n, up)?;
    let h = b.binary(Binary::Mul, g, u)?;
    let d = b.matmul(h, down)?;
    let y = b.binary(Binary::Add, x, d)?;
    b.finish(y)
}
```

### Attention and sequences

Attention is the one operation that looks at other rows. Each row is a position, and it sees itself and the positions before it. The keys and values of earlier positions live in a `Sequence`, which the caller creates and passes to every call:

```rust
use rust_adaptive_compute_engine::*;

let engine = Engine::builder().cpu_only().cache_dir(None).build();
let square = Weight::from_f32(16, 16, &[0.01; 256])?;
let mut b = ProgramBuilder::new(16);
let x = b.input();
let q = b.matmul(x, &square)?;
let k = b.matmul(x, &square)?;
let v = b.matmul(x, &square)?;
let shape = Attention { heads: 2, kv_heads: 2, rotary_base: Some(10_000.0) };
let y = b.attention(q, k, v, shape)?;
let y = b.binary(Binary::Add, x, y)?;
let kernel = engine.compile(&b.finish(y)?)?;

let mut sequence = kernel.sequence();
let mut out = vec![0.0; 40 * 16];
kernel.extend(&mut sequence, &[0.5; 40 * 16], &mut out)?; // 40 positions at once
kernel.extend(&mut sequence, &[0.2; 16], &mut out[..16])?; // then one more
assert_eq!(sequence.len(), 41);

let mut branch = sequence.clone(); // shares the stored values until one side changes
branch.truncate(40); // forget the last position
# Ok::<(), Error>(())
```

- `heads` is the number of query heads. `kv_heads` must divide it; the query heads share the key heads evenly. Scores are scaled by the square root of the head width.
- `rotary_base` turns on rotary position embedding. Element `i` of a head is paired with element `i + width / 2`, the layout of Qwen and of Llama weights in Hugging Face format. Llama weights in GGUF files are reordered for a different pairing and do not fit.
- Keys and values are stored as 16-bit floats. `Sequence::bytes` tells how much memory they take. A GPU keeps a copy of about the same size; `release_gpu_copy` frees it until the next GPU call.
- The original is always in main memory. After each GPU call the new entries are copied back, so the next call can use the other device, and a GPU failure loses nothing.
- Results do not depend on how the positions are divided into calls, apart from the rounding differences between [devices](#7-policies-precision-and-reproducibility).
- `export` copies the keys and values of some positions out of a sequence, and `import` appends them to another one. That way a conversation can be stored in a file, or continue in a kernel compiled later from the same weights. The numbers are the bits of 16-bit floats in the order position, key head, element; the keys are already rotated.
- The CPU accepts any even head width. The GPU needs a multiple of 8, at most 128; other programs run on the CPU and `kernel.gpu_error()` says why.

[examples/bench.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/examples/bench.rs) builds a complete transformer layer.

## 6. Weights

A `Weight` holds the coefficients of a matrix product. The `inputs` coefficients of one output are contiguous, which is the order GGUF tensors use.

| Format | Bytes | Requirement |
| --- | --- | --- |
| `Format::F32` | 4 per coefficient, little endian | None |
| `Format::Q4K` | 144 per 256 coefficients, GGUF Q4_K | `inputs` is a multiple of 256 |
| `Format::Q6K` | 210 per 256 coefficients, GGUF Q6_K | `inputs` is a multiple of 256 |

```rust
use rust_adaptive_compute_engine::*;

fn from_gguf(tensor: &[u8], inputs: usize, outputs: usize) -> Result<Weight> {
    Weight::new(Format::Q4K, inputs, outputs, tensor)
}
```

`Weight::new` checks the length. Clones share the bytes. After `compile`, the kernel owns what it needs: drop the `Program` and the `Weight` to free the original, except for `F32` weights and `Precision::Exact`, which keep reading it.

Memory per compiled program is one CPU copy plus, with a GPU, one GPU copy. On an integrated GPU both live in system memory.

## 7. Policies, precision, and reproducibility

`kernel.run` and `kernel.extend` use `Policy::Auto`. `kernel.run_with` and `kernel.extend_with` take a policy.

| Policy | Behavior |
| --- | --- |
| `Policy::Auto` | Picks the CPU, the GPU, or a split from the measurements |
| `Policy::Cpu` | CPU only |
| `Policy::Gpu` | GPU only; returns an error instead of falling back |
| `Policy::Split(share)` | Gives that share of the rows to the GPU, rounded down to a multiple of 32; an error for programs with attention |

`Precision` selects the arithmetic for quantized weights on both devices. Products with `Format::F32` weights always use `f32`.

| Precision | Arithmetic for quantized weights | Relative error allowed by the tests |
| --- | --- | --- |
| `Fast` (default) | Activations rounded to 8 bits per block of 256, then integer products | 2e-2 for one product |
| `Exact` | `f32` activations | 3e-6 |

With `Fast`, both devices round the activations by the same rule, so a row has nearly the same value wherever it is computed. A rare activation that lies exactly between two integers can round differently, because the devices divide with different last bits. The rounding itself is the usual trade of quantized inference. `Exact` avoids it and is several times slower on the CPU.

There is one exception. If the GPU has no fast integer dot product, or its integer kernels fail the self test, the GPU computes in `f32` even with `Fast`. Its rows are then more accurate than those of the CPU. `ProbeReport::integer` tells you which case applies.

**For reproducible output, avoid `Policy::Auto`.** It moves work between the devices from call to call, and the two round differently. A single device or a fixed `Policy::Split` gives the same result every time on the same machine. A share of the rows is not a fixed number of rows: the boundary changes with the length of the call.

## 8. Opening a GPU safely

Some drivers terminate the process while a device is being created. No Rust error handling can catch that. Others run a shader without an error and return wrong numbers. Both happened on the laptop used to develop this library. The engine therefore tests a backend in a child process before opening it.

1. The child opens the device, runs every kind of shader, and compares the results with the CPU. It then times the integer kernels against the `f32` kernels and keeps the integer ones only if they are correct and faster.
2. If it dies, hangs, or gets a wrong answer, the backend is skipped. The engine tries the next one and finally settles for the CPU.
3. The verdict is stored with the adapter name and driver version. A new driver is tested again. A failure is tested again after seven days, and a missing GPU every time.
4. A marker file exists while your process opens the device. If the process dies at that point, the next run finds the marker and avoids the backend.

The child process can be started in four ways:

| Setup | When to use it |
| --- | --- |
| Call `probe_hook()` first in `main` | Normal programs; the program tests with a copy of itself |
| Ship `ace-probe` in the same directory as the program | `main` cannot be changed |
| `Engine::builder().probe_program(path)` | The probe lives elsewhere, for example in tests |
| `Engine::builder().probe_command(command)` | The probe needs arguments: an extension module runs inside an interpreter that has to be told to load it and call `probe_hook()` |

The Python package does this by itself: it starts a second Python interpreter that loads only the extension module. See [Python in other programs](#python-in-other-programs) for the exceptions.

Without any of them the engine does not use the GPU, and `probe_reports()` says so.

The probe lowers the risk but proves nothing. A driver that crashes only sometimes can pass the test and still take down your process. If that is unacceptable, use `Engine::builder().cpu_only()`.

To see what this machine offers, run `ace-probe` from the repository. The wheel does not contain it; [the command for Python](#python-from-pypi) prints the same information.

```bash
cargo run --release --bin ace-probe
```

## 9. Failures and reports

`run` and `extend` return a `Report` with the number of rows, the GPU's share, the elapsed time, and an `Outcome`:

- `Outcome::AsPlanned { cpu, gpu }` has the time each device spent. A device without rows reports zero.
- `Outcome::Recovered { rows, cause }` means the GPU failed and the CPU recomputed its rows. The output is correct. Do not use such a call to judge GPU speed.

When `extend` returns an error, the sequence is as it was before the call.

After three failures in a row, `Policy::Auto` stops calling the GPU for that kernel. Waiting for the GPU has a time limit, 60 seconds unless changed with `gpu_timeout`.

| Error | Meaning |
| --- | --- |
| `Error::Shape` | A length or width does not match |
| `Error::Unsupported` | The device, backend, or option is not available |
| `Error::DeviceLost` | The GPU stopped working; later calls on it fail too |
| `Error::OutOfMemory` | A memory budget or device limit was exceeded |

A program that does not fit on the GPU still compiles. It runs on the CPU, and `kernel.gpu_error()` explains why.

## 10. Rust API reference

| Item | Purpose |
| --- | --- |
| `Engine::default()`, `Engine::builder()` | Create an engine; clones share devices and records |
| `Engine::compile(&program)` | Build a `Kernel` for both devices |
| `Engine::gpu_name()`, `Engine::probe_reports()` | Which GPU is used, and why others are not |
| `Kernel::run`, `Kernel::run_with` | Execute a program without attention; callable from several threads |
| `Kernel::sequence()` | An empty `Sequence` for this kernel |
| `Kernel::extend`, `Kernel::extend_with` | Execute any program on the next rows of a sequence; different sequences can run in different threads |
| `Sequence::len`, `truncate`, `clone`, `bytes` | Inspect, shorten, or branch a sequence |
| `Sequence::export`, `import` | Copy keys and values out of a sequence and into another |
| `Sequence::unique_bytes`, `release_gpu_copy` | Count memory shared by branches once; free the GPU copy of an idle sequence |
| `Kernel::planned_gpu_rows(rows)` | What `Policy::Auto` would currently give the GPU |
| `Kernel::gpu_error()` | Why this kernel cannot use the GPU |
| `run_split`, `Region`, `Timing` | The splitter without the engine |

`EngineBuilder` options:

| Method | Default |
| --- | --- |
| `precision(Precision)` | `Fast` |
| `threads(n)` | Number of logical processors |
| `cache_dir(Option<PathBuf>)` | `rust_adaptive_compute_engine` in the user's cache directory: `%LOCALAPPDATA%`, `~/Library/Caches`, or `$XDG_CACHE_HOME` and otherwise `~/.cache`; `None` stores nothing and tests the GPU every time |
| `cpu_only()` | GPU enabled |
| `backends(&[Backend])` | Windows: DirectX 12, then Vulkan. Apple systems: Metal. Others: Vulkan |
| `gpu_memory_budget(bytes)` | Unlimited; counts copies of weights, keys, and values, not temporary buffers |
| `gpu_timeout(duration)` | 60 seconds, for the probe and for each submission |
| `probe_program(path)`, `probe_command(command)` | See [Opening a GPU safely](#8-opening-a-gpu-safely) |

Environment variables, for Rust and Python:

| Name | Effect |
| --- | --- |
| `ACE_CACHE_DIR` | Where to keep probe verdicts and measurements; delete the contents to start over |
| `ACE_SIMD` | `avx2` or `portable` selects a lower CPU kernel, for testing |
| `ACE_GPU_INTEGER` | `0` or `1` turns the integer GPU kernels off or on without timing them; applies when the probe runs, not to stored verdicts |
| `ACE_ALLOW_SOFTWARE` | `1` accepts a software GPU, for testing without hardware |

## 11. Python API reference

The Python classes mirror the Rust types, so sections [4](#4-execution-model) to [9](#9-failures-and-reports) and the environment variables of [section 10](#10-rust-api-reference) apply to both. The package includes type stubs with a description of every method: [rust_adaptive_compute_engine.pyi](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/rust_adaptive_compute_engine.pyi).

| Python | Notes |
| --- | --- |
| `Engine(*, precision="fast", threads=None, cpu_only=False, backends=None, gpu_memory_budget=None, gpu_timeout=60.0, cache=True, cache_dir=None, probe_program=None)` | `precision` is `"fast"` or `"exact"`; `backends` is a list of `"dx12"`, `"vulkan"`, `"metal"`; the timeout is in seconds; `cache=False` stores nothing; the other defaults are those of `EngineBuilder` |
| `engine.gpu_name`, `engine.probe_reports`, `engine.compile(program)` | The name is `None` without a GPU; each report has `backend`, `adapter`, `integer`, and `failure` |
| `Weight.from_f32(values)` | Shape `(outputs, inputs)`, the same as `torch.nn.Linear.weight` |
| `Weight(format, inputs, outputs, data)` | `"f32"`, `"q4_k"`, or `"q6_k"`; `data` is `bytes`, `bytearray`, or a `uint8` array, such as a tensor of a GGUF file |
| `weight.dequantize()` | A `float32` array of shape `(outputs, inputs)` |
| `ProgramBuilder(width)` | `input`, `constant`, `matmul`, `rms_norm(x, eps, groups=1)`, `attention(q, k, v, heads=..., kv_heads=None, rotary_base=None)`, `unary(op, x, c=None)`, `binary(op, a, b)`, `finish(output)` |
| `Program.matmul(weight)`, `Program.gated_ffn(gate, up, down)` | The two common shapes from [section 5](#5-describing-a-program) |
| `kernel.run(x, policy=None, out=None)` | Returns `(output, report)` |
| `kernel.sequence()`, `kernel.extend(sequence, x, policy=None, out=None)` | Required for programs with attention; same result as `run` |
| `kernel.planned_gpu_rows(rows)`, `kernel.gpu_error` | What `"auto"` would do now; why this kernel cannot use the GPU, or `None` |
| `len(sequence)`, `sequence.truncate(n)`, `sequence.copy()`, `sequence.nbytes` | A copy shares the stored values until one side changes |

- Operations are named by strings: `"silu"`, `"gelu_tanh"`, `"relu"`, `"sigmoid"`, `"tanh"`, `"exp"`, `"abs"`, `"square"`, and `"scale"` and `"offset"` with the constant `c`; `"add"`, `"sub"`, `"mul"`, `"min"`, `"max"` for two values.
- `policy` is `"auto"`, `"cpu"`, `"gpu"`, or a number from 0 to 1, the share of the rows for the GPU.
- Inputs are two-dimensional `float32` arrays. Other types raise `TypeError` instead of being converted silently. Arrays that are not C-contiguous are copied first.
- `out` receives the result without a new allocation. It must be a C-contiguous `float32` array of the right shape that does not overlap the input.
- `report` has `rows`, `gpu_rows`, `elapsed`, `cpu_time`, and `gpu_time` in seconds, and `recovered`, the reason if the CPU had to recompute the GPU's rows.
- Wrong shapes and names raise `ValueError`. `UnsupportedError`, `DeviceLostError`, and `OutOfMemoryError` are subclasses of `EngineError`, which is a `RuntimeError`.
- The interpreter lock is released during `run`, `extend`, `compile`, and the probe, so other Python threads continue. Do not change an input array from another thread while a call reads it.

One attention layer that reads a prompt and then one more position:

```python
import numpy as np
import rust_adaptive_compute_engine as ace

w = np.random.default_rng(0).standard_normal((64, 64), dtype=np.float32) / 8
b = ace.ProgramBuilder(64)
x = b.input()
q, k, v = (b.matmul(x, ace.Weight.from_f32(w)) for _ in range(3))
y = b.binary("add", x, b.attention(q, k, v, heads=4, rotary_base=10_000.0))
kernel = ace.Engine().compile(b.finish(y))

sequence = kernel.sequence()
prompt, _ = kernel.extend(sequence, np.ones((100, 64), dtype=np.float32))
step, report = kernel.extend(sequence, np.ones((1, 64), dtype=np.float32))
print(len(sequence), report)
```

### Python in other programs

- **Embedded or frozen Python.** The probe starts `sys.executable`. In a program that embeds Python, or an application packed with a tool such as PyInstaller, that would open the application again. The engine therefore starts it only if its name begins with `python` and `sys.frozen` is not set. Otherwise it uses the CPU, and `probe_reports` says that no probe is available. To use the GPU there, build `ace-probe` from this repository with the same version and pass its path as `probe_program`.
- **`fork`.** The threads of an engine do not exist in a forked child. Using a parent's engine or kernel there raises `RuntimeError`. Create the engine in the child, or use the `spawn` start method of `multiprocessing`.

## 12. Embedding into a program or service

### Weights from a GGUF file

The library does not read model files, but the quantized tensors of a GGUF file can be passed on as they are. This program runs one feed-forward layer of a Qwen3 model with the reader from `pip install gguf`:

```python
import numpy as np
import rust_adaptive_compute_engine as ace
from gguf import GGUFReader

FORMATS = {"F32": "f32", "Q4_K": "q4_k", "Q6_K": "q6_k"}


def weight(tensor):
    inputs, outputs = (int(n) for n in tensor.shape)
    return ace.Weight(FORMATS[tensor.tensor_type.name], inputs, outputs, tensor.data.view(np.uint8))


def feed_forward(tensors, layer):
    get = lambda name: tensors[f"blk.{layer}.{name}.weight"]
    gain = np.array(get("ffn_norm").data)
    b = ace.ProgramBuilder(len(gain))
    x = b.input()
    n = b.binary("mul", b.rms_norm(x, 1e-6), b.constant(gain))
    gate = b.unary("silu", b.matmul(n, weight(get("ffn_gate"))))
    h = b.binary("mul", gate, b.matmul(n, weight(get("ffn_up"))))
    return b.finish(b.binary("add", x, b.matmul(h, weight(get("ffn_down")))))


engine = ace.Engine()
tensors = {t.name: t for t in GGUFReader("model.gguf").tensors}
kernel = engine.compile(feed_forward(tensors, layer=0))
hidden = np.random.default_rng(0).standard_normal((512, kernel.input_width), dtype=np.float32)
out, report = kernel.run(hidden)
print(out.shape, report)
```

Tensors in other formats, such as Q5_K or Q8_0, have to be converted to `f32` first.

### Inside a server

| Object | How many | Threads |
| --- | --- | --- |
| `Engine` | One per process; it owns the thread pools and the GPU | Shared |
| `Kernel` | One per program, compiled at startup | Shared; GPU calls wait for each other |
| `Sequence` | One per conversation or stream | One call at a time |

Calls block until the result is ready. In an asynchronous Python server, run them in a worker thread:

```python
import asyncio

import numpy as np
import rust_adaptive_compute_engine as ace


def layer(width):
    w = ace.Weight.from_f32(np.eye(width, dtype=np.float32))
    b = ace.ProgramBuilder(width)
    x = b.input()
    return b.finish(b.attention(b.matmul(x, w), b.matmul(x, w), b.matmul(x, w), heads=4))


engine = ace.Engine()  # one per process
kernel = engine.compile(layer(64))  # shared by all requests


async def handle(rows):
    sequence = kernel.sequence()  # one per conversation
    out, _ = await asyncio.to_thread(kernel.extend, sequence, rows)
    return out


async def main():
    requests = [np.ones((n, 64), dtype=np.float32) for n in (5, 50, 500)]
    for out in await asyncio.gather(*map(handle, requests)):
        print(out.shape)


asyncio.run(main())
```

- Compile at startup and make one call of each typical size before accepting traffic. On a new machine, creating the engine tests the GPU and the first compilation measures both devices.
- Each worker process needs its own engine and its own copy of the weights. If the server forks workers, create the engine after the fork; see [Python in other programs](#python-in-other-programs).
- Keep the cache directory between restarts, for example on a volume, or every start repeats the test.
- Log `report.recovered` (in Rust `Outcome::Recovered`). It is the only sign that the GPU failed while the answers stayed correct.
- `gpu_memory_budget` protects other users of an integrated GPU, which shares its memory with the system.

## 13. Bringing your own kernel

If you already have code for two devices, implement `Region` for each and call `run_split`. The rows of the two parts cannot overlap: the output is divided with `split_at_mut`, so the borrow checker enforces it. If the second region returns an error or panics, the first one recomputes its rows.

```rust
use rust_adaptive_compute_engine::*;

struct Luminance;

impl Region for Luminance {
    fn input_width(&self) -> usize {
        3
    }
    fn output_width(&self) -> usize {
        1
    }
    // Receives only its own rows. Each output row must depend on one input row.
    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        for (rgb, y) in input.chunks_exact(3).zip(output) {
            *y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        }
        Ok(Timing::default())
    }
}

let pixels = vec![1.0; 3 * 100];
let mut gray = vec![0.0; 100];
// The second argument is normally the implementation for the other device.
let outcome = run_split(&Luminance, &Luminance, 40, &pixels, &mut gray)?;
assert!(matches!(outcome, Outcome::AsPlanned { .. }));
# Ok::<(), Error>(())
```

`run_split` does not check that the two regions compute the same function. [examples/custom_region.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/examples/custom_region.rs) also shows recovery from a failure.

## 14. Performance

Measured on 2026-12-26 with an Intel Core i7-1195G7 (4 cores, 8 threads), its Iris Xe integrated GPU with driver 30.0.100.9836 from 2021, 32 GB LPDDR4x-4267, Windows 11 on AC power, and `Precision::Fast`. One laptop does not predict yours: run the benchmark.

### One program, devices interleaved

Medians in milliseconds. Weights are random but have the shapes and format (Q4_K) of Qwen3-4B. Values differ by up to 30 percent between runs because the processor changes its clock with temperature.

| Program | Rows | CPU | GPU | Best split | Auto | Rows on the GPU with Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2560 to 1024 product | 128 | 1.18 | 4.05 | 3.59 | 1.16 | 0 |
| 2560 to 9728 product | 512 | 40.4 | 24.3 | 18.5 | 24.9 | 288 |
| Gated feed-forward | 128 | 32.9 | 16.5 | 14.6 | 16.1 | 128 |
| Gated feed-forward | 512 | 144.6 | 79.1 | 56.6 | 72.6 | 384 |
| Transformer layer with attention | 512 | 251.6 | 92.8 | not possible | 93.8 | 512 |
| Transformer layer with attention | 1 | 1.92 | 11.23 | not possible | 1.81 | 0 |

### Why the best split is not chosen

The table above lets the machine rest between heavy calls. Running each option without pause for 5 seconds, in forward and then reverse order, gives a different winner for the 512-row feed-forward:

| | CPU | GPU | Split, 70 percent on the GPU | Auto |
| --- | ---: | ---: | ---: | ---: |
| Mean, ms | 156 | 53 | 60 | 55 |

The CPU and the integrated GPU share one power budget. Under sustained load the power that the CPU uses in a split is missing on the GPU. Inside a language model, choosing the split that looked best call by call made the whole prompt 16 percent slower than using the GPU alone. With the current rule the difference is about 5 percent, part of which is the cost of re-measuring.

### Inside a language model

In a test copy of [rust_ai_serving_engine](https://github.com/arabangoo/rust_ai_serving_engine) 0.2.0, each transformer layer became one ACE program with `Policy::Auto`. The baseline is the unmodified engine on the CPU, which uses the kernels of `candle` 0.11.1. Both ran alternately in one process, so the machine was equally warm for both. The values are medians of at least three runs, without the first one, which includes compilation.

| Model and prompt | Baseline, time to first token | With ACE | Speedup |
| --- | ---: | ---: | ---: |
| Qwen3-4B Q4_K_M, 512 tokens | 10.97 s | 3.38 s | 3.2 |
| Qwen3-4B Q4_K_M, 128 tokens | 2.59 s | 0.98 s | 2.7 |
| Qwen3-1.7B Q4_K_M, 512 tokens | 4.44 s | 1.42 s | 3.1 |
| Qwen3-1.7B Q4_K_M, 128 tokens | 1.04 s | 0.85 s | 1.2 |

Compiling the layers took 1.0 s to 2.8 s. The engine chose the GPU for the prompts and the CPU for the tokens generated one at a time. Those cost about the same as before: 71 ms instead of 80 ms for the 4B model, 33 ms in both cases for the 1.7B model. The published serving engine does not use ACE yet.

To check the results, both models read 1,650 tokens of English text, 33 at a time, and the output after each step was compared with the baseline. The loss is the mean negative log probability of the token that really follows, over 50 positions; lower is better.

| Model | Loss, baseline | Loss, ACE on the CPU | Loss, ACE on the GPU | Same top token as the baseline, CPU and GPU |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 1.876 | 1.881 | 1.887 | 50 and 49 of 50 |
| Qwen3-1.7B | 2.160 | 2.135 | 2.144 | 50 and 47 of 50 |

### Compared with other engines

**On this laptop, OpenVINO on the GPU is still faster than ACE**, by a factor of about 1.3 to 1.5. The table shows prompt processing of 512 tokens with the same model files, in tokens per second. llama.cpp is the official build b13714.

| Engine | Devices | Qwen3-4B | Qwen3-1.7B |
| --- | --- | ---: | ---: |
| llama.cpp | CPU, 8 threads | 59 | 144 |
| rust_ai_serving_engine with ACE 0.1.0 | CPU and GPU | 65 | 173 |
| rust_ai_serving_engine with ACE 0.2.0, attention outside ACE | CPU and GPU | 70 to 97 | 181 to 184 |
| rust_ai_serving_engine with ACE 0.3.0, whole layers | GPU for the prompt | 151 to 168 | 352 to 360 |
| llama.cpp with its OpenVINO backend | GPU | 202 to 221 | 550 |

The OpenVINO result is not bought with accuracy: its perplexity on a 3,000-token text equals that of the llama.cpp CPU build (8.616 and 8.617). Most of the time that remains with ACE goes to the matrix products. OpenVINO needs its own runtime, and its GPU support covers Intel only; if prompt speed on Intel graphics is all you need, use it.

### What was not measured

- Discrete GPUs, other integrated GPUs, energy use, and the speed of prompts longer than 512 tokens.

### Benchmark

```bash
cargo run --release --example bench                          # the first table
cargo run --release --example bench -- ffn 512 15            # program, rows, repetitions
cargo run --release --example bench -- layer 512 9           # a transformer layer with attention
cargo run --release --example bench -- ffn 512 6 sustained   # 6 seconds per option
cargo run --release --example bench -- ffn 512 9 exact       # f32 on both devices
```

## 15. Platform support, limits, and troubleshooting

| Platform | Status |
| --- | --- |
| Windows x86-64, DirectX 12 | Tested on a real GPU |
| Linux x86-64, Vulkan | Tested with a software GPU only |
| macOS on Apple silicon, Metal | Tested by the CI workflow on a virtualized GPU; speed never measured |
| Python wheels | The Windows wheel is tested on a real GPU, the Linux x86-64 wheel with a software GPU; the Apple silicon wheel on a virtualized Mac, and the Linux ARM64 wheel on an emulated CPU without a GPU; the Intel Mac wheel is built but not run |
| ARM CPUs | Work through portable code without hand-written vector kernels, so expect low CPU speed |
| NPUs | Not supported |

### Known limits

- One engine runs one GPU call at a time. Concurrent calls are allowed and wait their turn.
- `Policy::Auto` reacts to load and temperature only through measured times, so it needs several calls to adapt.
- Measurements belong to one machine. Do not copy the cache directory to another.
- Rows are split between one CPU and one GPU. Several GPUs are not used together.
- A GPU call handles at most 1024 rows at a time; longer inputs are processed in pieces.
- Attention is causal. There is no padding mask, sliding window, or batch of sequences in one call.
- A sequence belongs to the kernel that created it. Moving it to another kernel or to a file takes `export` and `import`, which the Python package does not have yet.
- The library is alpha. The API and the cache format can change between versions.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `gpu_name` is `None` | Print `probe_reports`, or run `ace-probe` |
| pip starts to compile Rust code | There is no wheel for this platform or Python; see [the table of wheels](#python-from-pypi) |
| `TypeError: x must be a 2-dimensional float32 NumPy array` | Convert once with `x.astype(numpy.float32)`; NumPy creates `float64` by default |
| "no probe is available" | Call `probe_hook()` first in `main`, or pass `probe_program`; in Python see [Python in other programs](#python-in-other-programs) |
| "remembered; delete the probe cache to retry" | The backend failed within the last seven days; update the driver, then empty the cache directory |
| The program seems to start twice | Expected during the probe; `probe_hook()` must run before anything with side effects |
| `gpu_rows` is always 0 | The calls may be too small; compare `Policy::Cpu` and `Policy::Gpu`, and merge operations into one program |
| Output differs slightly between runs | See [reproducibility](#7-policies-precision-and-reproducibility) |
| The first call to `compile` is slow | Shader compilation and measurement; later programs of the same shape reuse both |

## 16. Build and test

```bash
cargo test --release                      # includes the GPU if one is usable
cargo test --no-default-features          # CPU only
ACE_SIMD=portable cargo test --no-default-features
cargo clippy --all-targets
```

Test in release mode too. Shader optimization is enabled only there, and during development an optimized shader returned wrong answers that the debug build did not show.

| Variable for tests | Effect |
| --- | --- |
| `ACE_REQUIRE_GPU=1` | Fail instead of skipping when no GPU is usable |
| `ACE_GPU_INTEGER=0`, `=1` | Test the `f32` kernels or the integer kernels, whichever is faster here |
| `ACE_ALLOW_SOFTWARE=1` | Accept a software GPU such as Mesa's llvmpipe |

The correctness tests compare every format and operation with double-precision references that do not share code with the engine. The probe tests start children that crash, hang, and answer nonsense. `unsafe` code is denied except in the CPU backend, where the vector kernels are tested against portable code, and in the one call that hands a precompiled shader to the driver.

### Python package

```bash
pip install .                             # needs Rust; pip fetches maturin
python tests/test_python_binding.py       # tests the installed package
```

The same test variables apply. To build a wheel for this platform only, run `pip install maturin` and `maturin build --release`; the result is in `target/wheels`.

### Releasing

1. Raise the version in `Cargo.toml`, run `cargo check` to update `Cargo.lock`, and add the changes to `CHANGELOG.md`. Python takes its version from `Cargo.toml`.
2. Push to `main` and wait for the CI workflow.
3. Push the tag, for example `v0.5.0`. It must match the version in `Cargo.toml`.

The tag starts [release.yml](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/.github/workflows/release.yml). It runs the Rust tests on three systems, builds the source distribution and five wheels, installs and tests three of them, and publishes to PyPI with Trusted Publishing, so no token is stored. Started by hand, the workflow does everything except publishing. PyPI never accepts the same version twice, and it shows the README of the last release, not of `main`.

### Changing a shader

[shaders.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/backend/gpu/shaders.rs) generates every shader as WGSL. The DirectX versions in [dxil](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/src/backend/gpu/dxil) are looked up by a fingerprint of that text, so a changed shader no longer finds its old translation, and a test fails to remind you. To translate again, download the [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler/releases) and run:

```bash
ACE_DXC=/path/to/dxc.exe cargo test --lib bake -- --ignored
```

If a change can alter speed or results, also raise `REVISION` in [mod.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/backend/gpu/mod.rs). It discards the verdicts and measurements that users have stored.

## 17. Repository layout

| Path | Responsibility |
| --- | --- |
| [src/program.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/program.rs) | Program builder, lowering, fusion, buffer assignment |
| [src/weight.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/weight.rs) | Weight formats and decoding |
| [src/sequence.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/sequence.rs) | Stored keys and values of attention |
| [src/region.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/region.rs) | The `Region` trait and timings |
| [src/scheduler.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/scheduler.rs) | Row split and recovery |
| [src/cost.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/cost.rs) | Time model, choice of the split, budgeted re-measurement |
| [src/engine.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/engine.rs) | Engine, kernels, policies, thread pools |
| [src/probe.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/probe.rs) | Child-process test, stored verdicts, crash markers |
| [src/store.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/store.rs) | Cache files |
| [src/backend/cpu](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/src/backend/cpu) | Integer and `f32` kernels, elementwise operations, attention |
| [src/backend/gpu](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/src/backend/gpu) | Shader generation and `wgpu` execution |
| [src/backend/gpu/dxil](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/src/backend/gpu/dxil) | Precompiled DirectX shaders and the test that builds them |
| [src/python.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/python.rs), [rust_adaptive_compute_engine.pyi](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/rust_adaptive_compute_engine.pyi) | Python bindings and their type stubs |
| [src/bin/ace-probe.rs](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/src/bin/ace-probe.rs) | Diagnostic program and probe child |
| [examples](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/examples) | Quick start, custom region, benchmark |
| [tests](https://github.com/arabangoo/rust_adaptive_compute_engine/tree/main/tests) | Correctness, fault injection, and the Python package |

## 18. License

[Apache-2.0](https://github.com/arabangoo/rust_adaptive_compute_engine/blob/main/LICENSE)
