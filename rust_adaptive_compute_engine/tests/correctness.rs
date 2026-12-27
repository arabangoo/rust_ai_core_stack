mod common;
use common::*;
use rust_adaptive_compute_engine::*;
use std::sync::LazyLock;

/// 상대 오차 허용치. 정확 등급은 FP32 반올림만, 빠름 등급은 8비트 입력까지 감안한다.
const EXACT: f64 = 3e-6;
const FAST: f64 = 2e-2;

fn builder() -> EngineBuilder {
    let b = Engine::builder();
    // 표준 시험 틀은 `main`에서 `probe_hook`을 부르지 않는다.
    #[cfg(feature = "gpu")]
    let b = b
        .probe_program(env!("CARGO_BIN_EXE_ace-probe"))
        // 소프트웨어 GPU는 셰이더를 처음 번역하는 데만 수십 초가 걸린다.
        .gpu_timeout(std::time::Duration::from_secs(180));
    b
}

fn engine(precision: Precision) -> Engine {
    builder().precision(precision).cache_dir(None).build()
}
static EXACT_ENGINE: LazyLock<Engine> = LazyLock::new(|| {
    let e = engine(Precision::Exact);
    #[cfg(feature = "gpu")]
    eprintln!("GPU: {:?} {:?}", e.gpu_name(), e.probe_reports());
    // CI가 GPU 경로를 건너뛰고도 초록불이 되는 일을 막는다.
    if std::env::var_os("ACE_REQUIRE_GPU").is_some() {
        assert!(e.gpu_name().is_some(), "ACE_REQUIRE_GPU is set");
    }
    e
});
static FAST_ENGINE: LazyLock<Engine> = LazyLock::new(|| {
    let e = engine(Precision::Fast);
    #[cfg(feature = "gpu")]
    if std::env::var_os("ACE_GPU_INTEGER").is_some_and(|v| v == "1") {
        let used = e
            .probe_reports()
            .iter()
            .any(|r| r.failure.is_none() && r.integer);
        assert!(used, "ACE_GPU_INTEGER is set: {:?}", e.probe_reports());
    }
    e
});

/// 정밀도마다 단일 장치와 분할을 모두 돌려 정답과 비교한다.
fn check(
    program: &Program,
    rows: usize,
    x: &[f32],
    want: &[f64],
    (exact_limit, fast_limit): (f64, f64),
) {
    check_with(&FAST_ENGINE, "fast", program, rows, x, want, fast_limit);
    check_with(&EXACT_ENGINE, "exact", program, rows, x, want, exact_limit);
}

fn check_with(
    engine: &Engine,
    name: &str,
    program: &Program,
    rows: usize,
    x: &[f32],
    want: &[f64],
    limit: f64,
) {
    let mut out = vec![f32::NAN; want.len()];
    let kernel = engine.compile(program).unwrap();
    let mut policies = vec![Policy::Cpu, Policy::Auto];
    if kernel.gpu_error().is_none() {
        policies.extend([Policy::Gpu, Policy::Split(0.3), Policy::Split(0.7)]);
    } else {
        assert!(engine.gpu_name().is_none(), "{:?}", kernel.gpu_error());
    }
    for policy in policies {
        out.fill(f32::NAN);
        let r = kernel.run_with(policy, x, &mut out).unwrap();
        assert!(
            matches!(r.outcome, Outcome::AsPlanned { .. }),
            "{:?}",
            r.outcome
        );
        let e = relative_error(&out, want);
        assert!(
            e < limit,
            "{name} {policy:?}, {rows} rows of {}x{}: {e:e}, want {:?}",
            program.input_width(),
            program.output_width(),
            &want[..want.len().min(2)]
        );
    }
}

#[test]
fn every_format_matches_double_precision() {
    let mut rng = Rng(1);
    for (format, inputs, outputs) in [
        (Format::Q4K, 512, 300),
        (Format::Q6K, 512, 257),
        (Format::F32, 256, 64),
        // 타일이나 벡터 폭으로 나누어지지 않는 형상.
        (Format::F32, 301, 37),
        (Format::F32, 3, 1),
        (Format::Q4K, 256, 1),
    ] {
        let w = rng.weight(format, inputs, outputs);
        let program = Program::matmul(&w.weight).unwrap();
        for rows in [1, 15, 16, 17, 64] {
            let x = rng.values(rows * inputs);
            // 출력이 하나뿐이면 합이 서로 지워져 0에 가까울 수 있어 상대 오차가 커진다.
            let limits = if outputs == 1 {
                (1e-4, 0.5)
            } else {
                (EXACT, FAST)
            };
            check(&program, rows, &x, &w.matmul(&widen(&x)), limits);
        }
    }
}

#[test]
fn chunk_boundaries_of_long_inputs_are_seamless() {
    let mut rng = Rng(2);
    let w = rng.weight(Format::Q4K, 256, 48);
    let program = Program::matmul(&w.weight).unwrap();
    for rows in [511, 512, 513, 1023, 1024, 1025, 2100] {
        let x = rng.values(rows * 256);
        check(&program, rows, &x, &w.matmul(&widen(&x)), (EXACT, FAST));
    }
}

#[test]
fn gated_feed_forward_matches_double_precision() {
    let mut rng = Rng(3);
    let gate = rng.weight(Format::Q4K, 512, 1024);
    let up = rng.weight(Format::Q4K, 512, 1024);
    let down = rng.weight(Format::Q6K, 1024, 512);
    let program = Program::gated_ffn(&gate.weight, &up.weight, &down.weight).unwrap();
    for rows in [1, 33, 130] {
        let x = rng.values(rows * 512);
        let wide = widen(&x);
        let hidden: Vec<f64> = gate
            .matmul(&wide)
            .iter()
            .zip(up.matmul(&wide))
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        check(&program, rows, &x, &down.matmul(&hidden), (EXACT, 3e-2));
    }
}

/// 잔차, 정규화, 상수, 모든 원소별 연산을 한 프로그램에 넣는다.
#[test]
fn every_elementwise_operation_matches_double_precision() {
    const W: usize = 70;
    let mut rng = Rng(4);
    let gain = rng.values(W);
    let mut b = ProgramBuilder::new(W);
    let x = b.input();
    let g = b.constant(gain.clone());
    let n = b.rms_norm(x, 1e-5).unwrap();
    let mut sum = b.binary(Binary::Mul, n, g).unwrap();
    let ops = [
        Unary::Silu,
        Unary::GeluTanh,
        Unary::Relu,
        Unary::Sigmoid,
        Unary::Tanh,
        Unary::Exp,
        Unary::Abs,
        Unary::Square,
        Unary::Scale(-0.75),
        Unary::Offset(0.5),
    ];
    for op in ops {
        let v = b.unary(op, x).unwrap();
        sum = b.binary(Binary::Add, sum, v).unwrap();
    }
    let low = b.binary(Binary::Min, x, g).unwrap();
    let high = b.binary(Binary::Max, x, g).unwrap();
    let range = b.binary(Binary::Sub, high, low).unwrap();
    let out = b.binary(Binary::Add, sum, range).unwrap();
    let program = b.finish(out).unwrap();

    for rows in [1, 18, 40] {
        let x: Vec<f32> = rng.values(rows * W).iter().map(|v| v * 6.0).collect();
        let want: Vec<f64> = x
            .chunks_exact(W)
            .flat_map(|row| {
                let mean = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / W as f64;
                let scale = 1.0 / (mean + f64::from(1e-5f32)).sqrt();
                row.iter()
                    .zip(&gain)
                    .map(|(&x, &g)| {
                        let (x, g) = (f64::from(x), f64::from(g));
                        let s = 1.0 / (1.0 + (-x).exp());
                        let gelu = 0.5
                            * x
                            * (1.0
                                + ((2.0 / std::f64::consts::PI).sqrt()
                                    * (x + 0.044715 * x.powi(3)))
                                .tanh());
                        x * scale * g
                            + x * s
                            + gelu
                            + x.max(0.0)
                            + s
                            + x.tanh()
                            + x.exp()
                            + x.abs()
                            + x * x
                            - 0.75 * x
                            + x
                            + 0.5
                            + (x - g).abs()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        check(&program, rows, &x, &want, (EXACT, 1e-5));
    }
}

#[test]
fn a_fixed_split_is_reproducible() {
    let mut rng = Rng(5);
    let program = Program::matmul(&rng.weight(Format::Q4K, 512, 200).weight).unwrap();
    let kernel = EXACT_ENGINE.compile(&program).unwrap();
    let x = rng.values(100 * 512);
    let mut runs = (0..3).map(|_| {
        let mut out = vec![0.0; 100 * 200];
        kernel.run_with(Policy::Split(0.5), &x, &mut out).unwrap();
        out
    });
    let first = runs.next().unwrap();
    assert!(runs.all(|r| r == first));
}

/// 정수 커널을 쓰면 어느 장치가 맡은 행이든 FP32 반올림만큼만 다르다.
///
/// 장치마다 나눗셈의 마지막 자리가 달라, 8비트로 줄일 때 경계에 걸린 원소가 드물게 1만큼 갈린다.
#[cfg(feature = "gpu")]
#[test]
fn both_devices_agree_in_fast_precision() {
    let mut rng = Rng(10);
    if !FAST_ENGINE.probe_reports().iter().any(|r| r.integer) {
        eprintln!("skipped: this GPU does not use the integer kernels");
        return;
    }
    for (format, inputs, outputs) in [
        (Format::Q4K, 2560, 130),
        (Format::Q6K, 1024, 300),
        (Format::Q6K, 256, 1),
    ] {
        let program = Program::matmul(&rng.weight(format, inputs, outputs).weight).unwrap();
        let kernel = FAST_ENGINE.compile(&program).unwrap();
        let mut differing = 0;
        for rows in [1, 31, 32, 33, 100] {
            let x = rng.values(rows * inputs);
            let mut cpu = vec![0.0; rows * outputs];
            let mut gpu = cpu.clone();
            kernel.run_with(Policy::Cpu, &x, &mut cpu).unwrap();
            kernel.run_with(Policy::Gpu, &x, &mut gpu).unwrap();
            let e = relative_error(&gpu, &widen(&cpu));
            assert!(e < 3e-4, "{format:?} {rows} rows: {e:e}");
            differing += gpu
                .chunks(outputs)
                .zip(cpu.chunks(outputs))
                .filter(|(g, c)| outputs > 1 && relative_error(g, &widen(c)) > 1e-5)
                .count();
        }
        eprintln!("{format:?} {inputs}x{outputs}: {differing} of 197 rows differ");
        assert!(differing < 10, "{format:?}: {differing} of 197 rows differ");
    }
}

/// 유한하지 않은 입력이 섞인 행은 NaN이 되고 다른 행은 그대로다.
#[test]
fn bad_inputs_only_affect_their_own_row() {
    let mut rng = Rng(11);
    let program = Program::matmul(&rng.weight(Format::Q4K, 512, 40).weight).unwrap();
    for engine in [&*FAST_ENGINE, &*EXACT_ENGINE] {
        let kernel = engine.compile(&program).unwrap();
        let clean = rng.values(40 * 512);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = clean.clone();
            x[5 * 512 + 300] = bad;
            let mut policies = vec![Policy::Cpu];
            if kernel.gpu_error().is_none() {
                policies.push(Policy::Gpu);
            }
            for policy in policies {
                let mut want = vec![0.0; 40 * 40];
                let mut got = want.clone();
                kernel.run_with(policy, &clean, &mut want).unwrap();
                kernel.run_with(policy, &x, &mut got).unwrap();
                for (row, (got, want)) in got.chunks(40).zip(want.chunks(40)).enumerate() {
                    if row == 5 {
                        let finite = got.iter().filter(|v| v.is_finite()).count();
                        assert_eq!(finite, 0, "{policy:?} {bad}");
                    } else {
                        assert_eq!(got, want, "{policy:?} {bad} row {row}");
                    }
                }
            }
        }
    }
}

#[test]
fn wrong_lengths_are_errors() {
    let mut rng = Rng(6);
    let kernel = EXACT_ENGINE
        .compile(&Program::matmul(&rng.weight(Format::F32, 4, 2).weight).unwrap())
        .unwrap();
    for policy in [Policy::Auto, Policy::Cpu, Policy::Split(0.5)] {
        assert!(kernel.run_with(policy, &[0.0; 7], &mut [0.0; 2]).is_err());
        assert!(kernel.run_with(policy, &[0.0; 8], &mut [0.0; 2]).is_err());
    }
    assert_eq!(kernel.run(&[], &mut []).unwrap().rows, 0);
    assert!(Weight::new(Format::Q4K, 100, 1, vec![0; 144]).is_err());
    assert!(Weight::new(Format::Q4K, 256, 1, vec![0; 143]).is_err());
}

#[cfg(feature = "gpu")]
#[test]
fn a_kernel_over_budget_runs_on_the_cpu() {
    let mut rng = Rng(7);
    let w = rng.weight(Format::Q4K, 512, 64);
    let e = builder().gpu_memory_budget(1000).cache_dir(None).build();
    let kernel = e.compile(&Program::matmul(&w.weight).unwrap()).unwrap();
    assert!(kernel.gpu_error().is_some());
    let x = rng.values(20 * 512);
    let mut out = vec![0.0; 20 * 64];
    assert!(kernel.run_with(Policy::Gpu, &x, &mut out).is_err());
    assert_eq!(kernel.run(&x, &mut out).unwrap().gpu_rows, 0);
    assert!(relative_error(&out, &w.matmul(&widen(&x))) < FAST);
}

#[test]
fn kernels_can_be_called_from_many_threads() {
    let mut rng = Rng(8);
    let w = rng.weight(Format::Q4K, 256, 64);
    let kernel = EXACT_ENGINE
        .compile(&Program::matmul(&w.weight).unwrap())
        .unwrap();
    let share = if kernel.gpu_error().is_none() {
        0.5
    } else {
        0.0
    };
    std::thread::scope(|s| {
        for i in 0..4 {
            let (kernel, w) = (&kernel, &w);
            s.spawn(move || {
                let mut rng = Rng(100 + i);
                for rows in [40, 70, 33] {
                    let x = rng.values(rows * 256);
                    let mut out = vec![0.0; rows * 64];
                    kernel.run_with(Policy::Split(share), &x, &mut out).unwrap();
                    assert!(relative_error(&out, &w.matmul(&widen(&x))) < EXACT);
                }
            });
        }
    });
}

/// 가중치를 올리는 스레드가 다른 스레드가 기다리는 완료 신호를 먼저 처리할 수 있다. 그것을 장치의 고장으로
/// 여기면 안 된다.
#[test]
fn compiling_does_not_disturb_running_kernels() {
    let mut rng = Rng(13);
    let small = Program::matmul(&rng.weight(Format::F32, 64, 8).weight).unwrap();
    let kernel = EXACT_ENGINE.compile(&small).unwrap();
    if kernel.gpu_error().is_some() {
        return;
    }
    let x = rng.values(32 * 64);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    EXACT_ENGINE.compile(&small).unwrap();
                }
            });
        }
        let mut out = vec![0.0; 32 * 8];
        let failed = (0..1000).find_map(|_| kernel.run_with(Policy::Gpu, &x, &mut out).err());
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(failed.is_none(), "{failed:?}");
    });
}

#[test]
fn dequantize_row_matches_the_format_definition() {
    let mut rng = Rng(10);
    for format in [Format::Q4K, Format::Q6K, Format::F32] {
        let w = rng.weight(format, 512, 3);
        let mut row = vec![0.0; 512];
        for output in 0..3 {
            w.weight.dequantize_row(output, &mut row).unwrap();
            // 단위 벡터를 곱하면 계수가 그대로 나온다.
            for (i, got) in row.iter().enumerate() {
                let mut unit = vec![0.0; 512];
                unit[i] = 1.0;
                let want = w.matmul(&unit)[output];
                assert!(
                    (f64::from(*got) - want).abs() < 1e-7 * want.abs().max(0.1),
                    "{format:?} {output} {i}: {got} {want}"
                );
            }
        }
    }
}

/// 어텐션의 정답. 키와 값은 엔진처럼 16비트로 반올림한다.
fn reference_attention(q: &[f64], k: &[f64], v: &[f64], dim: usize, a: Attention) -> Vec<f64> {
    let narrow = |x: f64| half::f16::from_f64(x).to_f64();
    let (qw, kw) = (a.heads * dim, a.kv_heads * dim);
    let rows = q.len() / qw;
    let turn = |x: &[f64], position: usize| -> Vec<f64> {
        let Some(base) = a.rotary_base else {
            return x.to_vec();
        };
        let half = dim / 2;
        (0..dim)
            .map(|i| {
                let j = i % half;
                let angle = position as f64 / f64::from(base).powf(j as f64 / half as f64);
                let (s, c) = angle.sin_cos();
                if i < half {
                    x[j] * c - x[j + half] * s
                } else {
                    x[j + half] * c + x[j] * s
                }
            })
            .collect()
    };
    let mut out = vec![0.0; q.len()];
    for h in 0..a.heads {
        let g = h * a.kv_heads / a.heads * dim;
        let keys: Vec<Vec<f64>> = (0..rows)
            .map(|r| {
                let key = turn(&k[r * kw + g..][..dim], r);
                key.into_iter().map(narrow).collect()
            })
            .collect();
        for r in 0..rows {
            let query = turn(&q[r * qw + h * dim..][..dim], r);
            let scores: Vec<f64> = keys[..=r]
                .iter()
                .map(|key| {
                    let dot: f64 = key.iter().zip(&query).map(|(a, b)| a * b).sum();
                    dot / (dim as f64).sqrt()
                })
                .collect();
            let top = scores.iter().cloned().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..dim {
                let sum: f64 = (0..=r)
                    .map(|t| weights[t] * narrow(v[t * kw + g + d]))
                    .sum();
                out[r * qw + h * dim + d] = sum / total;
            }
        }
    }
    out
}

/// 질의, 키, 값을 만드는 행렬 곱과 머리별 정규화까지 넣은 프로그램과 그 정답.
struct AttentionCase {
    program: Program,
    weights: [Known; 3],
    shape: Attention,
    dim: usize,
}

impl AttentionCase {
    const INPUT: usize = 48;

    fn new(rng: &mut Rng, dim: usize, shape: Attention) -> Self {
        let (qw, kw) = (shape.heads * dim, shape.kv_heads * dim);
        let weights = [qw, kw, kw].map(|w| rng.weight(Format::F32, Self::INPUT, w));
        let mut b = ProgramBuilder::new(Self::INPUT);
        let x = b.input();
        let [q, k, v] = std::array::from_fn(|i| b.matmul(x, &weights[i].weight).unwrap());
        let q = b.grouped_rms_norm(q, shape.heads, 1e-6).unwrap();
        // 점수가 한쪽으로 쏠리도록 질의를 키운다.
        let q = b.unary(Unary::Scale(3.0), q).unwrap();
        let k = b.grouped_rms_norm(k, shape.kv_heads, 1e-6).unwrap();
        let out = b.attention(q, k, v, shape).unwrap();
        Self {
            program: b.finish(out).unwrap(),
            weights,
            shape,
            dim,
        }
    }

    fn want(&self, x: &[f32]) -> Vec<f64> {
        let [mut q, mut k, v] = std::array::from_fn(|i| self.weights[i].matmul(&widen(x)));
        for (x, gain) in [(&mut q, 3.0), (&mut k, 1.0)] {
            for head in x.chunks_exact_mut(self.dim) {
                let mean = head.iter().map(|v| v * v).sum::<f64>() / self.dim as f64;
                let scale = gain / (mean + 1e-6).sqrt();
                head.iter_mut().for_each(|v| *v *= scale);
            }
        }
        reference_attention(&q, &k, &v, self.dim, self.shape)
    }
}

const ROTARY: Attention = Attention {
    heads: 8,
    kv_heads: 2,
    rotary_base: Some(10_000.0),
};

/// FP32 반올림보다 넉넉하다. 16비트로 줄일 때 경계에 걸린 원소가 1만 개에 몇 개꼴로 정답과 한 칸(약 1e-3) 갈린다.
/// 제곱평균으로 2e-5 안팎이다.
const ATTENTION: f64 = 1e-4;

fn policies(kernel: &Kernel) -> Vec<Policy> {
    let mut p = vec![Policy::Cpu, Policy::Auto];
    if kernel.gpu_error().is_none() {
        p.push(Policy::Gpu);
    }
    p
}

#[test]
fn attention_matches_double_precision() {
    let mut rng = Rng(20);
    for (dim, shape) in [
        (128, ROTARY),
        (
            64,
            Attention {
                heads: 3,
                kv_heads: 3,
                ..ROTARY
            },
        ),
        (
            40,
            Attention {
                heads: 4,
                kv_heads: 1,
                rotary_base: None,
            },
        ),
    ] {
        let case = AttentionCase::new(&mut rng, dim, shape);
        let kernel = EXACT_ENGINE.compile(&case.program).unwrap();
        assert_eq!(
            kernel.gpu_error().is_none(),
            EXACT_ENGINE.gpu_name().is_some()
        );
        // GPU는 1024행이 넘으면 조각으로 나눠 이어 계산한다.
        let long = if dim == 64 { 1100 } else { 300 };
        for rows in [1, 16, 127, 129, long] {
            let x = rng.values(rows * AttentionCase::INPUT);
            let want = case.want(&x);
            for policy in policies(&kernel) {
                let mut out = vec![f32::NAN; want.len()];
                let mut s = kernel.sequence();
                let r = kernel.extend_with(policy, &mut s, &x, &mut out).unwrap();
                assert!(
                    matches!(r.outcome, Outcome::AsPlanned { .. }),
                    "{:?}",
                    r.outcome
                );
                assert_eq!(s.len(), rows);
                let e = relative_error(&out, &want);
                assert!(
                    e < ATTENTION,
                    "{policy:?} {rows} rows, {dim}-wide heads: {e:e}"
                );
            }
        }
    }
}

/// 여러 번에 나눠, 장치를 바꿔 가며, 자르고 갈라져도 한 번에 계산한 결과와 같다.
#[test]
fn a_sequence_can_be_extended_truncated_and_cloned() {
    let mut rng = Rng(21);
    let case = AttentionCase::new(&mut rng, 128, ROTARY);
    let kernel = EXACT_ENGINE.compile(&case.program).unwrap();
    let (iw, ow) = (AttentionCase::INPUT, kernel.output_width());
    let x = rng.values(420 * iw);
    let want = case.want(&x);
    let policies = policies(&kernel);
    let mut turn = 0;
    let mut extend = |s: &mut Sequence, rows: usize| {
        let from = s.len();
        turn += 1;
        let policy = policies[turn % policies.len()];
        let mut out = vec![f32::NAN; rows * ow];
        let x = &x[from * iw..][..rows * iw];
        kernel.extend_with(policy, s, x, &mut out).unwrap();
        let e = relative_error(&out, &want[from * ow..][..rows * ow]);
        assert!(e < ATTENTION, "{policy:?} rows {from}+{rows}: {e:e}");
    };
    // 정책의 수가 달라도 모든 조합이 나오도록 여러 번 돈다.
    for steps in [
        &[1, 1, 1, 60, 65, 1, 127, 3, 161][..],
        &[300, 1, 1, 118],
        &[33, 33, 33, 33, 33, 255],
    ] {
        let mut s = kernel.sequence();
        for &rows in steps {
            extend(&mut s, rows);
        }
        assert_eq!(s.len(), 420);
        s.truncate(1000);
        assert_eq!(s.len(), 420);
        s.truncate(131);
        extend(&mut s, 5);
        extend(&mut s, 150);
        let mut branch = s.clone();
        s.truncate(10);
        extend(&mut s, 77);
        extend(&mut branch, 40);
        assert_eq!((s.len(), branch.len()), (87, 326));
    }
}

/// 꺼낸 값을 여러 조각으로 넣어도, 다른 커널에 넣어도 이어서 계산할 수 있다.
#[test]
fn stored_keys_and_values_can_move_to_another_kernel() {
    let mut rng = Rng(24);
    let case = AttentionCase::new(&mut rng, 64, ROTARY);
    let kernel = EXACT_ENGINE.compile(&case.program).unwrap();
    let other = EXACT_ENGINE.compile(&case.program).unwrap();
    let (iw, ow) = (AttentionCase::INPUT, kernel.output_width());
    let x = rng.values(420 * iw);
    let want = case.want(&x);
    let width = 64 * ROTARY.kv_heads;
    for policy in policies(&kernel) {
        let mut s = kernel.sequence();
        let mut out = vec![0.0; 300 * ow];
        kernel
            .extend_with(policy, &mut s, &x[..300 * iw], &mut out)
            .unwrap();
        let mut copy = other.sequence();
        for rows in [0..100, 100..101, 101..300] {
            let mut keys = vec![0; rows.len() * width];
            let mut values = keys.clone();
            s.export(0, rows, &mut keys, &mut values).unwrap();
            copy.import(&[(&keys, &values)]).unwrap();
        }
        assert_eq!((copy.len(), copy.bytes()), (300, s.bytes()));
        s.release_gpu_copy();
        for (kernel, s) in [(&kernel, &mut s), (&other, &mut copy)] {
            let mut out = vec![0.0; 120 * ow];
            kernel
                .extend_with(policy, s, &x[300 * iw..], &mut out)
                .unwrap();
            let e = relative_error(&out, &want[300 * ow..]);
            assert!(e < ATTENTION, "{policy:?}: {e:e}");
        }
    }

    let mut s = kernel.sequence();
    kernel
        .extend(&mut s, &x[..200 * iw], &mut vec![0.0; 200 * ow])
        .unwrap();
    let mut seen = std::collections::HashSet::new();
    let mut branch = s.clone();
    branch.truncate(130);
    assert_eq!(s.unique_bytes(&mut seen), s.bytes());
    // 첫 덩어리는 함께 쓰고, 잘린 둘째 덩어리만 새로 생긴다.
    assert_eq!(branch.unique_bytes(&mut seen), s.bytes() / 2);

    let (mut keys, mut values) = (vec![0; width], vec![0; width]);
    assert!(s.export(0, 200..201, &mut keys, &mut values).is_err());
    assert!(s.export(1, 0..1, &mut keys, &mut values).is_err());
    assert!(s.export(0, 0..2, &mut keys, &mut values).is_err());
    assert!(s.import(&[]).is_err());
    assert!(s.import(&[(&keys[1..], &values[1..])]).is_err());
    assert!(s.import(&[(&keys, &values[1..])]).is_err());
    assert_eq!(s.len(), 200);
}

/// 유한하지 않은 행을 잘라 내면 흔적이 남지 않는다.
#[test]
fn truncation_removes_bad_rows() {
    let mut rng = Rng(22);
    let case = AttentionCase::new(&mut rng, 64, ROTARY);
    let kernel = EXACT_ENGINE.compile(&case.program).unwrap();
    let iw = AttentionCase::INPUT;
    let x = rng.values(200 * iw);
    let want = case.want(&x);
    for bad_policy in policies(&kernel) {
        for policy in policies(&kernel) {
            let mut s = kernel.sequence();
            let mut out = vec![0.0; 100 * kernel.output_width()];
            kernel
                .extend_with(bad_policy, &mut s, &x[..100 * iw], &mut out)
                .unwrap();
            let bad = vec![f32::NAN; 100 * iw];
            kernel
                .extend_with(bad_policy, &mut s, &bad, &mut out)
                .unwrap();
            assert!(out.iter().all(|v| v.is_nan()), "{bad_policy:?}");
            s.truncate(100);
            kernel
                .extend_with(policy, &mut s, &x[100 * iw..], &mut out)
                .unwrap();
            let e = relative_error(&out, &want[out.len()..]);
            assert!(e < ATTENTION, "{bad_policy:?} then {policy:?}: {e:e}");
        }
    }
}

#[test]
fn misuse_of_sequences_is_an_error() {
    let mut rng = Rng(23);
    let case = AttentionCase::new(&mut rng, 64, ROTARY);
    let kernel = EXACT_ENGINE.compile(&case.program).unwrap();
    let other = EXACT_ENGINE.compile(&case.program).unwrap();
    let x = rng.values(2 * AttentionCase::INPUT);
    let mut out = vec![0.0; 2 * kernel.output_width()];
    let mut s = kernel.sequence();
    assert!(kernel.run(&x, &mut out).is_err());
    assert!(other.extend(&mut s, &x, &mut out).is_err());
    assert!(
        kernel
            .extend_with(Policy::Split(0.5), &mut s, &x, &mut out)
            .is_err()
    );
    for policy in policies(&kernel) {
        assert!(
            kernel
                .extend_with(policy, &mut s, &x[1..], &mut out)
                .is_err()
        );
    }
    assert!(s.is_empty());
    assert_eq!(kernel.extend(&mut s, &[], &mut []).unwrap().rows, 0);

    let mut b = ProgramBuilder::new(64);
    let v = b.input();
    for (heads, kv_heads) in [(3, 1), (4, 3), (0, 1), (64, 64), (8, 2)] {
        let shape = Attention {
            heads,
            kv_heads,
            rotary_base: None,
        };
        assert!(b.attention(v, v, v, shape).is_err(), "{shape:?}");
    }
    assert!(b.grouped_rms_norm(v, 3, 1e-6).is_err());
}
