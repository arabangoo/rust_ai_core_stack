//! 이 PC에서 CPU, GPU, 분할, 자동 선택의 시간을 비교한다.
//!
//! ```text
//! cargo run --release --example bench                    # 언어 모델 크기의 묶음들
//! cargo run --release --example bench -- ffn 512 15      # 종류, 행 수, 반복 횟수
//! cargo run --release --example bench -- layer 512 9     # 어텐션까지 든 트랜스포머 층 하나
//! cargo run --release --example bench -- ffn 512 15 exact
//! cargo run --release --example bench -- ffn 512 6 sustained  # 방식마다 6초씩 계속 실행
//! ```
//!
//! 가중치는 난수지만 크기와 형식은 Qwen3-4B와 같다. 계산 시간은 값에 따라 달라지지 않는다.

use rust_adaptive_compute_engine::*;
use std::time::Instant;

fn main() -> Result<()> {
    probe_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exact = args.iter().any(|a| a == "exact");
    let engine = Engine::builder()
        .precision(if exact {
            Precision::Exact
        } else {
            Precision::Fast
        })
        .cache_dir(None)
        .build();
    println!("GPU: {}", engine.gpu_name().unwrap_or("none"));
    for r in engine.probe_reports() {
        println!(
            "  {:?}: {} {}",
            r.backend,
            r.adapter,
            r.failure
                .as_deref()
                .unwrap_or(if r.integer { "ok, integer" } else { "ok, f32" })
        );
    }
    let number =
        |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let sustained = args.iter().any(|a| a == "sustained");
    match args.first().map(String::as_str) {
        Some(kind @ ("key" | "gate" | "ffn" | "layer")) if sustained => {
            sustain(&engine, kind, number(1, 512), number(2, 6))
        }
        Some(kind @ ("key" | "gate" | "ffn" | "layer")) => {
            bench(&engine, kind, number(1, 512), number(2, 9))
        }
        _ => {
            for (kind, rows) in [
                ("key", 128),
                ("gate", 512),
                ("ffn", 128),
                ("ffn", 512),
                ("layer", 512),
            ] {
                bench(&engine, kind, rows, 7)?;
            }
            Ok(())
        }
    }
}

/// 방식마다 `seconds`초씩 쉬지 않고 실행한다. 노트북은 뜨거워지면 느려지므로 짧은 측정과 다를 수 있다.
fn sustain(engine: &Engine, kind: &str, rows: usize, seconds: usize) -> Result<()> {
    let program = program(kind)?;
    let kernel = engine.compile(&program)?;
    let input = input(rows * program.input_width());
    let mut output = vec![0.0; rows * program.output_width()];
    let mut policies = vec![("CPU", Policy::Cpu)];
    if kernel.gpu_error().is_none() {
        policies.push(("GPU", Policy::Gpu));
        if kind != "layer" {
            policies.push(("split 70%", Policy::Split(0.7)));
        }
        policies.push(("auto", Policy::Auto));
    }
    println!("\n{kind}, {rows} rows, {seconds} s per block, mean ms per call");
    // 뒤로 갈수록 뜨거워지는 치우침을 없애려고 순서를 뒤집어 한 번 더 잰다.
    let forward: Vec<usize> = (0..policies.len()).collect();
    let mut blocks = vec![vec![]; policies.len()];
    for &i in forward.iter().chain(forward.iter().rev()) {
        let (start, mut calls) = (Instant::now(), 0);
        while start.elapsed().as_secs_f64() < seconds as f64 {
            call(&kernel, kind, policies[i].1, &input, &mut output)?;
            calls += 1;
        }
        blocks[i].push(start.elapsed().as_secs_f64() * 1e3 / f64::from(calls));
    }
    for ((name, _), b) in policies.iter().zip(&blocks) {
        println!(
            "  {name:<10} {:>8.2} {:>8.2}   mean {:>8.2}",
            b[0],
            b[1],
            (b[0] + b[1]) / 2.0
        );
    }
    Ok(())
}

/// 층은 부를 때마다 빈 시퀀스에서 시작한다. 프롬프트를 처음 읽는 것과 같다.
fn call(
    kernel: &Kernel,
    kind: &str,
    policy: Policy,
    input: &[f32],
    output: &mut [f32],
) -> Result<Report> {
    if kind == "layer" {
        kernel.extend_with(policy, &mut kernel.sequence(), input, output)
    } else {
        kernel.run_with(policy, input, output)
    }
}

fn program(kind: &str) -> Result<Program> {
    match kind {
        "key" => Program::matmul(&weight(2560, 1024)),
        "gate" => Program::matmul(&weight(2560, 9728)),
        "layer" => layer(),
        _ => Program::gated_ffn(
            &weight(2560, 9728),
            &weight(2560, 9728),
            &weight(9728, 2560),
        ),
    }
}

/// Qwen3-4B의 층 하나: 정규화, 회전 위치 부호를 쓰는 어텐션, 게이트가 있는 피드포워드.
fn layer() -> Result<Program> {
    let shape = Attention {
        heads: 32,
        kv_heads: 8,
        rotary_base: Some(1e6),
    };
    let mut b = ProgramBuilder::new(2560);
    let x = b.input();
    let n = b.rms_norm(x, 1e-6)?;
    let q = b.matmul(n, &weight(2560, 4096))?;
    let k = b.matmul(n, &weight(2560, 1024))?;
    let v = b.matmul(n, &weight(2560, 1024))?;
    let q = b.grouped_rms_norm(q, shape.heads, 1e-6)?;
    let k = b.grouped_rms_norm(k, shape.kv_heads, 1e-6)?;
    let a = b.attention(q, k, v, shape)?;
    let a = b.matmul(a, &weight(4096, 2560))?;
    let x = b.binary(Binary::Add, x, a)?;
    let n = b.rms_norm(x, 1e-6)?;
    let gate = b.matmul(n, &weight(2560, 9728))?;
    let gate = b.unary(Unary::Silu, gate)?;
    let up = b.matmul(n, &weight(2560, 9728))?;
    let hidden = b.binary(Binary::Mul, gate, up)?;
    let down = b.matmul(hidden, &weight(9728, 2560))?;
    let out = b.binary(Binary::Add, x, down)?;
    b.finish(out)
}

fn input(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
        .collect()
}

fn bench(engine: &Engine, kind: &str, rows: usize, repeats: usize) -> Result<()> {
    let program = program(kind)?;
    let start = Instant::now();
    let kernel = engine.compile(&program)?;
    println!(
        "\n{kind}, {rows} rows (compiled and measured in {:.2?})",
        start.elapsed()
    );

    let mut policies = vec![("CPU".to_owned(), Policy::Cpu)];
    if let Some(why) = kernel.gpu_error() {
        println!("  CPU only: {why}");
    } else {
        policies.push(("GPU".into(), Policy::Gpu));
        // 어텐션의 행은 앞의 행에 의존하므로 나눌 수 없다.
        let shares: &[f32] = if kind == "layer" {
            &[]
        } else {
            &[0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        };
        for &share in shares {
            policies.push((format!("split {:.0}%", share * 100.0), Policy::Split(share)));
        }
        policies.push(("auto".into(), Policy::Auto));
    }
    let input = input(rows * program.input_width());
    let mut output = vec![0.0; rows * program.output_width()];
    let mut times = vec![vec![]; policies.len()];
    let mut last = vec![None; policies.len()];
    // 온도와 클럭이 한 후보에만 유리하지 않게 회차마다 순서를 섞어 모든 후보를 잰다. 첫 회차는 버린다.
    let mut order: Vec<usize> = (0..policies.len()).collect();
    let mut seed = 1usize;
    for round in 0..=repeats {
        for i in (1..order.len()).rev() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) & 0xffff_ffff;
            order.swap(i, (seed >> 16) % (i + 1));
        }
        for &i in &order {
            let policy = policies[i].1;
            let report = call(&kernel, kind, policy, &input, &mut output)?;
            if round > 0 {
                times[i].push(report.elapsed.as_secs_f64() * 1e3);
            }
            last[i] = Some(report);
        }
    }
    let median = |t: &mut Vec<f64>| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    let medians: Vec<f64> = times.iter_mut().map(median).collect();
    let single = medians.iter().take(2).copied().fold(f64::MAX, f64::min);
    println!(
        "  {:<10} {:>8} {:>9} {:>9} {:>9} {:>9} {:>7}",
        "policy", "gpu rows", "median ms", "min ms", "cpu ms", "gpu ms", "gain"
    );
    for (i, (name, _)) in policies.iter().enumerate() {
        let Some(Report {
            gpu_rows,
            outcome: Outcome::AsPlanned { cpu, gpu },
            ..
        }) = &last[i]
        else {
            println!("  {name:<10} recovered from a GPU failure");
            continue;
        };
        println!(
            "  {name:<10} {gpu_rows:>8} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>6.2}x",
            medians[i],
            times[i][0],
            cpu.total().as_secs_f64() * 1e3,
            gpu.total().as_secs_f64() * 1e3,
            single / medians[i],
        );
    }
    Ok(())
}

fn weight(inputs: usize, outputs: usize) -> Weight {
    let mut seed = 1u32;
    let mut data = vec![0u8; inputs / 256 * 144 * outputs];
    for b in &mut data {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (seed >> 24) as u8;
    }
    for block in data.chunks_exact_mut(144) {
        // 반정밀도로 약 0.001인 배율 두 개.
        block[..4].copy_from_slice(&[0x19, 0x14, 0x19, 0x14]);
    }
    Weight::new(Format::Q4K, inputs, outputs, data).expect("sizes match")
}
