//! 연산을 한 번 적으면 엔진이 이 PC에서 빠른 쪽을 골라 실행한다.

use rust_adaptive_compute_engine::*;

fn main() -> Result<()> {
    // GPU 시험용 자식 프로세스로 다시 실행될 수 있으므로 가장 먼저 부른다.
    #[cfg(feature = "gpu")]
    probe_hook();
    let engine = Engine::default();
    println!(
        "GPU: {}",
        engine.gpu_name().unwrap_or("none, using the CPU")
    );

    // y = tanh(x * W + bias), 한 행에 768개 값을 받아 1,024개를 낸다.
    let (inputs, outputs) = (768, 1024);
    let coefficients: Vec<f32> = (0..inputs * outputs)
        .map(|i| ((i * 31) % 17) as f32 / 1000.0 - 0.008)
        .collect();
    let weight = Weight::from_f32(inputs, outputs, &coefficients)?;
    let mut b = ProgramBuilder::new(inputs);
    let x = b.input();
    let y = b.matmul(x, &weight)?;
    let bias = b.constant(vec![0.1; outputs]);
    let y = b.binary(Binary::Add, y, bias)?;
    let y = b.unary(Unary::Tanh, y)?;
    let kernel = engine.compile(&b.finish(y)?)?;

    for rows in [1, 64, 2048] {
        let input = vec![0.5; rows * inputs];
        let mut output = vec![0.0; rows * outputs];
        let report = kernel.run(&input, &mut output)?;
        println!(
            "{rows:>5} rows: {:>8.2?}, {} on the GPU, first value {:.4}",
            report.elapsed, report.gpu_rows, output[0]
        );
    }
    Ok(())
}
