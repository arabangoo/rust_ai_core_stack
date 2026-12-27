//! 자기 커널을 `Region`으로 감싸면 엔진 없이도 행 분할과 실패 복구를 쓸 수 있다.

use rust_adaptive_compute_engine::*;
use std::time::Instant;

/// 픽셀(빨강, 초록, 파랑)마다 밝기 하나를 낸다.
struct Luminance {
    fail: bool,
}

impl Region for Luminance {
    fn input_width(&self) -> usize {
        3
    }
    fn output_width(&self) -> usize {
        1
    }
    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        let start = Instant::now();
        if self.fail {
            return Err(Error::DeviceLost("simulated driver reset".into()));
        }
        for (rgb, y) in input.chunks_exact(3).zip(output) {
            *y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        }
        Ok(Timing {
            execute: start.elapsed(),
            ..Timing::default()
        })
    }
}

fn main() -> Result<()> {
    let pixels = vec![1.0f32; 3 * 1000];
    let mut output = vec![0.0; 1000];
    let healthy = Luminance { fail: false };
    for fail in [false, true] {
        // 두 번째 자리에는 보통 다른 장치의 구현이 온다.
        let outcome = run_split(&healthy, &Luminance { fail }, 400, &pixels, &mut output)?;
        assert!(output.iter().all(|y| (y - 1.0).abs() < 1e-6));
        println!("{outcome:?}");
    }
    Ok(())
}
