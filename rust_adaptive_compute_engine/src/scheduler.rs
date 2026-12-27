use crate::error::{Error, Result};
use crate::region::{Region, Timing};
use std::ops::Range;

/// 나눠 실행한 결과.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// 계획대로 끝났다. 행을 받지 않은 장치의 시간은 0이다.
    AsPlanned { cpu: Timing, gpu: Timing },
    /// GPU 몫을 CPU가 다시 계산했다. 출력은 맞지만 GPU 성능 기록으로 쓰면 안 된다.
    Recovered { rows: Range<usize>, cause: Error },
}

/// 앞쪽 `gpu_rows`행을 `gpu`에, 나머지를 `cpu`에 맡겨 동시에 계산한다.
///
/// GPU가 오류를 내거나 그 스레드가 패닉하면 CPU가 해당 행을 처음부터 다시 계산한다.
/// 두 구현은 같은 계산을 해야 하며, 그 여부는 확인하지 않는다.
pub fn run_split(
    cpu: &dyn Region,
    gpu: &dyn Region,
    gpu_rows: usize,
    input: &[f32],
    output: &mut [f32],
) -> Result<Outcome> {
    let (iw, ow) = (cpu.input_width(), cpu.output_width());
    if (iw, ow) != (gpu.input_width(), gpu.output_width()) {
        return Err(Error::Shape("the two regions have different widths".into()));
    }
    let rows = input.len() / iw.max(1);
    if rows * iw != input.len() || rows * ow != output.len() || gpu_rows > rows {
        return Err(Error::Shape(format!(
            "cannot give {gpu_rows} rows to the GPU with input {} and output {}",
            input.len(),
            output.len()
        )));
    }
    if gpu_rows == 0 {
        return Ok(Outcome::AsPlanned {
            cpu: cpu.run(input, output)?,
            gpu: Timing::default(),
        });
    }
    let (gpu_in, cpu_in) = input.split_at(gpu_rows * iw);
    // 두 출력 구간이 겹치지 않는다는 것을 빌림 검사기가 컴파일할 때 확인한다.
    let (gpu_out, cpu_out) = output.split_at_mut(gpu_rows * ow);
    let (gpu_result, cpu_result) = std::thread::scope(|scope| {
        let task = std::thread::Builder::new()
            .name("ace-gpu".into())
            .spawn_scoped(scope, || gpu.run(gpu_in, &mut *gpu_out));
        let cpu_result = if cpu_in.is_empty() {
            Ok(Timing::default())
        } else {
            cpu.run(cpu_in, cpu_out)
        };
        let gpu_result = match task {
            Ok(task) => task
                .join()
                .unwrap_or_else(|_| Err(Error::DeviceLost("the GPU thread panicked".into()))),
            Err(e) => Err(Error::Unsupported(format!(
                "cannot start the GPU thread: {e}"
            ))),
        };
        (gpu_result, cpu_result)
    });
    let cpu_time = cpu_result?;
    match gpu_result {
        Ok(gpu) => Ok(Outcome::AsPlanned { cpu: cpu_time, gpu }),
        Err(cause) => {
            cpu.run(gpu_in, gpu_out)?;
            Ok(Outcome::Recovered {
                rows: 0..gpu_rows,
                cause,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(PartialEq)]
    enum Fault {
        None,
        Error,
        Panic,
    }

    /// 한 행 세 값을 더한다. 고장 나기 전에 출력을 일부러 더럽힌다.
    struct Sum(Fault);
    impl Region for Sum {
        fn input_width(&self) -> usize {
            3
        }
        fn output_width(&self) -> usize {
            1
        }
        fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
            for (x, o) in input.chunks_exact(3).zip(output) {
                *o = x.iter().sum();
                if self.0 != Fault::None {
                    *o = f32::NAN;
                    assert!(self.0 != Fault::Panic, "injected");
                    return Err(Error::DeviceLost("injected".into()));
                }
            }
            Ok(Timing::default())
        }
    }

    #[test]
    fn every_fault_still_gives_the_right_output() {
        let x: Vec<f32> = (0..30).map(|v| v as f32).collect();
        let want: Vec<f32> = x.chunks_exact(3).map(|r| r.iter().sum()).collect();
        for fault in [Fault::None, Fault::Error, Fault::Panic] {
            let healthy = fault == Fault::None;
            let gpu = Sum(fault);
            for rows in [0, 1, 4, 10] {
                let mut out = vec![0.0; 10];
                let r = run_split(&Sum(Fault::None), &gpu, rows, &x, &mut out).unwrap();
                assert_eq!(out, want);
                assert_eq!(matches!(r, Outcome::AsPlanned { .. }), healthy || rows == 0);
            }
        }
    }

    #[test]
    fn bad_shapes_are_errors_not_panics() {
        let s = Sum(Fault::None);
        assert!(run_split(&s, &s, 11, &[0.0; 30], &mut [0.0; 10]).is_err());
        assert!(run_split(&s, &s, 1, &[0.0; 31], &mut [0.0; 10]).is_err());
        assert!(run_split(&s, &s, 1, &[0.0; 30], &mut [0.0; 9]).is_err());
    }
}
