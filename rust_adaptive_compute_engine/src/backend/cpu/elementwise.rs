use super::simd::dispatch;
use crate::program::{Binary, Instr, Leaf, Source, Unary};
use rayon::prelude::*;

/// 한 번에 계산하는 원소 수. 중간값이 L1 캐시에 머문다.
const CHUNK: usize = 512;
/// 한 작업이 맡는 원소 수의 하한.
const TASK: usize = 32 * 1024;

type Lane = [f32; CHUNK];

pub fn map<'a>(
    leaves: &[Leaf],
    code: &[Instr],
    width: usize,
    read: impl Fn(Source) -> &'a [f32],
    out: &mut [f32],
) {
    let inputs: Vec<(&[f32], bool)> = leaves
        .iter()
        .map(|l| match l {
            Leaf::Value(s) => (read(*s), false),
            Leaf::Constant(c) => (&c[..], true),
        })
        .collect();
    let rows_per_task = TASK.div_ceil(width);
    out.par_chunks_mut(rows_per_task * width)
        .enumerate()
        .for_each(|(t, out)| {
            let mut stack: Vec<Lane> = vec![[0.0; CHUNK]; code.len().div_ceil(2) + 1];
            for (r, row) in out.chunks_exact_mut(width).enumerate() {
                let base = (t * rows_per_task + r) * width;
                for (c, out) in row.chunks_mut(CHUNK).enumerate() {
                    let column = c * CHUNK;
                    let mut top = 0;
                    for instr in code {
                        match *instr {
                            Instr::Leaf(i) => {
                                let (data, constant) = inputs[i];
                                let at = if constant { column } else { base + column };
                                stack[top][..out.len()].copy_from_slice(&data[at..][..out.len()]);
                                top += 1;
                            }
                            Instr::Unary(op) => unary(op, &mut stack[top - 1]),
                            Instr::Binary(op) => {
                                let (a, b) = stack.split_at_mut(top - 1);
                                binary(op, &mut a[top - 2], &b[0]);
                                top -= 1;
                            }
                        }
                    }
                    out.copy_from_slice(&stack[0][..out.len()]);
                }
            }
        });
}

/// 정확도 약 2ulp인 지수 함수. 반복문이 벡터 명령으로 바뀌도록 분기 없이 쓴다.
#[inline(always)]
pub(super) fn exp(x: f32) -> f32 {
    // 1.5 * 2^23을 더했다 빼면 가장 가까운 정수가 가수 아래쪽에 남는다.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_67 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    p * f32::from_bits(
        shifted
            .to_bits()
            .wrapping_sub(ROUND.to_bits())
            .wrapping_add(127)
            << 23,
    )
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    // 음수 쪽에서 계산해야 큰 양수에서도 지수가 넘치지 않는다.
    let e = exp(-x.abs());
    (if x >= 0.0 { 1.0 } else { e }) / (1.0 + e)
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    let e = exp(-2.0 * x.abs());
    let t = (1.0 - e) / (1.0 + e);
    // 0 근처에서는 위 식의 유효 숫자가 사라진다.
    let t = if x.abs() < 0.05 {
        x.abs() * (1.0 - x * x * (1.0 / 3.0))
    } else {
        t
    };
    t.copysign(x)
}

#[inline(always)]
fn unary_body(op: Unary, v: &mut Lane) {
    #[inline(always)]
    fn each(v: &mut Lane, f: impl Fn(f32) -> f32) {
        for x in v {
            *x = f(*x);
        }
    }
    match op {
        Unary::Silu => each(v, |x| x * sigmoid(x)),
        Unary::GeluTanh => each(v, |x| {
            0.5 * x * (1.0 + tanh(0.797_884_6 * (x + 0.044_715 * x * x * x)))
        }),
        Unary::Relu => each(v, |x| if x > 0.0 { x } else { 0.0 }),
        Unary::Sigmoid => each(v, sigmoid),
        Unary::Tanh => each(v, tanh),
        Unary::Exp => each(v, exp),
        Unary::Abs => each(v, f32::abs),
        Unary::Square => each(v, |x| x * x),
        Unary::Scale(s) => each(v, |x| x * s),
        Unary::Offset(s) => each(v, |x| x + s),
    }
}

#[inline(always)]
fn binary_body(op: Binary, a: &mut Lane, b: &Lane) {
    #[inline(always)]
    fn each(a: &mut Lane, b: &Lane, f: impl Fn(f32, f32) -> f32) {
        for (a, b) in a.iter_mut().zip(b) {
            *a = f(*a, *b);
        }
    }
    match op {
        Binary::Add => each(a, b, |a, b| a + b),
        Binary::Sub => each(a, b, |a, b| a - b),
        Binary::Mul => each(a, b, |a, b| a * b),
        Binary::Min => each(a, b, |a, b| if b < a { b } else { a }),
        Binary::Max => each(a, b, |a, b| if b > a { b } else { a }),
    }
}

dispatch!(fn unary(op: Unary, v: &mut Lane) = unary_body);
dispatch!(fn binary(op: Binary, a: &mut Lane, b: &Lane) = binary_body);

#[inline(always)]
fn norm_row_body(x: &[f32], eps: f32, out: &mut [f32]) {
    let mut sums = [0f32; 16];
    let chunks = x.chunks_exact(16);
    let tail: f32 = chunks.remainder().iter().map(|v| v * v).sum();
    for c in chunks {
        for (s, v) in sums.iter_mut().zip(c) {
            *s += v * v;
        }
    }
    let mean = (sums.iter().sum::<f32>() + tail) / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for (o, v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
}
dispatch!(fn norm_row(x: &[f32], eps: f32, out: &mut [f32]) = norm_row_body);

pub fn rms_norm(x: &[f32], width: usize, eps: f32, out: &mut [f32]) {
    let rows = TASK.div_ceil(width) * width;
    out.par_chunks_mut(rows)
        .zip(x.par_chunks(rows))
        .for_each(|(out, x)| {
            for (o, x) in out.chunks_exact_mut(width).zip(x.chunks_exact(width)) {
                norm_row(x, eps, o);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_match_the_standard_library() {
        for i in -4000..4000 {
            let x = i as f32 * 0.02;
            let close = |a: f32, b: f32| (a - b).abs() <= 3e-6 * b.abs().max(1e-3);
            assert!(close(exp(x), (x as f64).exp() as f32), "exp {x}");
            assert!(
                close(tanh(x), (x as f64).tanh() as f32),
                "tanh {x} {}",
                tanh(x)
            );
            let s = 1.0 / (1.0 + (-x as f64).exp());
            assert!(close(sigmoid(x), s as f32), "sigmoid {x}");
        }
        assert_eq!(sigmoid(f32::MAX), 1.0);
    }
}
