//! FP32 행렬 곱. 가중치 네 줄을 풀어 입력 여러 행과 내적한다.

use super::{Columns, simd::dispatch};
use crate::weight::{Weight, decode};
use rayon::prelude::*;

pub const OUTPUTS: usize = 4;
const ROWS: usize = 6;
/// 한 작업이 맡는 출력 수.
const TASK: usize = 32;
const LANES: usize = 16;

dispatch!(fn decode_row(w: &Weight, output: usize, out: &mut [f32]) = decode_row_body);
#[inline(always)]
fn decode_row_body(w: &Weight, output: usize, out: &mut [f32]) {
    decode(w.format, w.row(output), out);
}

pub fn matmul(w: &Weight, x: &[f32], out: &mut [f32]) {
    let k = w.inputs;
    let rows = x.len() / k;
    let columns = Columns::new(out, w.outputs);
    (0..w.outputs.div_ceil(TASK)).into_par_iter().for_each_init(
        || vec![0f32; OUTPUTS * k],
        |buf, task| {
            let end = ((task + 1) * TASK).min(w.outputs);
            for first in (task * TASK..end).step_by(OUTPUTS) {
                let count = OUTPUTS.min(end - first);
                for i in 0..count {
                    decode_row(w, first + i, &mut buf[i * k..][..k]);
                }
                let mut r = 0;
                while r < rows {
                    let n = if r + ROWS <= rows { ROWS } else { 1 };
                    let mut acc = [[0f32; OUTPUTS]; ROWS];
                    dot(n, k, buf, &x[r * k..][..n * k], &mut acc);
                    for (i, acc) in acc[..n].iter().enumerate() {
                        // SAFETY: 출력 번호 구간은 작업마다 다르다.
                        #[allow(unsafe_code)]
                        unsafe {
                            columns.write(r + i, first, &acc[..count]);
                        }
                    }
                    r += n;
                }
            }
        },
    );
}

/// 길이 `k`인 줄끼리의 내적을 모두 구해 `out`에 더한다. `out`의 줄 하나는 `x`의 줄 하나이고 간격은 `stride`다.
///
/// `w`에는 `count`줄이 있고, 네 줄씩 읽으므로 네 줄 경계까지 자리가 더 있어야 한다.
pub fn products(k: usize, count: usize, w: &[f32], x: &[f32], out: &mut [f32], stride: usize) {
    for first in (0..count).step_by(OUTPUTS) {
        let w = &w[first * k..][..OUTPUTS * k];
        let used = OUTPUTS.min(count - first);
        let mut r = 0;
        let rows = x.len() / k;
        while r < rows {
            let n = if r + ROWS <= rows { ROWS } else { 1 };
            let mut acc = [[0f32; OUTPUTS]; ROWS];
            dot(n, k, w, &x[r * k..][..n * k], &mut acc);
            for (i, acc) in acc[..n].iter().enumerate() {
                let line = &mut out[(r + i) * stride + first..][..used];
                for (o, a) in line.iter_mut().zip(acc) {
                    *o += a;
                }
            }
            r += n;
        }
    }
}

#[allow(unsafe_code)]
fn dot(n: usize, k: usize, w: &[f32], x: &[f32], out: &mut [[f32; OUTPUTS]; ROWS]) {
    assert!(w.len() >= OUTPUTS * k && x.len() >= n * k && n <= ROWS);
    #[cfg(target_arch = "x86_64")]
    match super::simd::level() {
        // SAFETY: 명령 지원과 길이를 확인했다.
        super::simd::Level::Avx512 if n == ROWS => {
            return unsafe { x86::avx512::<ROWS>(k, w, x, out) };
        }
        // SAFETY: 위와 같다.
        super::simd::Level::Avx512 => return unsafe { x86::avx512::<1>(k, w, x, out) },
        // SAFETY: 위와 같다. 레지스터가 16개라 행을 셋씩 처리한다.
        super::simd::Level::Avx2 if n == ROWS => unsafe {
            let (a, b) = out.split_at_mut(3);
            x86::avx2::<3>(k, w, x, a);
            return x86::avx2::<3>(k, w, &x[3 * k..], b);
        },
        // SAFETY: 위와 같다.
        super::simd::Level::Avx2 => return unsafe { x86::avx2::<1>(k, w, x, out) },
        super::simd::Level::Portable => {}
    }
    for (x, out) in x.chunks_exact(k).zip(out) {
        for (w, out) in w.chunks_exact(k).zip(out) {
            let mut acc = [0f32; LANES];
            let (xs, ws) = (x.chunks_exact(LANES), w.chunks_exact(LANES));
            let tail: f32 = xs
                .remainder()
                .iter()
                .zip(ws.remainder())
                .map(|(a, b)| a * b)
                .sum();
            for (x, w) in xs.zip(ws) {
                for i in 0..LANES {
                    acc[i] += x[i] * w[i];
                }
            }
            *out = acc.iter().sum::<f32>() + tail;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::OUTPUTS;
    use std::arch::x86_64::*;

    fn tails<const R: usize>(
        k: usize,
        from: usize,
        w: &[f32],
        x: &[f32],
        out: &mut [[f32; OUTPUTS]],
    ) {
        for r in 0..R {
            for c in 0..OUTPUTS {
                for i in from..k {
                    out[r][c] += x[r * k + i] * w[c * k + i];
                }
            }
        }
    }

    /// # Safety
    /// `w`는 `4k`개, `x`는 `R * k`개 이상이고 `out`은 `R`행 이상이어야 한다.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn avx512<const R: usize>(
        k: usize,
        w: &[f32],
        x: &[f32],
        out: &mut [[f32; OUTPUTS]],
    ) {
        let end = k / 16 * 16;
        let mut acc = [[_mm512_setzero_ps(); OUTPUTS]; R];
        let mut i = 0;
        while i < end {
            // SAFETY: i + 16 <= k이고 각 줄의 길이는 k다.
            unsafe {
                let ws: [__m512; OUTPUTS] =
                    std::array::from_fn(|c| _mm512_loadu_ps(w.as_ptr().add(c * k + i)));
                for r in 0..R {
                    let x = _mm512_loadu_ps(x.as_ptr().add(r * k + i));
                    for c in 0..OUTPUTS {
                        acc[r][c] = _mm512_fmadd_ps(x, ws[c], acc[r][c]);
                    }
                }
            }
            i += 16;
        }
        for r in 0..R {
            for c in 0..OUTPUTS {
                out[r][c] = _mm512_reduce_add_ps(acc[r][c]);
            }
        }
        tails::<R>(k, end, w, x, out);
    }

    /// # Safety
    /// [`avx512`]와 같다.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn avx2<const R: usize>(k: usize, w: &[f32], x: &[f32], out: &mut [[f32; OUTPUTS]]) {
        let end = k / 8 * 8;
        let mut acc = [[_mm256_setzero_ps(); OUTPUTS]; R];
        let mut i = 0;
        while i < end {
            // SAFETY: i + 8 <= k이고 각 줄의 길이는 k다.
            unsafe {
                for r in 0..R {
                    let x = _mm256_loadu_ps(x.as_ptr().add(r * k + i));
                    for c in 0..OUTPUTS {
                        let w = _mm256_loadu_ps(w.as_ptr().add(c * k + i));
                        acc[r][c] = _mm256_fmadd_ps(x, w, acc[r][c]);
                    }
                }
            }
            i += 8;
        }
        for r in 0..R {
            for c in 0..OUTPUTS {
                let mut v = [0f32; 8];
                // SAFETY: 배열은 여덟 칸이다.
                unsafe { _mm256_storeu_ps(v.as_mut_ptr(), acc[r][c]) };
                out[r][c] = v.iter().sum();
            }
        }
        tails::<R>(k, end, w, x, out);
    }
}
