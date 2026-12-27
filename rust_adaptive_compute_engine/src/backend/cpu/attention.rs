//! 인과 어텐션.
//!
//! 점수를 모두 저장하지 않는다. 키를 덩어리 단위로 훑으며 지금까지의 최댓값을 기준으로 가중합을 쌓고, 더 큰 점수가
//! 나오면 쌓은 값을 그만큼 줄인다. 결과는 한 번에 계산한 소프트맥스와 같고, 메모리는 길이와 관계없다.

use super::elementwise::exp;
use super::exact;
use super::{Columns, simd::dispatch};
use crate::program::Attention;
use crate::sequence::{CHUNK, Memory};
use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use rayon::prelude::*;

/// 한 작업이 맡는 자리 수.
const BLOCK: usize = 32;

/// 회전 위치 부호. 두 장치가 이 값을 함께 쓴다. GPU의 삼각함수는 큰 각에서 정확도가 떨어진다.
pub(crate) struct Rotation {
    /// 원소 짝마다 한 자리에 돌리는 각.
    steps: Option<Vec<f64>>,
}

impl Rotation {
    pub fn new(base: Option<f32>, half: usize) -> Self {
        let steps = base.map(|base| {
            let step = |i| f64::from(base).powf(-(i as f64) / half as f64);
            (0..half).map(step).collect()
        });
        Self { steps }
    }

    pub fn at(&self, position: usize, cos: &mut [f32], sin: &mut [f32]) {
        let Some(steps) = &self.steps else {
            cos.fill(1.0);
            sin.fill(0.0);
            return;
        };
        for ((c, s), step) in cos.iter_mut().zip(sin).zip(steps) {
            let (y, x) = (position as f64 * step).sin_cos();
            (*c, *s) = (x as f32, y as f32);
        }
    }
}

dispatch!(fn rotate(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) = rotate_body);
#[inline(always)]
fn rotate_body(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let (a, b) = x.split_at(cos.len());
    let (oa, ob) = out.split_at_mut(cos.len());
    for i in 0..cos.len() {
        oa[i] = a[i] * cos[i] - b[i] * sin[i];
        ob[i] = b[i] * cos[i] + a[i] * sin[i];
    }
}

dispatch!(fn weigh(scores: &mut [f32], seen: usize, scale: f32, peak: &mut f32, total: &mut f32, keep: &mut f32) = weigh_body);
/// 점수 한 줄을 가중치로 바꾼다. `seen`번째부터는 아직 보이지 않는 자리다.
#[inline(always)]
fn weigh_body(
    scores: &mut [f32],
    seen: usize,
    scale: f32,
    peak: &mut f32,
    total: &mut f32,
    keep: &mut f32,
) {
    let (scores, hidden) = scores.split_at_mut(seen);
    hidden.fill(0.0);
    let mut tops = [f32::NEG_INFINITY; 16];
    for c in scores.chunks_mut(16) {
        for (t, s) in tops.iter_mut().zip(c) {
            *s *= scale;
            // NaN은 여기서 지나가고 아래 지수와 합에서 드러난다.
            *t = if *s > *t { *s } else { *t };
        }
    }
    let top = tops.iter().fold(*peak, |a, &b| if b > a { b } else { a });
    *keep = if peak.is_finite() {
        exp(*peak - top)
    } else {
        0.0
    };
    *peak = top;
    let mut sums = [0f32; 16];
    for c in scores.chunks_mut(16) {
        for (t, s) in sums.iter_mut().zip(c) {
            *s = if s.is_nan() { *s } else { exp(*s - top) };
            *t += *s;
        }
    }
    *total = *total * *keep + sums.iter().sum::<f32>();
}

fn widen(bits: &[u16], out: &mut [f32]) {
    bits.reinterpret_cast::<f16>()
        .convert_to_f32_slice(&mut out[..bits.len()]);
}

/// 새 행의 키와 값을 `memory`의 `first`번째 자리부터 쌓는다. `turns`는 [`run`]의 것과 같다.
fn append(turns: &[f32], k: &[f32], v: &[f32], first: usize, memory: &mut Memory) {
    let shape = memory.shape;
    let (heads, dim) = (shape.heads, shape.dim);
    let width = heads * dim;
    let rows = k.len() / width;
    let base = first / CHUNK * CHUNK;
    memory
        .writable(first, rows)
        .into_par_iter()
        .enumerate()
        .for_each(|(c, chunk)| {
            let start = (base + c * CHUNK).max(first);
            let end = (base + (c + 1) * CHUNK).min(first + rows);
            let mut turned = vec![0f32; dim];
            for position in start..end {
                let (row, slot) = (position - first, position % CHUNK);
                let (cos, sin) = turns[row * dim..][..dim].split_at(dim / 2);
                for h in 0..heads {
                    let at = row * width + h * dim;
                    rotate(&k[at..][..dim], cos, sin, &mut turned);
                    let keys = &mut chunk[shape.keys_at(h) + slot * dim..][..dim];
                    for (o, x) in keys.iter_mut().zip(&turned) {
                        *o = f16::from_f32(*x).to_bits();
                    }
                }
            }
            for h in 0..heads {
                let values = &mut chunk[shape.values_at(h)..][..CHUNK * dim];
                for (d, line) in values.chunks_exact_mut(CHUNK).enumerate() {
                    for position in start..end {
                        let x = v[(position - first) * width + h * dim + d];
                        line[position % CHUNK] = f16::from_f32(x).to_bits();
                    }
                }
            }
        });
}

/// `q`, `k`, `v`는 새 행들의 값이고 첫 행의 자리는 `first`다.
pub fn run(
    a: &Attention,
    [q, k, v]: [&[f32]; 3],
    first: usize,
    memory: &mut Memory,
    out: &mut [f32],
) {
    let dim = memory.shape.dim;
    let width = a.heads * dim;
    let rows = q.len() / width;
    // 행마다 코사인 절반과 사인 절반.
    let mut turns = vec![0f32; rows * dim];
    let rotation = Rotation::new(a.rotary_base, dim / 2);
    turns
        .par_chunks_mut(dim)
        .with_min_len(BLOCK)
        .enumerate()
        .for_each(|(row, turn)| {
            let (cos, sin) = turn.split_at_mut(dim / 2);
            rotation.at(first + row, cos, sin);
        });
    append(&turns, k, v, first, memory);
    let (shape, chunks) = (memory.shape, &memory.chunks);
    let group = a.heads / a.kv_heads;
    let scale = 1.0 / (dim as f32).sqrt();
    let blocks = rows.div_ceil(BLOCK);
    let columns = Columns::new(out, width);
    (0..a.kv_heads * blocks).into_par_iter().for_each_init(
        || {
            (
                vec![0f32; CHUNK * dim.next_multiple_of(exact::OUTPUTS)],
                vec![0f32; group * BLOCK * CHUNK],
            )
        },
        |(wide, scores), task| {
            // 뒤쪽 자리일수록 할 일이 많다. 큰 일부터 나눠 줘야 끝이 고르다.
            let (block, head) = (blocks - 1 - task / a.kv_heads, task % a.kv_heads);
            let start = block * BLOCK;
            let count = BLOCK.min(rows - start);
            let queries = group * count;
            let mut turned = vec![0f32; queries * dim];
            for i in 0..count {
                let (cos, sin) = turns[(start + i) * dim..][..dim].split_at(dim / 2);
                for g in 0..group {
                    let at = (start + i) * width + (head * group + g) * dim;
                    let to = (g * count + i) * dim;
                    rotate(&q[at..][..dim], cos, sin, &mut turned[to..][..dim]);
                }
            }
            let mut sum = vec![0f32; queries * dim];
            let mut peak = vec![f32::NEG_INFINITY; queries];
            let mut total = vec![0f32; queries];
            let mut keep = vec![0f32; queries];
            let visible = first + start + count;
            for (c, chunk) in chunks[..visible.div_ceil(CHUNK)].iter().enumerate() {
                let n = CHUNK.min(visible - c * CHUNK);
                let padded = n.next_multiple_of(exact::OUTPUTS);
                widen(&chunk[shape.keys_at(head)..][..padded * dim], wide);
                let scores = &mut scores[..queries * CHUNK];
                scores.fill(0.0);
                exact::products(dim, n, wide, &turned, scores, CHUNK);
                for (i, row) in scores.chunks_exact_mut(CHUNK).enumerate() {
                    let seen = (first + start + i % count + 1).saturating_sub(c * CHUNK);
                    let seen = seen.min(n);
                    weigh(row, seen, scale, &mut peak[i], &mut total[i], &mut keep[i]);
                }
                for (row, &keep) in sum.chunks_exact_mut(dim).zip(&keep) {
                    if keep != 1.0 {
                        row.iter_mut().for_each(|x| *x *= keep);
                    }
                }
                widen(&chunk[shape.values_at(head)..][..CHUNK * dim], wide);
                exact::products(CHUNK, dim, wide, scores, &mut sum, dim);
            }
            for (i, (row, total)) in sum.chunks_exact_mut(dim).zip(&total).enumerate() {
                row.iter_mut().for_each(|x| *x /= total);
                let (g, at) = (i / count, start + i % count);
                // SAFETY: 작업마다 머리나 행 구간이 다르다.
                #[allow(unsafe_code)]
                unsafe {
                    columns.write(at, (head * group + g) * dim, row);
                }
            }
        },
    );
}
