//! 8비트 정수 행렬 곱.
//!
//! 가중치는 출력 16개씩 엇갈려 담는다. 벡터 하나에 출력 16개의 연속한 계수 네 개가 들어가므로
//! 입력 네 개를 모든 칸에 복제해 한 번에 곱한다. 입력은 256개마다 배율 하나를 갖는 8비트 값이다.

use super::Columns;
use crate::weight::{BLOCK, Format, Weight, half, q4k_scale_min, q6k_values};
use rayon::prelude::*;

/// 한 묶음의 출력 수.
const LANES: usize = 16;
/// 함께 계산하는 입력 행 수.
const ROWS: usize = 6;
/// 한 작업이 맡는 묶음 수.
const TASK: usize = 4;

/// Q4_K 블록 16개(출력 16개, 입력 256개).
#[repr(C, align(64))]
#[derive(Clone)]
struct Nibbles {
    /// `[64원소 묶음 4][단계 8][출력 16][바이트 4]`. 아래 4비트가 앞쪽 32개, 위 4비트가 뒤쪽 32개다.
    q: [u8; 2048],
    scale: [[u8; LANES]; 8],
    min: [[u8; LANES]; 8],
    d: [f32; LANES],
    dmin: [f32; LANES],
}

/// Q6_K 블록 16개. 값은 0에서 63까지이고 실제 값보다 32 크다.
#[repr(C, align(64))]
#[derive(Clone)]
struct Bytes {
    /// `[단계 64][출력 16][바이트 4]`.
    q: [u8; 4096],
    scale: [[i8; LANES]; 16],
    d: [f32; LANES],
}

enum Blocks {
    Nibbles(Vec<Nibbles>),
    Bytes(Vec<Bytes>),
}

pub struct Packed {
    pub inputs: usize,
    outputs: usize,
    blocks: Blocks,
}

/// 8비트로 줄인 입력.
#[derive(Default)]
pub struct Activations {
    q: Vec<i8>,
    /// 블록마다 배율 하나.
    scale: Vec<f32>,
    /// 16개씩 더한 값에 배율을 곱한 것. 블록마다 16개다.
    sums: Vec<f32>,
}

impl Activations {
    pub fn quantize(&mut self, x: &[f32], width: usize) {
        let blocks = x.len() / BLOCK;
        // 이전 내용은 모두 덮어쓰므로 길이만 맞춘다.
        self.q.resize(x.len(), 0);
        self.scale.resize(blocks, 0.0);
        self.sums.resize(blocks * 16, 0.0);
        let per_row = width / BLOCK;
        self.q
            .par_chunks_mut(width)
            .zip(self.scale.par_chunks_mut(per_row))
            .zip(self.sums.par_chunks_mut(per_row * 16))
            .zip(x.par_chunks(width))
            .for_each(|(((q, scale), sums), x)| quantize_row(x, q, scale, sums));
    }
}

super::simd::dispatch!(fn quantize_row(x: &[f32], q: &mut [i8], scale: &mut [f32], sums: &mut [f32]) = quantize_row_body);
#[inline(always)]
fn quantize_row_body(x: &[f32], q: &mut [i8], scale: &mut [f32], sums: &mut [f32]) {
    const ROUND: f32 = 12_582_912.0;
    for (((x, q), scale), sums) in x
        .chunks_exact(BLOCK)
        .zip(q.chunks_exact_mut(BLOCK))
        .zip(scale)
        .zip(sums.chunks_exact_mut(16))
    {
        let mut max = [0f32; 16];
        for x in x.chunks_exact(16) {
            for (m, x) in max.iter_mut().zip(x) {
                *m = if x.abs() > *m { x.abs() } else { *m };
            }
        }
        let max = max.iter().fold(0f32, |a, &b| a.max(b));
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        *scale = max / 127.0;
        for (q, x) in q.iter_mut().zip(x) {
            // 이 상수를 더하면 반올림한 정수가 가수 아래쪽에 남는다.
            *q = (x * inverse + ROUND).to_bits() as i8;
        }
        for (s, q) in sums.iter_mut().zip(q.chunks_exact(16)) {
            *s = *scale * q.iter().map(|&v| i32::from(v)).sum::<i32>() as f32;
        }
        // 유한하지 않은 입력은 정수로 나타낼 수 없다. 배율로 흘려보내 결과가 NaN이 되게 한다.
        if !max.is_finite() || x.iter().any(|v| v.is_nan()) {
            *scale = f32::NAN;
        }
    }
}

impl Packed {
    /// 출력 수가 16의 배수가 아니면 나머지 칸은 0으로 채운다.
    pub fn new(w: &Weight) -> Self {
        let per_row = w.inputs / BLOCK;
        let groups = w.outputs.div_ceil(LANES);
        let raw = |group: usize, block: usize, lane: usize, len: usize| {
            let output = group * LANES + lane;
            (output < w.outputs).then(|| &w.row(output)[block * len..][..len])
        };
        let at = |i: usize| (i / per_row, i % per_row);
        let total = groups * per_row;
        let blocks = match w.format {
            Format::Q4K => Blocks::Nibbles(
                (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let (g, b) = at(i);
                        pack_nibbles(|lane| raw(g, b, lane, 144))
                    })
                    .collect(),
            ),
            Format::Q6K => Blocks::Bytes(
                (0..total)
                    .into_par_iter()
                    .map(|i| {
                        let (g, b) = at(i);
                        pack_bytes(|lane| raw(g, b, lane, 210))
                    })
                    .collect(),
            ),
            Format::F32 => unreachable!("f32 weights use the exact kernel"),
        };
        Self {
            inputs: w.inputs,
            outputs: w.outputs,
            blocks,
        }
    }

    pub fn matmul(&self, x: &Activations, out: &mut [f32]) {
        let rows = x.q.len() / self.inputs;
        let per_row = self.inputs / BLOCK;
        let columns = Columns::new(out, self.outputs);
        let groups = self.outputs.div_ceil(LANES);
        (0..groups.div_ceil(TASK)).into_par_iter().for_each(|task| {
            for g in task * TASK..((task + 1) * TASK).min(groups) {
                let count = LANES.min(self.outputs - g * LANES);
                let mut r = 0;
                while r < rows {
                    let n = if r + ROWS <= rows { ROWS } else { 1 };
                    let part = Rows {
                        q: &x.q[r * self.inputs..][..n * self.inputs],
                        scale: &x.scale[r * per_row..][..n * per_row],
                        sums: &x.sums[r * per_row * 16..][..n * per_row * 16],
                        blocks: per_row,
                    };
                    let mut acc = [[0f32; LANES]; ROWS];
                    match &self.blocks {
                        Blocks::Nibbles(b) => {
                            nibbles(&b[g * per_row..][..per_row], &part, n, &mut acc)
                        }
                        Blocks::Bytes(b) => bytes(&b[g * per_row..][..per_row], &part, n, &mut acc),
                    }
                    for (i, acc) in acc[..n].iter().enumerate() {
                        // SAFETY: 출력 묶음은 작업마다 다르다.
                        #[allow(unsafe_code)]
                        unsafe {
                            columns.write(r + i, g * LANES, &acc[..count]);
                        }
                    }
                    r += n;
                }
            }
        });
    }
}

fn pack_nibbles<'a>(raw: impl Fn(usize) -> Option<&'a [u8]>) -> Nibbles {
    let mut o = Nibbles {
        q: [0; 2048],
        scale: [[0; LANES]; 8],
        min: [[0; LANES]; 8],
        d: [0.0; LANES],
        dmin: [0.0; LANES],
    };
    for lane in 0..LANES {
        let Some(b) = raw(lane) else { continue };
        (o.d[lane], o.dmin[lane]) = (half(b, 0), half(b, 2));
        for j in 0..8 {
            (o.scale[j][lane], o.min[j][lane]) = q4k_scale_min(b, j);
        }
        for (step, four) in b[16..].chunks_exact(4).enumerate() {
            o.q[(step * LANES + lane) * 4..][..4].copy_from_slice(four);
        }
    }
    o
}

fn pack_bytes<'a>(raw: impl Fn(usize) -> Option<&'a [u8]>) -> Bytes {
    let mut o = Bytes {
        q: [0; 4096],
        scale: [[0; LANES]; 16],
        d: [0.0; LANES],
    };
    for lane in 0..LANES {
        let Some(b) = raw(lane) else { continue };
        o.d[lane] = half(b, 208);
        for j in 0..16 {
            o.scale[j][lane] = b[192 + j] as i8;
        }
        let mut q = [0u8; BLOCK];
        q6k_values(b, &mut q);
        for (step, four) in q.chunks_exact(4).enumerate() {
            o.q[(step * LANES + lane) * 4..][..4].copy_from_slice(four);
        }
    }
    o
}

/// 함께 계산하는 행들의 입력.
struct Rows<'a> {
    q: &'a [i8],
    scale: &'a [f32],
    sums: &'a [f32],
    blocks: usize,
}

impl Rows<'_> {
    /// 입력 네 개를 32비트 하나로 읽는다.
    #[inline(always)]
    fn four(&self, row: usize, block: usize, at: usize) -> i32 {
        let i = (row * self.blocks + block) * BLOCK + at;
        let q = &self.q[i..i + 4];
        i32::from_le_bytes([q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8])
    }
}

type Acc = [[f32; LANES]; ROWS];

/// 벡터 명령에 맞는 커널을 고른다.
macro_rules! select {
    ($name:ident, $block:ty) => {
        #[allow(unsafe_code)]
        fn $name(w: &[$block], x: &Rows, n: usize, out: &mut Acc) {
            debug_assert!(w.len() == x.blocks && n <= ROWS);
            #[cfg(target_arch = "x86_64")]
            match super::simd::level() {
                // SAFETY: 명령 지원을 확인했다.
                super::simd::Level::Avx512 if n == ROWS => {
                    return unsafe { avx512::$name::<ROWS>(w, x, out) }
                }
                // SAFETY: 위와 같다.
                super::simd::Level::Avx512 => return unsafe { avx512::$name::<1>(w, x, out) },
                // SAFETY: 위와 같다.
                super::simd::Level::Avx2 if n == ROWS => {
                    return unsafe { avx2::$name::<ROWS>(w, x, out) }
                }
                // SAFETY: 위와 같다.
                super::simd::Level::Avx2 => return unsafe { avx2::$name::<1>(w, x, out) },
                super::simd::Level::Portable => {}
            }
            portable::$name(w, x, n, out)
        }
    };
}
select!(nibbles, Nibbles);
select!(bytes, Bytes);

mod portable {
    use super::*;

    #[inline(always)]
    fn add_step(sum: &mut [i32; LANES], w: impl Fn(usize) -> u8, x: i32) {
        let x = x.to_le_bytes().map(|b| i32::from(b as i8));
        for (lane, sum) in sum.iter_mut().enumerate() {
            for (i, x) in x.iter().enumerate() {
                *sum += i32::from(w(lane * 4 + i)) * x;
            }
        }
    }

    pub fn nibbles(w: &[Nibbles], x: &Rows, n: usize, out: &mut Acc) {
        for (r, out) in out[..n].iter_mut().enumerate() {
            for (b, w) in w.iter().enumerate() {
                let mut total = [0i32; LANES];
                let mut min = [0f32; LANES];
                let sums = &x.sums[(r * x.blocks + b) * 16..][..16];
                for j in 0..8 {
                    let mut sum = [0i32; LANES];
                    for step in 0..8 {
                        let q = &w.q[(j / 2 * 8 + step) * 64..][..64];
                        add_step(
                            &mut sum,
                            |i| (q[i] >> (j % 2 * 4)) & 15,
                            x.four(r, b, j * 32 + step * 4),
                        );
                    }
                    for l in 0..LANES {
                        total[l] += sum[l] * i32::from(w.scale[j][l]);
                        min[l] += (sums[2 * j] + sums[2 * j + 1]) * f32::from(w.min[j][l]);
                    }
                }
                let scale = x.scale[r * x.blocks + b];
                for l in 0..LANES {
                    out[l] += scale * w.d[l] * total[l] as f32 - w.dmin[l] * min[l];
                }
            }
        }
    }

    pub fn bytes(w: &[Bytes], x: &Rows, n: usize, out: &mut Acc) {
        for (r, out) in out[..n].iter_mut().enumerate() {
            for (b, w) in w.iter().enumerate() {
                let mut total = [0i32; LANES];
                let mut bias = [0f32; LANES];
                let sums = &x.sums[(r * x.blocks + b) * 16..][..16];
                for j in 0..16 {
                    let mut sum = [0i32; LANES];
                    for step in 0..4 {
                        let q = &w.q[(j * 4 + step) * 64..][..64];
                        add_step(&mut sum, |i| q[i], x.four(r, b, j * 16 + step * 4));
                    }
                    for l in 0..LANES {
                        total[l] += sum[l] * i32::from(w.scale[j][l]);
                        bias[l] += sums[j] * f32::from(w.scale[j][l]);
                    }
                }
                let scale = x.scale[r * x.blocks + b];
                for l in 0..LANES {
                    out[l] += w.d[l] * (scale * total[l] as f32 - 32.0 * bias[l]);
                }
            }
        }
    }
}

/// AVX2와 AVX-512는 벡터 폭만 다르다. `$parts`는 출력 16개를 몇 조각으로 나누는지다.
#[cfg(target_arch = "x86_64")]
macro_rules! x86_kernels {
    ($module:ident, $features:literal, $parts:literal, $int:ty, $float:ty,
     zero=$zero:ident, zerof=$zerof:ident, set32=$set32:ident, set8=$set8:ident, setf=$setf:ident,
     load=$load:ident, loadf=$loadf:ident, storef=$storef:ident, and=$and:ident, shr=$shr:ident,
     maddubs=$maddubs:ident, madd=$madd:ident, add16=$add16:ident, add32=$add32:ident,
     widen_u8=$wu8:ident, widen_i8=$wi8:ident, dup=$dup:ident, cvt=$cvt:ident,
     mul=$mul:ident, fmadd=$fmadd:ident, fnmadd=$fnmadd:ident) => {
        #[allow(unsafe_code)]
        mod $module {
            use super::*;
            use std::arch::x86_64::*;

            const WIDTH: usize = LANES / $parts;

            /// 32비트 칸마다 16비트 값 두 개를 같은 배율로 채운다.
            #[target_feature(enable = $features)]
            fn pairs(v: $int) -> $int {
                $dup::<0b10_10_00_00>(v)
            }

            /// # Safety
            /// 이 모듈의 벡터 명령을 지원하는 CPU에서만 부른다. `R`행의 입력이 있어야 한다.
            #[target_feature(enable = $features)]
            pub unsafe fn nibbles<const R: usize>(w: &[Nibbles], x: &Rows, out: &mut Acc) {
                let mask = $set8(15);
                for part in 0..$parts {
                    let lane = part * WIDTH;
                    let mut acc = [$zerof(); R];
                    for (b, w) in w.iter().enumerate() {
                        let mut total = [$zero(); R];
                        for pair in 0..4 {
                            // 단계 여덟을 더해도 15 * 127 * 2 * 8 = 30,480이라 16비트에 들어간다.
                            let mut lo = [$zero(); R];
                            let mut hi = [$zero(); R];
                            for step in 0..8 {
                                let at = (pair * 8 + step) * 64 + lane * 4;
                                // SAFETY: at + 벡터 폭은 2,048을 넘지 않는다.
                                let q = unsafe { $load(w.q.as_ptr().add(at).cast()) };
                                let (ql, qh) = ($and(q, mask), $and($shr::<4>(q), mask));
                                for r in 0..R {
                                    let xl = $set32(x.four(r, b, pair * 64 + step * 4));
                                    let xh = $set32(x.four(r, b, pair * 64 + 32 + step * 4));
                                    lo[r] = $add16(lo[r], $maddubs(ql, xl));
                                    hi[r] = $add16(hi[r], $maddubs(qh, xh));
                                }
                            }
                            // SAFETY: 배율 배열은 16칸이고 lane + WIDTH <= 16이다.
                            let (sl, sh) = unsafe {
                                (
                                    pairs($wu8(w.scale[pair * 2].as_ptr().add(lane))),
                                    pairs($wu8(w.scale[pair * 2 + 1].as_ptr().add(lane))),
                                )
                            };
                            for r in 0..R {
                                let s = $add32($madd(lo[r], sl), $madd(hi[r], sh));
                                total[r] = $add32(total[r], s);
                            }
                        }
                        // SAFETY: 위와 같다.
                        let (d, dmin) = unsafe {
                            (
                                $loadf(w.d.as_ptr().add(lane)),
                                $loadf(w.dmin.as_ptr().add(lane)),
                            )
                        };
                        for r in 0..R {
                            let s = $mul(d, $setf(x.scale[r * x.blocks + b]));
                            acc[r] = $fmadd($cvt(total[r]), s, acc[r]);
                        }
                        for j in 0..8 {
                            // SAFETY: 위와 같다.
                            let m = $mul(dmin, $cvt(unsafe { $wu8(w.min[j].as_ptr().add(lane)) }));
                            for r in 0..R {
                                let sums = &x.sums[(r * x.blocks + b) * 16 + 2 * j..][..2];
                                acc[r] = $fnmadd(m, $setf(sums[0] + sums[1]), acc[r]);
                            }
                        }
                    }
                    for r in 0..R {
                        // SAFETY: out[r]은 16칸이다.
                        unsafe { $storef(out[r].as_mut_ptr().add(lane), acc[r]) };
                    }
                }
            }

            /// # Safety
            /// [`nibbles`]와 같다.
            #[target_feature(enable = $features)]
            pub unsafe fn bytes<const R: usize>(w: &[Bytes], x: &Rows, out: &mut Acc) {
                for part in 0..$parts {
                    let lane = part * WIDTH;
                    let mut acc = [$zerof(); R];
                    for (b, w) in w.iter().enumerate() {
                        let mut total = [$zero(); R];
                        // SAFETY: d는 16칸이다.
                        let d = unsafe { $loadf(w.d.as_ptr().add(lane)) };
                        for j in 0..16 {
                            // SAFETY: 배율 배열은 16칸이다.
                            let scale = unsafe { $wi8(w.scale[j].as_ptr().cast::<u8>().add(lane)) };
                            let wide = pairs(scale);
                            // 63 * 127 * 2 * 2 = 32,004라 두 단계까지만 16비트로 더한다.
                            for half in 0..2 {
                                let mut sum = [$zero(); R];
                                for step in 0..2 {
                                    let step = j * 4 + half * 2 + step;
                                    // SAFETY: step * 64 + 64 <= 4,096이다.
                                    let q = unsafe {
                                        $load(w.q.as_ptr().add(step * 64 + lane * 4).cast())
                                    };
                                    for r in 0..R {
                                        sum[r] = $add16(
                                            sum[r],
                                            $maddubs(q, $set32(x.four(r, b, step * 4))),
                                        );
                                    }
                                }
                                for r in 0..R {
                                    total[r] = $add32(total[r], $madd(sum[r], wide));
                                }
                            }
                            let bias = $mul($mul(d, $setf(32.0)), $cvt(scale));
                            for r in 0..R {
                                let s = x.sums[(r * x.blocks + b) * 16 + j];
                                acc[r] = $fnmadd(bias, $setf(s), acc[r]);
                            }
                        }
                        for r in 0..R {
                            let s = $mul(d, $setf(x.scale[r * x.blocks + b]));
                            acc[r] = $fmadd($cvt(total[r]), s, acc[r]);
                        }
                    }
                    for r in 0..R {
                        // SAFETY: out[r]은 16칸이다.
                        unsafe { $storef(out[r].as_mut_ptr().add(lane), acc[r]) };
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod widen {
    use std::arch::x86_64::*;

    /// 포인터부터 바이트를 읽어 32비트 칸으로 넓힌다.
    ///
    /// # Safety
    /// 512비트 판은 16바이트, 256비트 판은 8바이트를 읽을 수 있어야 한다.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn u8_512(p: *const u8) -> __m512i {
        // SAFETY: 호출자가 16바이트를 보장한다.
        _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(p.cast()) })
    }
    /// # Safety
    /// [`u8_512`]와 같다.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn i8_512(p: *const u8) -> __m512i {
        // SAFETY: 호출자가 16바이트를 보장한다.
        _mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(p.cast()) })
    }
    /// # Safety
    /// [`u8_512`]와 같다.
    #[target_feature(enable = "avx2")]
    pub unsafe fn u8_256(p: *const u8) -> __m256i {
        // SAFETY: 호출자가 8바이트를 보장한다.
        _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(p.cast()) })
    }
    /// # Safety
    /// [`u8_512`]와 같다.
    #[target_feature(enable = "avx2")]
    pub unsafe fn i8_256(p: *const u8) -> __m256i {
        // SAFETY: 호출자가 8바이트를 보장한다.
        _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(p.cast()) })
    }

    /// 32비트 칸의 아래 16비트를 위 16비트에도 복사한다.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn dup_512<const _I: i32>(v: __m512i) -> __m512i {
        _mm512_shufflehi_epi16::<0b10_10_00_00>(_mm512_shufflelo_epi16::<0b10_10_00_00>(v))
    }
    #[target_feature(enable = "avx2")]
    pub fn dup_256<const _I: i32>(v: __m256i) -> __m256i {
        _mm256_shufflehi_epi16::<0b10_10_00_00>(_mm256_shufflelo_epi16::<0b10_10_00_00>(v))
    }
}

#[cfg(target_arch = "x86_64")]
use widen::{dup_256, dup_512, i8_256, i8_512, u8_256, u8_512};

#[cfg(target_arch = "x86_64")]
x86_kernels!(
    avx512,
    "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma",
    1,
    __m512i,
    __m512,
    zero = _mm512_setzero_si512,
    zerof = _mm512_setzero_ps,
    set32 = _mm512_set1_epi32,
    set8 = _mm512_set1_epi8,
    setf = _mm512_set1_ps,
    load = _mm512_loadu_si512,
    loadf = _mm512_loadu_ps,
    storef = _mm512_storeu_ps,
    and = _mm512_and_si512,
    shr = _mm512_srli_epi16,
    maddubs = _mm512_maddubs_epi16,
    madd = _mm512_madd_epi16,
    add16 = _mm512_add_epi16,
    add32 = _mm512_add_epi32,
    widen_u8 = u8_512,
    widen_i8 = i8_512,
    dup = dup_512,
    cvt = _mm512_cvtepi32_ps,
    mul = _mm512_mul_ps,
    fmadd = _mm512_fmadd_ps,
    fnmadd = _mm512_fnmadd_ps
);

#[cfg(target_arch = "x86_64")]
x86_kernels!(
    avx2,
    "avx2,fma",
    2,
    __m256i,
    __m256,
    zero = _mm256_setzero_si256,
    zerof = _mm256_setzero_ps,
    set32 = _mm256_set1_epi32,
    set8 = _mm256_set1_epi8,
    setf = _mm256_set1_ps,
    load = _mm256_loadu_si256,
    loadf = _mm256_loadu_ps,
    storef = _mm256_storeu_ps,
    and = _mm256_and_si256,
    shr = _mm256_srli_epi16,
    maddubs = _mm256_maddubs_epi16,
    madd = _mm256_madd_epi16,
    add16 = _mm256_add_epi16,
    add32 = _mm256_add_epi32,
    widen_u8 = u8_256,
    widen_i8 = i8_256,
    dup = dup_256,
    cvt = _mm256_cvtepi32_ps,
    mul = _mm256_mul_ps,
    fmadd = _mm256_fmadd_ps,
    fnmadd = _mm256_fnmadd_ps
);

#[cfg(test)]
mod tests {
    use super::*;

    /// 세 구현이 같은 정수 합을 내는지 본다.
    #[test]
    fn vector_kernels_agree_with_portable_code() {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        for format in [Format::Q4K, Format::Q6K] {
            let (inputs, outputs) = (512, 19);
            let mut data: Vec<u8> = (0..format.row_bytes(inputs) * outputs)
                .map(|_| next())
                .collect();
            let (len, at) = if format == Format::Q4K {
                (144, 0)
            } else {
                (210, 208)
            };
            for b in data.chunks_exact_mut(len) {
                b[at..at + 2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                if format == Format::Q4K {
                    b[2..4].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
                }
            }
            let w = Packed::new(&Weight::new(format, inputs, outputs, data).unwrap());
            // 최댓값을 채워 16비트 누산의 상한도 지난다.
            let x: Vec<f32> = (0..ROWS * inputs)
                .map(|i| {
                    if i < inputs {
                        1.0
                    } else {
                        f32::from(next()) - 128.0
                    }
                })
                .collect();
            let mut acts = Activations::default();
            acts.quantize(&x, inputs);
            let rows = Rows {
                q: &acts.q,
                scale: &acts.scale,
                sums: &acts.sums,
                blocks: 2,
            };
            for g in 0..2 {
                let (mut fast, mut slow) = ([[0f32; LANES]; ROWS], [[0f32; LANES]; ROWS]);
                match &w.blocks {
                    Blocks::Nibbles(b) => {
                        nibbles(&b[g * 2..][..2], &rows, ROWS, &mut fast);
                        portable::nibbles(&b[g * 2..][..2], &rows, ROWS, &mut slow);
                    }
                    Blocks::Bytes(b) => {
                        bytes(&b[g * 2..][..2], &rows, ROWS, &mut fast);
                        portable::bytes(&b[g * 2..][..2], &rows, ROWS, &mut slow);
                    }
                }
                let size = slow.iter().flatten().fold(0f32, |a, b| a.max(b.abs()));
                for (a, b) in fast.iter().flatten().zip(slow.iter().flatten()) {
                    assert!((a - b).abs() <= 1e-5 * size, "{format:?}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn non_finite_inputs_stay_visible() {
        let mut data = vec![0x11u8; 144];
        data[..4].copy_from_slice(&[0, 0x3c, 0, 0]);
        let w = Packed::new(&Weight::new(Format::Q4K, 256, 1, data).unwrap());
        for bad in [f32::NAN, f32::INFINITY] {
            let mut x = vec![1.0; 256];
            x[100] = bad;
            let mut acts = Activations::default();
            acts.quantize(&x, 256);
            let mut out = [0.0];
            w.matmul(&acts, &mut out);
            assert!(!out[0].is_finite());
        }
    }
}
