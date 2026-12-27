use crate::error::{Error, Result};
use half::f16;
use std::sync::Arc;

/// 양자화 블록 하나에 든 원소 수.
pub(crate) const BLOCK: usize = 256;

/// 가중치 저장 형식. `Q4K`와 `Q6K`의 바이트 배치는 GGUF 파일과 같다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    F32,
    /// 256개당 144바이트.
    Q4K,
    /// 256개당 210바이트.
    Q6K,
}

impl Format {
    pub(crate) fn row_bytes(self, inputs: usize) -> usize {
        match self {
            Format::F32 => inputs * 4,
            Format::Q4K => inputs / BLOCK * 144,
            Format::Q6K => inputs / BLOCK * 210,
        }
    }
}

/// 행렬 곱의 가중치. 출력 하나를 만드는 `inputs`개 계수가 연속으로 놓인다.
///
/// 복제해도 바이트는 공유한다. 컴파일이 끝나면 엔진이 장치별 사본을 가지므로 원본은 버려도 된다.
#[derive(Debug, Clone)]
pub struct Weight {
    pub(crate) format: Format,
    pub(crate) inputs: usize,
    pub(crate) outputs: usize,
    pub(crate) data: Arc<[u8]>,
}

impl Weight {
    /// 형식에 맞는 바이트로 가중치를 만든다.
    pub fn new(
        format: Format,
        inputs: usize,
        outputs: usize,
        data: impl Into<Arc<[u8]>>,
    ) -> Result<Self> {
        let data = data.into();
        if inputs == 0 || outputs == 0 {
            return Err(Error::Shape("weight dimensions must be positive".into()));
        }
        if format != Format::F32 && !inputs.is_multiple_of(BLOCK) {
            return Err(Error::Shape(format!(
                "{format:?} needs inputs in multiples of {BLOCK}, got {inputs}"
            )));
        }
        let expected = format.row_bytes(inputs).checked_mul(outputs);
        if expected != Some(data.len()) {
            return Err(Error::Shape(format!(
                "{format:?} {inputs}x{outputs} needs {expected:?} bytes, got {}",
                data.len()
            )));
        }
        Ok(Self {
            format,
            inputs,
            outputs,
            data,
        })
    }

    pub fn from_f32(inputs: usize, outputs: usize, values: &[f32]) -> Result<Self> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new(Format::F32, inputs, outputs, bytes)
    }

    pub fn format(&self) -> Format {
        self.format
    }
    pub fn inputs(&self) -> usize {
        self.inputs
    }
    pub fn outputs(&self) -> usize {
        self.outputs
    }
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    pub(crate) fn row(&self, output: usize) -> &[u8] {
        let len = self.format.row_bytes(self.inputs);
        &self.data[output * len..][..len]
    }

    /// 출력 하나의 계수를 FP32로 푼다.
    pub fn dequantize_row(&self, output: usize, into: &mut [f32]) -> Result<()> {
        if output >= self.outputs || into.len() != self.inputs {
            return Err(Error::Shape("dequantize_row target does not fit".into()));
        }
        decode(self.format, self.row(output), into);
        Ok(())
    }
}

/// 연속한 블록을 FP32로 푼다. 호출하는 쪽의 벡터 명령으로 컴파일되도록 항상 인라인한다.
#[inline(always)]
pub(crate) fn decode(format: Format, bytes: &[u8], out: &mut [f32]) {
    match format {
        Format::F32 => {
            for (b, o) in bytes.chunks_exact(4).zip(out) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Format::Q4K => {
            for (b, o) in bytes.chunks_exact(144).zip(out.chunks_exact_mut(BLOCK)) {
                let (d, dm) = (half(b, 0), half(b, 2));
                for (j, o) in o.chunks_exact_mut(32).enumerate() {
                    let (scale, min) = q4k_scale_min(b, j);
                    let (scale, min) = (d * scale as f32, dm * min as f32);
                    let q = &b[16 + j / 2 * 32..][..32];
                    let shift = (j % 2 * 4) as u32;
                    for (o, &q) in o.iter_mut().zip(q) {
                        *o = scale * ((q >> shift) & 15) as i32 as f32 - min;
                    }
                }
            }
        }
        Format::Q6K => {
            for (b, o) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(BLOCK)) {
                let d = half(b, 208);
                let mut q = [0u8; BLOCK];
                q6k_values(b, &mut q);
                for (j, (o, q)) in o.chunks_exact_mut(16).zip(q.chunks_exact(16)).enumerate() {
                    let scale = d * (b[192 + j] as i8) as f32;
                    for (o, &q) in o.iter_mut().zip(q) {
                        *o = scale * (q as i32 - 32) as f32;
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn half(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32_const()
}

/// 32원소 묶음 `j`의 6비트 배율과 최솟값.
#[inline(always)]
pub(crate) fn q4k_scale_min(block: &[u8], j: usize) -> (u8, u8) {
    let s = &block[4..16];
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

/// 6비트 값을 0에서 63까지의 바이트로 푼다. 실제 값은 여기서 32를 뺀 것이다.
#[inline(always)]
pub(crate) fn q6k_values(block: &[u8], out: &mut [u8; BLOCK]) {
    for h in 0..2 {
        let (lo, hi) = (&block[h * 64..][..64], &block[128 + h * 32..][..32]);
        for i in 0..32 {
            let o = h * 128 + i;
            out[o] = (lo[i] & 15) | ((hi[i] & 3) << 4);
            out[o + 32] = (lo[i + 32] & 15) | (((hi[i] >> 2) & 3) << 4);
            out[o + 64] = (lo[i] >> 4) | (((hi[i] >> 4) & 3) << 4);
            out[o + 96] = (lo[i + 32] >> 4) | ((hi[i] >> 6) << 4);
        }
    }
}
