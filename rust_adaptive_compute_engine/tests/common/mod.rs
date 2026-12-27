#![allow(dead_code)]
use rust_adaptive_compute_engine::*;

/// 실행마다 같은 난수.
pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    pub fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u32 << 23) as f32 - 1.0
    }
    pub fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }

    /// 모든 비트가 무작위인 가중치. 블록 배율만 크기를 맞춘다.
    pub fn weight(&mut self, format: Format, inputs: usize, outputs: usize) -> Known {
        let (block, scales): (usize, &[usize]) = match format {
            Format::Q4K => (144, &[0, 2]),
            Format::Q6K => (210, &[208]),
            _ => (4, &[]),
        };
        let blocks = if format == Format::F32 {
            inputs
        } else {
            inputs / 256
        } * outputs;
        let mut data = Vec::with_capacity(blocks * block);
        for _ in 0..blocks {
            if format == Format::F32 {
                data.extend(self.unit().to_le_bytes());
                continue;
            }
            let start = data.len();
            data.extend((0..block).map(|_| (self.next() >> 8) as u8));
            for &at in scales {
                // 1/1024에서 2/1024 사이의 반정밀도 값.
                data[start + at] = self.next() as u8;
                data[start + at + 1] = 0x14 | (self.next() as u8 & 3);
            }
        }
        let rows = data
            .chunks_exact(data.len() / outputs)
            .map(|row| (0..inputs).map(|i| coefficient(format, row, i)).collect())
            .collect();
        Known {
            weight: Weight::new(format, inputs, outputs, data).unwrap(),
            rows,
        }
    }
}

/// GGUF 블록을 원소 하나씩 푼다. 엔진의 해독 코드가 틀려도 드러나도록 따로 적었다.
fn coefficient(format: Format, row: &[u8], i: usize) -> f64 {
    let half = |b: &[u8]| {
        let bits = u16::from_le_bytes([b[0], b[1]]);
        // 시험 가중치의 배율은 양의 정규수다.
        (1.0 + f64::from(bits & 1023) / 1024.0) * 2f64.powi(i32::from(bits >> 10) - 15)
    };
    match format {
        Format::Q4K => {
            let (b, i) = (&row[i / 256 * 144..][..144], i % 256);
            let (group, j) = (i / 64, i / 32);
            let byte = b[16 + group * 32 + i % 32];
            let q = if i % 64 < 32 { byte & 15 } else { byte >> 4 };
            let packed = u128::from_le_bytes(b[..16].try_into().unwrap()) >> 32;
            // 여섯 비트 값 16개: 앞 넷은 바이트 아래쪽에, 뒤 넷은 세 조각으로 나뉘어 있다.
            let at = |k: usize| (packed >> (8 * k)) as u8;
            let (scale, min) = if j < 4 {
                (at(j) % 64, at(j + 4) % 64)
            } else {
                (
                    at(j + 4) % 16 + at(j - 4) / 64 * 16,
                    at(j + 4) / 16 + at(j) / 64 * 16,
                )
            };
            half(b) * f64::from(scale) * f64::from(q) - half(&b[2..]) * f64::from(min)
        }
        Format::Q6K => {
            let (b, i) = (&row[i / 256 * 210..][..210], i % 256);
            let (part, quarter, k) = (i / 128, i % 128 / 32, i % 32);
            let low = b[part * 64 + quarter % 2 * 32 + k];
            let low = if quarter < 2 { low % 16 } else { low / 16 };
            let high = b[128 + part * 32 + k] >> (2 * quarter) & 3;
            half(&b[208..]) * f64::from(b[192 + i / 16] as i8) * (f64::from(low + high * 16) - 32.0)
        }
        _ => f32::from_le_bytes(row[i * 4..][..4].try_into().unwrap()).into(),
    }
}

/// 배정밀도로 계산한 정답과 함께 쓰는 가중치.
pub struct Known {
    pub weight: Weight,
    rows: Vec<Vec<f64>>,
}

impl Known {
    pub fn matmul(&self, x: &[f64]) -> Vec<f64> {
        x.chunks_exact(self.weight.inputs())
            .flat_map(|x| {
                self.rows
                    .iter()
                    .map(|w| x.iter().zip(w).map(|(a, b)| a * b).sum())
            })
            .collect()
    }
}

pub fn widen(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| v.into()).collect()
}

pub fn relative_error(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let error: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - b).powi(2))
        .sum();
    let size: f64 = want.iter().map(|b| b * b).sum();
    (error / size).sqrt()
}
