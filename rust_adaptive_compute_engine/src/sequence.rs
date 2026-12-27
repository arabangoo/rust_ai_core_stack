//! 어텐션이 쌓는 키와 값.
//!
//! 원본은 언제나 주 메모리에 있다. GPU는 사본을 갖고 계산한 뒤 새로 생긴 부분을 곧바로 되돌린다. 그래서 GPU가
//! 도중에 멈춰도 CPU가 이어서 계산할 수 있고, 두 장치를 호출마다 바꿔 써도 된다.

use crate::error::{Error, Result};
use crate::program::MemoryShape;
use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// 덩어리 하나에 담는 자리 수.
pub(crate) const CHUNK: usize = 128;

/// 커널마다 다른 번호.
pub(crate) fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// 이어지는 행들의 상태. [`crate::Kernel::sequence`]로 만들고 [`crate::Kernel::extend`]에 넘긴다.
///
/// 복제하면 지금까지의 상태에서 갈라진 두 흐름이 된다. 쌓인 값은 고칠 때까지 함께 쓴다.
#[derive(Debug, Clone)]
pub struct Sequence {
    pub(crate) kernel: u64,
    pub(crate) len: usize,
    pub(crate) memories: Vec<Memory>,
}

impl Sequence {
    pub(crate) fn new(kernel: u64, shapes: &[MemoryShape]) -> Self {
        Self {
            kernel,
            len: 0,
            memories: shapes.iter().map(|s| Memory::new(*s)).collect(),
        }
    }

    /// 지금까지 계산한 행 수.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 앞에서부터 `len`행만 남긴다. 이미 그보다 짧으면 그대로 둔다.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.len = len;
        for m in &mut self.memories {
            m.truncate(self.len);
        }
    }

    /// 쌓인 키와 값이 주 메모리에서 차지하는 바이트. GPU를 쓰면 GPU에도 같은 크기의 사본이 있다.
    pub fn bytes(&self) -> usize {
        self.memories
            .iter()
            .map(|m| m.chunks.len() * m.shape.chunk_len() * 2)
            .sum()
    }

    /// [`Self::bytes`]와 같지만 `seen`에 이미 있는 덩어리는 세지 않고, 센 것은 `seen`에 넣는다.
    ///
    /// 갈라진 시퀀스들이 함께 쓰는 메모리를 한 번만 셀 때 쓴다.
    pub fn unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let mut bytes = 0;
        for m in &self.memories {
            let new = |c: &&Arc<Vec<u16>>| seen.insert(Arc::as_ptr(c) as usize);
            bytes += m.chunks.iter().filter(new).count() * m.shape.chunk_len() * 2;
        }
        bytes
    }

    /// GPU에 있는 사본을 놓는다. 다음에 GPU로 계산할 때 다시 올린다.
    pub fn release_gpu_copy(&mut self) {
        for m in &mut self.memories {
            m.forget_mirror();
        }
    }

    /// 프로그램에 `attention`번째로 넣은 어텐션의 키와 값을 `rows`만큼 꺼낸다.
    ///
    /// 둘 다 `[자리][키 머리][원소]` 순서의 16비트 부동소수점 비트이고, 키에는 회전이 이미 들어 있다.
    pub fn export(
        &self,
        attention: usize,
        rows: Range<usize>,
        keys: &mut [u16],
        values: &mut [u16],
    ) -> Result<()> {
        let count = rows.len();
        let memory = self.memories.get(attention);
        let memory = memory.filter(|m| {
            let len = count * m.shape.heads * m.shape.dim;
            rows.end <= self.len && (keys.len(), values.len()) == (len, len)
        });
        let Some(Memory { shape, chunks, .. }) = memory else {
            return Err(Error::Shape(format!(
                "cannot export rows {rows:?} of attention {attention} into {} keys and {} values",
                keys.len(),
                values.len()
            )));
        };
        let width = shape.heads * shape.dim;
        let parts = keys
            .chunks_exact_mut(width)
            .zip(values.chunks_exact_mut(width));
        for (position, (keys, values)) in rows.zip(parts) {
            let (chunk, slot) = (&chunks[position / CHUNK], position % CHUNK);
            for (h, keys) in keys.chunks_exact_mut(shape.dim).enumerate() {
                let at = shape.keys_at(h) + slot * shape.dim;
                keys.copy_from_slice(&chunk[at..][..shape.dim]);
            }
            for (h, values) in values.chunks_exact_mut(shape.dim).enumerate() {
                let lines = chunk[shape.values_at(h)..].chunks_exact(CHUNK);
                for (value, line) in values.iter_mut().zip(lines) {
                    *value = line[slot];
                }
            }
        }
        Ok(())
    }

    /// [`Self::export`]로 꺼낸 값을 뒤에 잇는다. 어텐션마다 키와 값을 한 쌍씩, 모두 같은 행 수로 준다.
    ///
    /// 같은 가중치와 같은 구조의 커널에서 나온 값이어야 한다. 엔진은 크기만 확인한다.
    pub fn import(&mut self, parts: &[(&[u16], &[u16])]) -> Result<()> {
        let width = |m: &Memory| m.shape.heads * m.shape.dim;
        let rows = match (self.memories.first(), parts.first()) {
            (Some(m), Some((keys, _))) => keys.len() / width(m),
            _ => 0,
        };
        let fits = |(m, (keys, values)): (&Memory, &(&[u16], &[u16]))| {
            keys.len() == rows * width(m) && values.len() == keys.len()
        };
        if parts.len() != self.memories.len() || !self.memories.iter().zip(parts).all(fits) {
            return Err(Error::Shape(
                "the imported keys and values do not fit this sequence".into(),
            ));
        }
        let first = self.len;
        for (m, (keys, values)) in self.memories.iter_mut().zip(parts) {
            let (shape, width) = (m.shape, width(m));
            let mut chunks = m.writable(first, rows);
            for row in 0..rows {
                let (chunk, slot) = ((first + row) / CHUNK - first / CHUNK, (first + row) % CHUNK);
                let chunk = &mut *chunks[chunk];
                for h in 0..shape.heads {
                    let from = row * width + h * shape.dim;
                    let at = shape.keys_at(h) + slot * shape.dim;
                    chunk[at..][..shape.dim].copy_from_slice(&keys[from..][..shape.dim]);
                    let lines = chunk[shape.values_at(h)..].chunks_exact_mut(CHUNK);
                    for (line, value) in lines.zip(&values[from..][..shape.dim]) {
                        line[slot] = *value;
                    }
                }
            }
        }
        self.len = first + rows;
        Ok(())
    }

    pub(crate) fn check(&self, kernel: u64) -> Result<()> {
        if self.kernel == kernel {
            Ok(())
        } else {
            Err(Error::Shape(
                "the sequence belongs to another kernel".into(),
            ))
        }
    }
}

impl MemoryShape {
    /// 덩어리 하나의 원소 수.
    pub fn chunk_len(self) -> usize {
        self.heads * 2 * CHUNK * self.dim
    }
    /// 덩어리 안에서 머리 하나의 키가 시작하는 곳. 값은 그 뒤에 온다.
    pub fn keys_at(self, head: usize) -> usize {
        head * 2 * CHUNK * self.dim
    }
    pub fn values_at(self, head: usize) -> usize {
        self.keys_at(head) + CHUNK * self.dim
    }
}

/// 어텐션 하나의 키와 값. 16비트 부동소수점으로 담는다.
///
/// 덩어리의 배치는 `[머리]{키 [자리][원소], 값 [원소][자리]}`다. 점수는 키 하나를, 결과는 원소 하나를 연속으로
/// 읽는다. 두 장치가 같은 배치를 쓰므로 그대로 복사한다.
#[derive(Debug)]
pub(crate) struct Memory {
    pub shape: MemoryShape,
    pub chunks: Vec<Arc<Vec<u16>>>,
    #[cfg(feature = "gpu")]
    pub mirror: Option<crate::backend::gpu::Mirror>,
}

impl Clone for Memory {
    fn clone(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
            ..Self::new(self.shape)
        }
    }
}

impl Memory {
    fn new(shape: MemoryShape) -> Self {
        Self {
            shape,
            chunks: vec![],
            #[cfg(feature = "gpu")]
            mirror: None,
        }
    }

    /// GPU 사본에서 앞의 `len`자리만 믿는다.
    pub fn distrust(&mut self, len: usize) {
        #[cfg(feature = "gpu")]
        if let Some(m) = &mut self.mirror {
            m.valid = m.valid.min(len);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = len;
    }

    /// GPU 사본을 버린다.
    pub fn forget_mirror(&mut self) {
        #[cfg(feature = "gpu")]
        {
            self.mirror = None;
        }
    }

    pub fn truncate(&mut self, len: usize) {
        if len >= self.chunks.len() * CHUNK {
            return;
        }
        self.chunks.truncate(len.div_ceil(CHUNK));
        self.distrust(len / CHUNK * CHUNK);
        // 가려진 자리에도 가중치 0을 곱하므로, 유한하지 않은 값이 남아 있으면 결과를 망친다.
        let (shape, kept) = (self.shape, len % CHUNK);
        if kept > 0
            && let Some(last) = self.chunks.last_mut()
        {
            let last = Arc::make_mut(last);
            for h in 0..shape.heads {
                last[shape.keys_at(h) + kept * shape.dim..shape.values_at(h)].fill(0);
                for line in last[shape.values_at(h)..][..CHUNK * shape.dim].chunks_exact_mut(CHUNK)
                {
                    line[kept..].fill(0);
                }
            }
        }
    }

    /// `first`번째 자리부터 쓸 수 있게 덩어리를 마련하고, 쓸 덩어리들을 돌려준다.
    pub fn writable(&mut self, first: usize, rows: usize) -> Vec<&mut [u16]> {
        self.distrust(first);
        let end = (first + rows).div_ceil(CHUNK);
        while self.chunks.len() < end {
            self.chunks.push(Arc::new(vec![0; self.shape.chunk_len()]));
        }
        self.chunks[first / CHUNK..end]
            .iter_mut()
            .map(|c| Arc::make_mut(c).as_mut_slice())
            .collect()
    }
}
