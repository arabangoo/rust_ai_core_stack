//! CPU 실행기. 가중치 묶음마다 작업을 나누고 놀고 있는 스레드가 가져간다.

pub(crate) mod attention;
mod elementwise;
mod exact;
mod packed;
pub(crate) mod simd;

use crate::error::{Error, Result};
use crate::program::{Op, Plan, Source};
use crate::region::{Region, Stateful, Timing};
use crate::sequence::Memory;
use crate::weight::{Format, Weight};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// 행렬 곱의 산술.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    /// 입력을 256개씩 8비트로 줄여 정수로 곱한다. 상대 오차는 보통 1e-2 아래다.
    ///
    /// GPU도 같은 산술을 쓴다. 정수 커널이 돌지 않거나 더 느린 GPU에서만 GPU 쪽이 FP32로 계산한다.
    #[default]
    Fast,
    /// 두 장치 모두 입력을 FP32 그대로 쓴다. 느리다.
    Exact,
}

enum Kernel {
    Exact(Weight),
    Packed(packed::Packed),
}

pub(crate) struct CpuRegion {
    plan: Plan,
    kernels: Vec<Kernel>,
    /// 다시 쓰는 중간 결과. 매번 새로 할당하면 페이지를 처음 만지는 비용이 크다.
    scratch: Mutex<Vec<Scratch>>,
}

#[derive(Default)]
struct Scratch {
    slots: Vec<Vec<f32>>,
    /// 정수 커널용으로 줄인 값과 그것이 어느 자리의 것인지.
    acts: packed::Activations,
    acts_of: Option<Source>,
}

impl CpuRegion {
    pub fn new(mut plan: Plan, precision: Precision) -> Self {
        let kernels = std::mem::take(&mut plan.weights)
            .into_iter()
            .map(|w| match (precision, w.format) {
                (Precision::Fast, Format::Q4K | Format::Q6K) => {
                    Kernel::Packed(packed::Packed::new(&w))
                }
                _ => Kernel::Exact(w),
            })
            .collect();
        Self {
            plan,
            kernels,
            scratch: Mutex::default(),
        }
    }
}

impl Region for CpuRegion {
    fn input_width(&self) -> usize {
        self.plan.input_width
    }
    fn output_width(&self) -> usize {
        self.plan.output_width
    }

    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        self.advance(input, output, &mut [], 0)
    }
}

impl Stateful for CpuRegion {
    fn advance(
        &self,
        input: &[f32],
        output: &mut [f32],
        memories: &mut [Memory],
        first: usize,
    ) -> Result<Timing> {
        let start = Instant::now();
        check_memories(&self.plan, memories)?;
        let rows = check_shape(&self.plan, input, output)?;
        if rows == 0 {
            return Ok(Timing::default());
        }
        let lock = || self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let mut s = lock().pop().unwrap_or_default();
        s.acts_of = None;
        s.slots.resize_with(self.plan.slots.len(), Vec::new);
        for stage in &self.plan.stages {
            let len = rows * stage.width;
            // 결과 자리를 잠시 꺼내면 나머지 자리를 읽는 동안 쓸 수 있다.
            let mut taken = stage.slot.map(|i| std::mem::take(&mut s.slots[i]));
            let out: &mut [f32] = match &mut taken {
                Some(v) => {
                    if v.len() < len {
                        v.resize(len, 0.0);
                    }
                    &mut v[..len]
                }
                None => &mut *output,
            };
            let Scratch {
                slots,
                acts,
                acts_of,
            } = &mut s;
            let read = |src: Source, width: usize| -> &[f32] {
                match src {
                    Source::Input => input,
                    Source::Slot(i) => &slots[i][..rows * width],
                }
            };
            match &stage.op {
                Op::MatMul { src, weight } => match &self.kernels[*weight] {
                    Kernel::Exact(w) => exact::matmul(w, read(*src, w.inputs), out),
                    Kernel::Packed(w) => {
                        if *acts_of != Some(*src) {
                            acts.quantize(read(*src, w.inputs), w.inputs);
                            *acts_of = Some(*src);
                        }
                        w.matmul(acts, out);
                    }
                },
                Op::RmsNorm { src, eps, groups } => {
                    let x = read(*src, stage.width);
                    elementwise::rms_norm(x, stage.width / groups, *eps, out);
                }
                Op::Attention {
                    q,
                    k,
                    v,
                    shape,
                    memory,
                } => {
                    let memory = &mut memories[*memory];
                    let stored = memory.shape.heads * memory.shape.dim;
                    let read = [read(*q, stage.width), read(*k, stored), read(*v, stored)];
                    attention::run(shape, read, first, memory, out);
                }
                Op::Map { leaves, code } => {
                    elementwise::map(leaves, code, stage.width, |s| read(s, stage.width), out);
                }
            }
            if let (Some(i), Some(v)) = (stage.slot, taken) {
                s.slots[i] = v;
                if s.acts_of == Some(Source::Slot(i)) {
                    s.acts_of = None;
                }
            }
        }
        lock().push(s);
        Ok(Timing {
            execute: start.elapsed(),
            ..Timing::default()
        })
    }
}

pub(crate) fn check_memories(plan: &Plan, memories: &[Memory]) -> Result<()> {
    if plan.memories.len() == memories.len() {
        return Ok(());
    }
    Err(Error::Unsupported(
        "a program with attention runs with a sequence: call `Kernel::extend`".into(),
    ))
}

pub(crate) fn check_shape(plan: &Plan, input: &[f32], output: &[f32]) -> Result<usize> {
    let rows = input.len() / plan.input_width;
    if rows * plan.input_width != input.len() || rows * plan.output_width != output.len() {
        return Err(Error::Shape(format!(
            "input {} and output {} are not the same number of {}- and {}-wide rows",
            input.len(),
            output.len(),
            plan.input_width,
            plan.output_width
        )));
    }
    Ok(rows)
}

/// 여러 작업이 한 출력의 서로 다른 열에 쓸 때 쓴다.
#[derive(Clone, Copy)]
struct Columns<'a> {
    ptr: *mut f32,
    len: usize,
    width: usize,
    _borrow: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: 쓰기는 `write`로만 하고, 그 호출자가 열이 겹치지 않게 한다.
#[allow(unsafe_code)]
unsafe impl Sync for Columns<'_> {}
#[allow(unsafe_code)]
unsafe impl Send for Columns<'_> {}

impl<'a> Columns<'a> {
    fn new(out: &'a mut [f32], width: usize) -> Self {
        Self {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            width,
            _borrow: std::marker::PhantomData,
        }
    }

    /// # Safety
    /// 같은 행의 같은 열을 두 작업이 동시에 쓰지 않아야 한다.
    #[allow(unsafe_code)]
    #[inline(always)]
    unsafe fn write(&self, row: usize, column: usize, values: &[f32]) {
        let at = row * self.width + column;
        assert!(column + values.len() <= self.width && at + values.len() <= self.len);
        // SAFETY: 범위는 위에서 확인했고 겹치지 않는 것은 호출자가 보장한다.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), self.ptr.add(at), values.len()) }
    }
}
