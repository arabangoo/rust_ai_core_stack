//! 장치별 실행기. 둘 다 같은 [`crate::program::Plan`]을 실행한다.

pub(crate) mod cpu;
#[cfg(feature = "gpu")]
pub(crate) mod gpu;
