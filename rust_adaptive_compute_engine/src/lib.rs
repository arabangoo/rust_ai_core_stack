//! 한 번의 계산을 CPU와 GPU에 나눠 실행하고, 나누는 것이 손해면 빠른 장치 하나만 쓴다.
//!
//! [`ProgramBuilder`]로 한 행에 대한 계산을 적고 [`Engine::compile`]로 [`Kernel`]을 만든다.
//! 사용법과 측정값은 저장소의 README에 있다.
#![deny(unsafe_code)]
// GPU를 뺀 빌드에서는 성능 기록과 비용 모델을 부르는 곳이 없다.
#![cfg_attr(not(feature = "gpu"), allow(dead_code, unused_imports, unused_mut))]
#![warn(missing_debug_implementations)]

mod backend;
mod cost;
mod engine;
mod error;
#[cfg(feature = "gpu")]
mod probe;
mod program;
#[cfg(feature = "python")]
mod python;
mod region;
mod scheduler;
mod sequence;
mod store;
mod weight;

pub use backend::cpu::Precision;
pub use engine::{Engine, EngineBuilder, Kernel, Policy, Report};
pub use error::{Error, Result};
#[cfg(feature = "gpu")]
pub use probe::{Backend, ProbeReport, probe_hook};
pub use program::{Attention, Binary, Program, ProgramBuilder, Unary, Value};
pub use region::{Region, Timing};
pub use scheduler::{Outcome, run_split};
pub use sequence::Sequence;
pub use weight::{Format, Weight};

/// README의 예제가 실제로 컴파일되고 도는지 시험한다.
#[cfg(all(doctest, feature = "gpu"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
