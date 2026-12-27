use crate::error::Result;
use crate::sequence::Memory;
use std::time::Duration;

/// 한 장치가 끊지 않고 끝까지 계산하는 연산 묶음. 중간 결과는 밖으로 나오지 않는다.
///
/// 행마다 독립인 계산이어야 한다. 그래야 행을 나눠 맡긴 결과가 한 번에 계산한 결과와 같다.
pub trait Region: Send + Sync {
    fn input_width(&self) -> usize;
    fn output_width(&self) -> usize;
    /// `input`과 `output`에는 맡은 행만 들어온다. 행 수는 `input.len() / input_width()`다.
    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing>;
}

/// 이전 행들의 키와 값을 이어받아 계산하는 묶음.
pub(crate) trait Stateful: Region {
    /// `first`번째 자리부터의 행을 계산하고 새 키와 값을 `memories`에 쌓는다.
    ///
    /// 실패하면 `first` 뒤의 내용은 아무것이나 될 수 있다. 앞의 내용은 그대로다.
    fn advance(
        &self,
        input: &[f32],
        output: &mut [f32],
        memories: &mut [Memory],
        first: usize,
    ) -> Result<Timing>;
}

/// 한 장치가 쓴 시간. CPU는 `execute`만 채운다.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Timing {
    /// 입력을 장치로 옮기고 명령을 제출할 때까지.
    pub prepare: Duration,
    /// 제출부터 완료까지.
    pub execute: Duration,
    /// 결과를 호출자의 출력으로 옮길 때까지.
    pub read_back: Duration,
}

impl Timing {
    pub fn total(&self) -> Duration {
        self.prepare + self.execute + self.read_back
    }
}
