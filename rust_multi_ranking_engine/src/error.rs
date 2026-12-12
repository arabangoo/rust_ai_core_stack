//! 엔진 오류.
//!
//! 오류는 대부분 설정 오류이고 후보를 한 건도 처리하기 전에 걸린다. 실행 중에 생기는
//! 오류에는 요구 조건의 불가능 판정과 교체 실패, 배치 결과 길이 불일치, 풀 안 식별자
//! 중복이 있다.

use crate::candidate::CandidateId;
use crate::score::{ScoreScale, ScorerId};
use thiserror::Error;

/// 엔진이 낼 수 있는 모든 오류.
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum Error {
    /// 채점기가 하나도 등록되지 않았다.
    #[error("채점기가 하나도 없다. Engine::scorer 로 최소 하나를 등록해야 한다")]
    NoScorers,

    /// 같은 식별자의 채점기가 두 번 등록됐다.
    #[error("채점기 식별자 '{0}' 가 중복 등록됐다")]
    DuplicateScorer(ScorerId),

    /// 비교 불가능한 척도에 값 기반 융합을 걸었다.
    ///
    /// 이것이 이 엔진이 문서로 경고하는 대신 거부하는 대표적인 실수다. 로짓과 확률을
    /// 그대로 더하면 로짓 축 하나가 나머지 전부를 압도한다.
    #[error(
        "채점기 '{scorer}' 의 척도 {scale:?} 는 융합 방식 {fusion} 과 함께 쓸 수 없다. \
         정규화기를 끼우거나(Scorer::normalized), 풀 분포로 고치거나(Engine::normalize_in_pool, 범위 없는 축만), 순위 융합(Fusion::Rrf)으로 바꿔야 한다"
    )]
    IncompatibleScale {
        /// 문제가 된 채점기.
        scorer: ScorerId,
        /// 그 채점기가 선언한 척도.
        scale: ScoreScale,
        /// 걸려 있는 융합 방식의 이름.
        fusion: &'static str,
    },

    /// 가중치가 등록되지 않은 채점기를 가리킨다.
    #[error("가중치가 가리키는 채점기 '{0}' 가 등록돼 있지 않다")]
    UnknownWeight(ScorerId),

    /// 축별 설정(순위 융합의 `k`, 풀 정규화)이 등록되지 않은 채점기를 가리킨다.
    #[error("설정이 가리키는 채점기 '{0}' 가 등록돼 있지 않다")]
    UnknownScorer(ScorerId),

    /// 승인 채점기로 지정된 것이 등록돼 있지 않다.
    #[error("승인 채점기 '{0}' 가 등록돼 있지 않다")]
    UnknownAdmissionScorer(ScorerId),

    /// 승인 채점기가 싼 축이 아니다.
    ///
    /// 1단계는 후보 전부를 훑으므로 승인 채점기가 비싸면 캐스케이드의 뜻이 사라진다.
    #[error("승인 채점기 '{0}' 가 비싼 축이다. 1단계는 후보 전부를 훑으므로 싼 축이어야 한다")]
    ExpensiveAdmissionScorer(ScorerId),

    /// 순위 융합인데 승인 채점기를 정할 수 없다.
    ///
    /// 순위 융합은 순위를 입력으로 쓰고 순위는 풀이 있어야 나온다. 그래서 1단계가
    /// 상위 M 개를 무엇으로 자를지 따로 정해야 한다.
    #[error(
        "순위 융합(Fusion::Rrf)은 1단계 절단 기준을 스스로 만들지 못한다. \
         싼 채점기를 하나 이상 등록하거나 Engine::admission 으로 승인 채점기를 지정해야 한다"
    )]
    NoAdmissionScorer,

    /// 예산 값이 뜻을 갖지 못한다.
    #[error("예산 설정이 올바르지 않다: {0}")]
    InvalidBudget(&'static str),

    /// 풀 배수가 0 이다.
    #[error("풀 배수는 1 이상이어야 한다")]
    InvalidPoolMultiplier,

    /// 배치 채점기가 입력과 다른 길이의 결과를 돌려줬다.
    ///
    /// 순수 러스트 구현에서는 잘 나지 않지만, 파이썬 콜백처럼 밖에서 값을 만들어 오는
    /// 채점기에서는 실제로 생기는 실패다. 조용히 어긋난 값을 쓰지 않고 여기서 멈춘다.
    #[error("채점기 '{scorer}' 의 배치 결과 길이가 {got} 인데 후보는 {expected} 개다")]
    BatchLengthMismatch {
        /// 문제가 된 채점기.
        scorer: ScorerId,
        /// 넘긴 후보 수.
        expected: usize,
        /// 돌려받은 값의 수.
        got: usize,
    },

    /// 요구 조건을 채울 수 없다는 것이 **증명됐다**.
    ///
    /// 두 경우다. 풀 안에서 조건을 만족하는 후보가 필요한 수보다 적거나, 한 할당량에
    /// 걸린 하한의 합이 고를 개수보다 크다. 어느 쪽이든 어떤 선택 절차로도 채울 수 없다.
    ///
    /// 증명의 범위는 **풀**이다. 다만 1단계가 요구 조건마다 예약 자리를 따로 두므로,
    /// 풀에 모자라면 단항 제약을 통과한 입력 전체에도 모자란다.
    #[error(
        "요구 조건 '{id}' 을 채울 수 없다. 최소 {needed} 개가 필요한데 \
         풀에서 해당 조건에 맞는 후보는 {available} 개다"
    )]
    InfeasibleRequirement {
        /// 요구 조건 식별자. 할당량이면 `식별자=그룹값` 모양이다.
        id: String,
        /// 필요한 개수. 할당량의 하한 합이 개수를 넘은 경우에는 그 합이다.
        needed: usize,
        /// 풀에서 해당 조건을 만족하는 후보 수. 하한 합이 개수를 넘은 경우에는 고를 개수다.
        available: usize,
    },

    /// 교체 탐색이 요구 조건을 채우는 집합을 찾지 못했다.
    ///
    /// [`InfeasibleRequirement`](Self::InfeasibleRequirement) 와 달리 해가 없다는 증명이
    /// 아니다. 단일 교체 탐색의 한계이거나 다른 집합 제약과의 충돌일 수 있다.
    #[error(
        "요구 조건 '{id}' 의 교체 탐색이 실패했다. 최소 {needed} 개가 필요하고 \
         풀에서 해당 조건에 맞는 후보는 {available} 개다. 해가 없다는 증명은 아니며 \
         다른 집합 제약과의 충돌을 확인해야 한다"
    )]
    RequirementRepairFailed {
        /// 요구 조건 식별자.
        id: String,
        /// 필요한 개수.
        needed: usize,
        /// 풀에서 해당 조건을 만족하는 후보 수.
        available: usize,
    },

    /// 융합 설정이 뜻을 갖지 못한다. 순위 융합의 `k` 가 유한한 0 이상이 아니거나,
    /// 가중치를 줬는데 등록된 축의 가중치 합이 0 인 경우다.
    #[error("융합 설정이 올바르지 않다: {0}")]
    InvalidFusion(&'static str),

    /// 가중치가 유한한 0 이상의 값이 아니다.
    #[error("채점기 '{0}' 의 가중치가 유한한 0 이상의 값이 아니다")]
    InvalidWeight(ScorerId),

    /// 같은 채점기의 가중치가 두 번 주어졌다. 어느 쪽을 쓸지 정할 수 없다.
    #[error("채점기 '{0}' 의 가중치가 두 번 주어졌다")]
    DuplicateWeight(ScorerId),

    /// 같은 식별자의 제약이나 요구 조건이 두 번 등록됐다. 탈락 사유와 오류가 어느 쪽을
    /// 가리키는지 알 수 없게 된다.
    #[error("제약 또는 요구 조건 식별자 '{0}' 가 중복 등록됐다")]
    DuplicateConstraint(String),

    /// 엔진 설정 값이 뜻을 갖지 못한다(문턱이 NaN, 적합도 문턱이 0 이상 1 이하가 아님,
    /// 대체값이 유한하지 않음 같은 것).
    #[error("설정이 올바르지 않다: {0}")]
    InvalidSetting(&'static str),

    /// 풀 안에 같은 식별자의 후보가 둘 이상 있다.
    ///
    /// 식별자가 겹치면 동점 처리 순서와 탈락 기록이 어느 후보를 가리키는지 정할 수 없다.
    /// 검사는 풀(최대 M 개)에서만 하므로 메모리는 O(M) 이다. 풀 밖에서 겹친 것은 잡지 못한다.
    #[error("풀 안에 식별자 '{0}' 인 후보가 둘 이상 있다")]
    DuplicateCandidate(CandidateId),
}

/// 엔진 결과 타입.
pub type Result<T> = std::result::Result<T, Error>;
