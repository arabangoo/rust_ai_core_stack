use std::fmt;

/// 엔진이 돌려주는 오류. 드라이버가 프로세스를 종료시키는 경우는 여기로 오지 않는다.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// 입력, 출력, 가중치의 크기가 맞지 않는다.
    Shape(String),
    /// 이 장치나 형식으로는 실행할 수 없다.
    Unsupported(String),
    /// 장치를 더 쓸 수 없다. 같은 장치의 다음 호출도 실패한다.
    DeviceLost(String),
    /// 메모리 예산이나 장치 한도를 넘었다.
    OutOfMemory(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(m) => write!(f, "shape mismatch: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::DeviceLost(m) => write!(f, "device lost: {m}"),
            Error::OutOfMemory(m) => write!(f, "out of memory: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
