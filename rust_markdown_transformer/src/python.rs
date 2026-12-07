//! PyO3 바인딩 — README §10. 모든 document_ai 파이프라인의 ingestion 단 어댑터.
//!
//! `feature = "python"` 활성 시 cdylib 로 빌드되어 Python 에서 `import rust_markdown_transformer`
//! 로 바로 사용한다. abi3(stable ABI)로 빌드되어 Python 3.9+ 에서 같은 휠이 돈다.
//! 변환은 Rust 쪽에서 GIL 을 놓고(`Python::detach`) 돌므로 Python 스레드 여럿에서 동시에 불러도 된다.
//!
//! 오류: 변환 실패(손상, 미지원, 상한 초과)는 `RuntimeError`, 잘못된 인자는 `ValueError`.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::options::{ImageMode, ParseOptions};
use crate::{ChunkError, Document, MarkdownRenderer, ParserRegistry, RenderOptions, SemanticChunker};

fn registry(include_hidden: bool, extract_images: bool) -> ParserRegistry {
    ParserRegistry::with_options(ParseOptions { include_hidden, extract_images, ..ParseOptions::default() })
}

fn image_mode(s: &str) -> PyResult<ImageMode> {
    s.parse::<ImageMode>().map_err(PyValueError::new_err)
}

fn rt(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn chunk_err(e: ChunkError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

enum Src {
    Path(String),
    Bytes(Vec<u8>, String, Option<String>),
}

fn load(src: Src, include_hidden: bool, extract_images: bool) -> Result<Document, String> {
    let reg = registry(include_hidden, extract_images);
    match src {
        Src::Path(p) => reg.parse_to_ir(std::path::Path::new(&p)).map_err(|e| e.to_string()),
        Src::Bytes(d, name, ext) => reg.parse_bytes(d, &name, ext.as_deref()).map_err(|e| e.to_string()),
    }
}

fn to_markdown(py: Python<'_>, src: Src, images: &str, include_hidden: bool) -> PyResult<String> {
    let mode = image_mode(images)?;
    let extract = mode != ImageMode::Omit;
    py.detach(move || {
        let doc = load(src, include_hidden, extract)?;
        Ok::<_, String>(MarkdownRenderer::render_with(&doc, &RenderOptions { images: mode, frontmatter: true }))
    })
    .map_err(rt)
}

fn to_ir_json(py: Python<'_>, src: Src, include_hidden: bool) -> PyResult<String> {
    py.detach(move || {
        let doc = load(src, include_hidden, true)?;
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    })
    .map_err(rt)
}

#[allow(clippy::too_many_arguments)]
fn to_chunks(
    py: Python<'_>,
    src: Src,
    max_tokens: usize,
    overlap: usize,
    heading_levels: Vec<u8>,
    heading_context: bool,
    images: &str,
    include_hidden: bool,
) -> PyResult<String> {
    let chunker = SemanticChunker {
        max_tokens,
        overlap_tokens: overlap,
        heading_levels,
        heading_context,
        images: image_mode(images)?,
    };
    chunker.validate().map_err(chunk_err)?;
    let extract = chunker.images != ImageMode::Omit;
    enum E {
        Load(String),
        Chunk(ChunkError),
        Json(String),
    }
    let r = py.detach(move || {
        let doc = load(src, include_hidden, extract).map_err(E::Load)?;
        let chunks = chunker.chunk(&doc).map_err(E::Chunk)?;
        serde_json::to_string(&chunks).map_err(|e| E::Json(e.to_string()))
    });
    match r {
        Ok(s) => Ok(s),
        Err(E::Load(m)) | Err(E::Json(m)) => Err(rt(m)),
        Err(E::Chunk(c)) => Err(chunk_err(c)),
    }
}

/// 파일 → Markdown 문자열. `images`: "embed" | "placeholder" | "omit".
#[pyfunction]
#[pyo3(signature = (path, images="embed", include_hidden=false))]
fn convert_to_markdown(py: Python<'_>, path: String, images: &str, include_hidden: bool) -> PyResult<String> {
    to_markdown(py, Src::Path(path), images, include_hidden)
}

/// 파일 → IR JSON 문자열 (Dual-track 안전망, 진단 포함).
#[pyfunction]
#[pyo3(signature = (path, include_hidden=false))]
fn convert_to_ir_json(py: Python<'_>, path: String, include_hidden: bool) -> PyResult<String> {
    to_ir_json(py, Src::Path(path), include_hidden)
}

/// 파일 → Semantic Chunk 목록의 JSON 문자열 (벡터 DB 적재용).
#[pyfunction]
#[pyo3(signature = (path, max_tokens=512, overlap=64, heading_levels=vec![1, 2], heading_context=false, images="placeholder", include_hidden=false))]
#[allow(clippy::too_many_arguments)]
fn convert_to_chunks(
    py: Python<'_>,
    path: String,
    max_tokens: usize,
    overlap: usize,
    heading_levels: Vec<u8>,
    heading_context: bool,
    images: &str,
    include_hidden: bool,
) -> PyResult<String> {
    to_chunks(py, Src::Path(path), max_tokens, overlap, heading_levels, heading_context, images, include_hidden)
}

/// 메모리의 bytes → Markdown (업로드 처리용). `filename` 의 확장자나 `ext` 로 형식을 고른다.
#[pyfunction]
#[pyo3(signature = (data, filename, ext=None, images="embed", include_hidden=false))]
fn convert_bytes_to_markdown(
    py: Python<'_>,
    data: &[u8],
    filename: String,
    ext: Option<String>,
    images: &str,
    include_hidden: bool,
) -> PyResult<String> {
    to_markdown(py, Src::Bytes(data.to_vec(), filename, ext), images, include_hidden)
}

/// 메모리의 bytes → IR JSON.
#[pyfunction]
#[pyo3(signature = (data, filename, ext=None, include_hidden=false))]
fn convert_bytes_to_ir_json(
    py: Python<'_>,
    data: &[u8],
    filename: String,
    ext: Option<String>,
    include_hidden: bool,
) -> PyResult<String> {
    to_ir_json(py, Src::Bytes(data.to_vec(), filename, ext), include_hidden)
}

/// 메모리의 bytes → Chunk 목록 JSON.
#[pyfunction]
#[pyo3(signature = (data, filename, ext=None, max_tokens=512, overlap=64, heading_levels=vec![1, 2], heading_context=false, images="placeholder", include_hidden=false))]
#[allow(clippy::too_many_arguments)]
fn convert_bytes_to_chunks(
    py: Python<'_>,
    data: &[u8],
    filename: String,
    ext: Option<String>,
    max_tokens: usize,
    overlap: usize,
    heading_levels: Vec<u8>,
    heading_context: bool,
    images: &str,
    include_hidden: bool,
) -> PyResult<String> {
    to_chunks(
        py,
        Src::Bytes(data.to_vec(), filename, ext),
        max_tokens,
        overlap,
        heading_levels,
        heading_context,
        images,
        include_hidden,
    )
}

/// 확장자/내용으로 지원 여부 판별.
#[pyfunction]
fn is_supported(path: &str) -> bool {
    ParserRegistry::with_defaults().is_supported(std::path::Path::new(path))
}

/// 등록된 파서 이름 목록 (활성 feature 기준).
#[pyfunction]
fn supported_parsers() -> Vec<String> {
    ParserRegistry::with_defaults().parser_names().into_iter().map(|s| s.to_string()).collect()
}

/// Python 모듈 정의 — 모듈명은 cdylib 이름(`rust_markdown_transformer`)과 일치해야 한다.
#[pymodule]
fn rust_markdown_transformer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(convert_to_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(convert_to_ir_json, m)?)?;
    m.add_function(wrap_pyfunction!(convert_to_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(convert_bytes_to_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(convert_bytes_to_ir_json, m)?)?;
    m.add_function(wrap_pyfunction!(convert_bytes_to_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(is_supported, m)?)?;
    m.add_function(wrap_pyfunction!(supported_parsers, m)?)?;
    Ok(())
}
