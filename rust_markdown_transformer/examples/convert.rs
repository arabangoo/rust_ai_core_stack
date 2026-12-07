//! 단일 파일을 Markdown 으로 변환해 stdout 으로 출력하는 최소 예제 (README §11).
//! 변환 진단(생략·손실된 내용)은 stderr 로 출력한다.
//!
//! 실행: `cargo run --example convert -- <path>`

use rust_markdown_transformer::{MarkdownRenderer, ParserRegistry};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: convert <path-to-document>")?;
    let registry = ParserRegistry::with_defaults();
    let doc = registry.parse_to_ir(std::path::Path::new(&path))?;
    for d in &doc.diagnostics {
        eprintln!("[{}] {}", d.code, d.message);
    }
    println!("{}", MarkdownRenderer::render(&doc));
    Ok(())
}
