//! `rmt` — rust_markdown_transformer CLI (README §9).
//!
//! ```text
//! rmt convert ./report.docx -o ./report.md      # 단일 파일
//! rmt batch ./docs/ -o ./out/ --parallel 8       # 디렉토리 일괄(병렬)
//! rmt chunk ./report.pdf --max-tokens 512 --overlap 64 -o ./report.jsonl
//! cat input.pdf | rmt convert --from pdf > out.md # stdin/stdout 파이프
//! ```
//!
//! `cargo build --release --features cli` 로 빌드된다 (clap + rayon, feature = "cli").
//!
//! 안전 규칙: 출력이 입력 파일과 같으면 언제나 거부한다. `batch` 는 변환 전에 출력 경로 충돌
//! (`a.docx` 와 `a.pdf` → `a.md`)과 기존 파일을 검사해 기본으로 거부하고, 파일은 임시 이름에 쓴 뒤
//! 바꿔 놓는다. 디렉터리 심볼릭 링크는 따라가지 않고, 입력 안에 있는 출력 디렉터리는 다시 모으지 않는다.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use rust_markdown_transformer::{
    Document, ImageMode, MarkdownRenderer, ParseOptions, ParserRegistry, RenderOptions, SemanticChunker,
};

#[derive(Parser)]
#[command(name = "rmt", version, about = "Document → vector-DB friendly Markdown converter")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Convert one file (stdin if input is omitted or `-`, stdout if output is omitted).
    Convert {
        input: Option<PathBuf>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Format hint for stdin or an unknown extension (e.g. `--from pdf`).
        #[arg(long)]
        from: Option<String>,
        /// embed | placeholder | omit
        #[arg(long, default_value = "embed")]
        images: ImageMode,
        /// Keep hidden content (HTML hidden elements, hidden sheets).
        #[arg(long)]
        include_hidden: bool,
    },
    /// Convert every supported file under a directory (parallel).
    Batch {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Worker threads (0 = auto).
        #[arg(long, default_value_t = 0)]
        parallel: usize,
        /// Replace existing output files (input files are never overwritten).
        #[arg(long)]
        overwrite: bool,
        /// Name outputs `report.docx.md` instead of `report.md` (avoids collisions).
        #[arg(long)]
        keep_ext: bool,
        #[arg(long, default_value = "embed")]
        images: ImageMode,
        #[arg(long)]
        include_hidden: bool,
    },
    /// Parse → semantic chunking → JSONL.
    Chunk {
        input: PathBuf,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 64)]
        overlap: usize,
        /// Heading levels to split on (comma separated).
        #[arg(long, value_delimiter = ',', default_value = "1,2")]
        heading_levels: Vec<u8>,
        /// Add an `embedding_text` with the heading path prepended.
        #[arg(long)]
        heading_context: bool,
        #[arg(long, default_value = "placeholder")]
        images: ImageMode,
        #[arg(long)]
        include_hidden: bool,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Convert { input, output, from, images, include_hidden } => {
            cmd_convert(input, output, from, images, include_hidden)
        }
        Command::Batch { input, output, parallel, overwrite, keep_ext, images, include_hidden } => {
            cmd_batch(input, output, parallel, overwrite, keep_ext, images, include_hidden)
        }
        Command::Chunk { input, max_tokens, overlap, heading_levels, heading_context, images, include_hidden, output } => {
            let chunker = SemanticChunker { max_tokens, overlap_tokens: overlap, heading_levels, heading_context, images };
            cmd_chunk(input, chunker, include_hidden, output)
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rmt: error: {e}");
            ExitCode::FAILURE
        }
    }
}

type CliResult = Result<(), Box<dyn std::error::Error>>;

fn registry(images: ImageMode, include_hidden: bool) -> ParserRegistry {
    ParserRegistry::with_options(ParseOptions {
        extract_images: images != ImageMode::Omit,
        include_hidden,
        ..ParseOptions::default()
    })
}

fn report(path: &str, doc: &Document) {
    for d in &doc.diagnostics {
        match d.page {
            Some(p) => eprintln!("rmt: {path}: [{}] page {p}: {}", d.code, d.message),
            None => eprintln!("rmt: {path}: [{}] {}", d.code, d.message),
        }
    }
}

fn cmd_convert(
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    from: Option<String>,
    images: ImageMode,
    include_hidden: bool,
) -> CliResult {
    let reg = registry(images, include_hidden);
    let ropts = RenderOptions { images, frontmatter: true };
    let is_stdin = input.is_none() || matches!(&input, Some(p) if p.as_os_str() == "-");
    let (doc, name) = if is_stdin {
        let mut buf = Vec::new();
        std::io::stdin().read_to_end(&mut buf)?;
        (reg.parse_bytes(buf, "stdin", from.as_deref())?, "stdin".to_string())
    } else {
        let p = input.expect("checked");
        if let Some(o) = &output {
            if same_file(&p, o) {
                return Err("output path is the input file".into());
            }
        }
        let doc = match &from {
            Some(ext) => reg.parse_bytes(std::fs::read(&p)?, &p.to_string_lossy(), Some(ext))?,
            None => reg.parse_to_ir(&p)?,
        };
        (doc, p.display().to_string())
    };
    report(&name, &doc);
    let md = MarkdownRenderer::render_with(&doc, &ropts);
    match output {
        Some(path) => write_atomic(&path, md.as_bytes()),
        None => {
            std::io::stdout().write_all(md.as_bytes())?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_batch(
    input: PathBuf,
    output: PathBuf,
    parallel: usize,
    overwrite: bool,
    keep_ext: bool,
    images: ImageMode,
    include_hidden: bool,
) -> CliResult {
    use rayon::prelude::*;

    if parallel > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(parallel).build_global().ok();
    }
    let reg = registry(images, include_hidden);
    let input_abs = std::fs::canonicalize(&input)?;
    std::fs::create_dir_all(&output)?;
    let output_abs = std::fs::canonicalize(&output)?;

    let mut files = Vec::new();
    collect_files(&input_abs, &output_abs, &reg, &mut files)?;
    if files.is_empty() {
        eprintln!("rmt: no supported files under {}", input.display());
        return Ok(());
    }

    // 출력 경로 계획 + 충돌·덮어쓰기 검사 (아무것도 쓰기 전에).
    let mut plan: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut seen: HashMap<PathBuf, PathBuf> = HashMap::new();
    let mut problems: Vec<String> = Vec::new();
    let inputs: std::collections::HashSet<PathBuf> = files.iter().cloned().collect();
    for f in &files {
        let rel = f.strip_prefix(&input_abs).unwrap_or(f);
        let mut out = output_abs.join(rel);
        if keep_ext {
            let name = out.file_name().map(|n| format!("{}.md", n.to_string_lossy())).unwrap_or_default();
            out.set_file_name(name);
        } else {
            out.set_extension("md");
        }
        if let Some(prev) = seen.insert(out.clone(), f.clone()) {
            problems.push(format!("{} and {} both map to {} (use --keep-ext)", prev.display(), f.display(), out.display()));
        }
        if inputs.contains(&out) {
            problems.push(format!("{} would overwrite an input file", out.display()));
        } else if out.exists() && !overwrite {
            problems.push(format!("{} already exists (use --overwrite)", out.display()));
        }
        plan.push((f.clone(), out));
    }
    if !problems.is_empty() {
        for p in &problems {
            eprintln!("rmt: {p}");
        }
        return Err(format!("{} output path problem(s); nothing was written", problems.len()).into());
    }
    eprintln!("rmt: converting {} file(s)...", plan.len());

    let ropts = RenderOptions { images, frontmatter: true };
    let results: Vec<(PathBuf, Result<usize, String>)> = plan
        .par_iter()
        .map(|(src, dst)| {
            let r = (|| -> Result<usize, Box<dyn std::error::Error>> {
                let doc = reg.parse_to_ir(src)?;
                let md = MarkdownRenderer::render_with(&doc, &ropts);
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                write_atomic(dst, md.as_bytes())?;
                Ok(doc.diagnostics.len())
            })();
            (src.clone(), r.map_err(|e| e.to_string()))
        })
        .collect();

    let (mut ok, mut failed, mut diag) = (0usize, 0usize, 0usize);
    for (path, r) in &results {
        match r {
            Ok(n) => {
                ok += 1;
                diag += n;
            }
            Err(e) => {
                failed += 1;
                eprintln!("  FAILED {}: {e}", path.display());
            }
        }
    }
    eprintln!("rmt: done — {ok} ok, {failed} failed, {diag} diagnostic(s) (see `rmt convert` per file)");
    if failed > 0 {
        return Err(format!("{failed} file(s) failed").into());
    }
    Ok(())
}

fn cmd_chunk(input: PathBuf, chunker: SemanticChunker, include_hidden: bool, output: Option<PathBuf>) -> CliResult {
    chunker.validate()?;
    let reg = registry(chunker.images, include_hidden);
    let doc = reg.parse_to_ir(&input)?;
    report(&input.display().to_string(), &doc);
    let chunks = chunker.chunk(&doc)?;
    let mut out = String::new();
    for chunk in &chunks {
        out.push_str(&serde_json::to_string(chunk)?);
        out.push('\n');
    }
    match output {
        Some(p) => {
            if same_file(&input, &p) {
                return Err("output path is the input file".into());
            }
            write_atomic(&p, out.as_bytes())?;
        }
        None => std::io::stdout().write_all(out.as_bytes())?,
    }
    eprintln!("rmt: {} chunk(s)", chunks.len());
    Ok(())
}

// ── 헬퍼 ─────────────────────────────────────────────────────

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// 같은 디렉터리의 임시 파일에 쓴 뒤 이름을 바꾼다 (중간에 실패해도 기존 파일이 반쯤 덮이지 않는다).
fn write_atomic(path: &Path, bytes: &[u8]) -> CliResult {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "out".into());
    let tmp = path.with_file_name(format!(".{name}.rmt-tmp-{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

/// 디렉터리를 재귀 순회하며 지원 파일을 모은다. 심볼릭 링크는 따라가지 않고 출력 디렉터리는 건너뛴다.
fn collect_files(dir: &Path, skip: &Path, reg: &ParserRegistry, out: &mut Vec<PathBuf>) -> CliResult {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.path());
    for entry in entries {
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if path == skip {
                continue;
            }
            collect_files(&path, skip, reg, out)?;
        } else if ft.is_file() && reg.is_supported(&path) {
            // 이전 실행이 남긴 임시 파일은 건너뛴다.
            if path.file_name().is_some_and(|n| n.to_string_lossy().contains(".rmt-tmp-")) {
                continue;
            }
            out.push(path);
        }
    }
    Ok(())
}
