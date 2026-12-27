//! GPU를 열기 전에 별도 프로세스에서 먼저 시험한다.
//!
//! 일부 드라이버는 장치를 만드는 도중 프로세스를 종료시킨다. 그 충돌은 `Result`로 잡을 수 없으므로
//! 죽어도 되는 프로세스에서 먼저 겪는다.

use crate::backend::cpu::{CpuRegion, Precision};
use crate::backend::gpu::{Gpu, GpuRegion, REVISION, adapter};
use crate::error::{Error, Result};
use crate::program::{Attention, Binary, Program, ProgramBuilder, Unary};
use crate::region::{Region, Stateful};
use crate::sequence::Sequence;
use crate::store;
use crate::weight::{Format, Weight};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// 자식 프로세스에 시험할 백엔드를 알려 주는 환경 변수.
const CHILD: &str = "ACE_PROBE_CHILD";
/// 실패한 백엔드를 다시 시험하기까지의 시간. 드라이버를 고쳤을 수 있다.
const RETRY_AFTER: u64 = 7 * 24 * 3600;
/// 이보다 오래된 시도 표식은 그 프로세스가 죽었다는 증거로 본다.
const STALE_MARK: u64 = 60;
/// 자식이 스스로 포기하는 시간. 제한 시간은 부모가 재고, 이것은 부모가 먼저 사라졌을 때만 쓰인다.
const CHILD_LIMIT: Duration = Duration::from_secs(600);

static HOOKED: AtomicBool = AtomicBool::new(false);

/// GPU에 접근하는 경로.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    Dx12,
    Vulkan,
    Metal,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Dx12 => "dx12",
            Backend::Vulkan => "vulkan",
            Backend::Metal => "metal",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        [Backend::Dx12, Backend::Vulkan, Backend::Metal]
            .into_iter()
            .find(|b| b.name() == name)
    }

    fn wgpu(self) -> wgpu::Backends {
        match self {
            Backend::Dx12 => wgpu::Backends::DX12,
            Backend::Vulkan => wgpu::Backends::VULKAN,
            Backend::Metal => wgpu::Backends::METAL,
        }
    }

    /// 이 운영체제에서 시도할 순서.
    pub(crate) fn defaults() -> Vec<Self> {
        if cfg!(windows) {
            vec![Backend::Dx12, Backend::Vulkan]
        } else if cfg!(any(target_os = "macos", target_os = "ios")) {
            vec![Backend::Metal]
        } else {
            vec![Backend::Vulkan]
        }
    }
}

/// `main`의 첫 줄에서 부른다. 이 프로세스가 GPU 시험용으로 실행된 것이면 시험만 하고 끝낸다.
///
/// 부르지 않으면 같은 폴더에 `ace-probe` 실행 파일이 있어야 한다. 둘 다 없으면 엔진은 GPU를 쓰지 않는다.
pub fn probe_hook() {
    HOOKED.store(true, Ordering::Relaxed);
    let Some(name) = std::env::var_os(CHILD) else {
        return;
    };
    let result = name
        .to_str()
        .and_then(Backend::parse)
        .ok_or_else(|| Error::Unsupported("unknown backend".into()))
        .and_then(child);
    let mut out = std::io::stdout().lock();
    let _ = match &result {
        Ok(()) => writeln!(out, "ok"),
        Err(e) => writeln!(out, "failed\t{}", store::line(&e.to_string())),
    };
    let _ = out.flush();
    std::process::exit(i32::from(result.is_err()));
}

fn child(backend: Backend) -> Result<()> {
    let adapter = adapter(backend.wgpu(), software())?;
    println!("adapter\t{}", identity(&adapter.get_info()));
    let _ = std::io::stdout().flush();
    let gpu = Gpu::open(&adapter, CHILD_LIMIT, true)?;
    self_test(&gpu, Precision::Exact)?;
    // 정수 커널이 안 되는 것은 GPU를 버릴 이유가 아니다. FP32 커널로 계산하면 된다.
    let integer = self_test(&gpu, Precision::Fast).and_then(|()| match forced_integer() {
        Some(wanted) => Ok(wanted),
        None => integer_is_faster(&gpu),
    });
    println!("integer\t{}", matches!(integer, Ok(true)));
    if forced_integer() == Some(true) {
        integer?;
    }
    // 실패한 시험이 장치를 망가뜨렸으면 FP32 커널도 믿을 수 없다.
    gpu.check()
}

/// 시험할 때 정수 커널을 쓰거나 쓰지 않게 강제한다.
fn forced_integer() -> Option<bool> {
    match std::env::var("ACE_GPU_INTEGER").ok()?.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

/// 바이트 내적 명령이 없는 장치는 그것을 흉내 내느라 FP32보다 느릴 수 있다. 재서 고른다.
fn integer_is_faster(gpu: &Arc<Gpu>) -> Result<bool> {
    const ROWS: usize = 128;
    let mut next = noise();
    let program = Program::matmul(&weight(Format::Q4K, 2048, 2048, &mut next)?)?;
    let x: Vec<f32> = (0..ROWS * 2048).map(|_| next()).collect();
    let mut y = vec![0.0; ROWS * 2048];
    let mut best = |precision| -> Result<Duration> {
        let region = GpuRegion::new(gpu, program.lower(), precision, usize::MAX)?;
        let mut best = Duration::MAX;
        // 첫 실행에는 버퍼를 만드는 시간이 섞인다. 가장 빠른 값만 쓰므로 따로 버리지 않는다.
        for _ in 0..8 {
            best = best.min(region.run(&x, &mut y)?.execute);
        }
        Ok(best)
    };
    Ok(best(Precision::Fast)? < best(Precision::Exact)?)
}

/// 소프트웨어 래스터라이저를 허용할지. CI처럼 GPU가 없는 곳에서 GPU 경로를 시험할 때만 켠다.
fn software() -> bool {
    std::env::var_os("ACE_ALLOW_SOFTWARE").is_some_and(|v| v == "1")
}

/// 저장한 결과를 다시 써도 되는지 가르는 이름. 드라이버가 바뀌면 달라진다.
fn identity(info: &wgpu::AdapterInfo) -> String {
    store::line(&format!(
        "{} | {} {} | {:?} | {} r{REVISION}",
        info.name,
        info.driver,
        info.driver_info,
        info.backend,
        env!("CARGO_PKG_VERSION")
    ))
}

/// -1에서 1까지의 난수.
fn noise() -> impl FnMut() -> f32 {
    let mut seed = 1u32;
    move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

fn weight(
    format: Format,
    inputs: usize,
    outputs: usize,
    next: &mut impl FnMut() -> f32,
) -> Result<Weight> {
    let data: Vec<u8> = (0..format.row_bytes(inputs) * outputs / 4 + 1)
        .flat_map(|_| match format {
            Format::F32 => next().to_le_bytes(),
            _ => next().to_bits().rotate_left(9).to_le_bytes(),
        })
        .take(format.row_bytes(inputs) * outputs)
        .collect();
    Weight::new(format, inputs, outputs, tame(format, data))
}

/// 모든 셰이더 종류를 CPU 계산과 비교한다.
fn self_test(gpu: &Arc<Gpu>, precision: Precision) -> Result<()> {
    let mut next = noise();
    let mut weight = |format, inputs, outputs| weight(format, inputs, outputs, &mut next);
    let tolerance = match precision {
        Precision::Exact => 1e-4,
        // 앞 단계의 미세한 차이로 반올림이 갈리는 원소가 있다.
        Precision::Fast => 1e-3,
    };
    // 내부 차원이 크면 오류 없이 틀린 답을 내는 장치가 알려져 있어 큰 형상도 넣는다.
    let mut programs: Vec<(Program, usize)> = vec![];
    for (format, inputs, outputs) in [
        (Format::Q4K, 10_240, 40),
        (Format::Q6K, 10_240, 40),
        (Format::F32, 300, 300),
    ] {
        programs.push((Program::matmul(&weight(format, inputs, outputs)?)?, 17));
    }
    let mut b = ProgramBuilder::new(512);
    let x = b.input();
    let n = b.rms_norm(x, 1e-6)?;
    let gain = b.constant((0..512).map(|i| 1.0 + i as f32 / 512.0).collect::<Vec<_>>());
    let n = b.binary(Binary::Mul, n, gain)?;
    let g = b.matmul(n, &weight(Format::Q4K, 512, 768)?)?;
    let u = b.matmul(n, &weight(Format::Q6K, 512, 768)?)?;
    let g = b.unary(Unary::Silu, g)?;
    let h = b.binary(Binary::Mul, g, u)?;
    let d = b.matmul(h, &weight(Format::Q4K, 768, 512)?)?;
    let out = b.binary(Binary::Add, d, x)?;
    programs.push((b.finish(out)?, 33));
    let mut b = ProgramBuilder::new(256);
    let x = b.input();
    let q = b.matmul(x, &weight(Format::F32, 256, 512)?)?;
    let q = b.grouped_rms_norm(q, 4, 1e-6)?;
    let kv = b.matmul(x, &weight(Format::F32, 256, 256)?)?;
    let shape = Attention {
        heads: 4,
        kv_heads: 2,
        rotary_base: Some(10_000.0),
    };
    let out = b.attention(q, kv, kv, shape)?;
    programs.push((b.finish(out)?, 190));

    for (i, (program, rows)) in programs.iter().enumerate() {
        let x: Vec<f32> = (0..rows * program.input_width())
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();
        let mut want = vec![0.0; rows * program.output_width()];
        let mut got = want.clone();
        // 어텐션은 이어서 부를 때 다른 경로를 지난다. 홀수 자리에서 한 번 끊는다.
        let first = rows / 4 * 2 + 1;
        let (iw, ow) = (program.input_width(), program.output_width());
        let cpu = CpuRegion::new(program.lower(), precision);
        let gpu = GpuRegion::new(gpu, program.lower(), precision, usize::MAX)?;
        for (region, out) in [(&cpu as &dyn Stateful, &mut want), (&gpu, &mut got)] {
            let mut memories = Sequence::new(0, &program.lower().memories).memories;
            let (a, b) = out.split_at_mut(first * ow);
            region.advance(&x[..first * iw], a, &mut memories, 0)?;
            region.advance(&x[first * iw..], b, &mut memories, first)?;
        }
        let (mut error, mut size) = (0f64, 0f64);
        for (a, b) in got.iter().zip(&want) {
            error += f64::from(a - b).powi(2);
            size += f64::from(*b).powi(2);
        }
        let relative = (error / size).sqrt();
        if relative.is_nan() || relative >= tolerance {
            return Err(Error::Unsupported(format!(
                "wrong answer in self test {i} ({precision:?}): relative error {relative:e}"
            )));
        }
    }
    Ok(())
}

/// 난수 바이트의 배율만 정상 크기로 바꾼다.
fn tame(format: Format, mut data: Vec<u8>) -> Vec<u8> {
    let (len, scales): (usize, &[usize]) = match format {
        Format::F32 => return data,
        Format::Q4K => (144, &[0, 2]),
        Format::Q6K => (210, &[208]),
    };
    for block in data.chunks_exact_mut(len) {
        for &at in scales {
            block[at..at + 2].copy_from_slice(&half::f16::from_f32(1e-3).to_le_bytes());
        }
    }
    data
}

/// 백엔드 하나를 시도한 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    pub backend: Backend,
    /// 장치 이름과 드라이버. 알아내기 전에 실패하면 비어 있다.
    pub adapter: String,
    /// [`Precision::Fast`]를 GPU에서도 8비트 정수로 계산하는지. 아니면 GPU 쪽은 FP32로 계산한다.
    pub integer: bool,
    /// 쓰지 않는 이유. 통과했으면 `None`이다.
    pub failure: Option<String>,
}

/// GPU를 찾고 여는 방법.
#[derive(Debug, Clone)]
pub(crate) struct Settings {
    pub backends: Vec<Backend>,
    /// 시험용으로 띄울 실행 파일과 인자. 비어 있으면 이 프로그램이나 곁의 `ace-probe`를 찾는다.
    pub command: Vec<OsString>,
    pub timeout: Duration,
}

/// 시험을 통과한 첫 백엔드를 연다. 시도한 결과는 순서대로 `reports`에 남긴다.
pub(crate) fn open(
    settings: &Settings,
    dir: Option<&Path>,
    reports: &mut Vec<ProbeReport>,
) -> Option<Arc<Gpu>> {
    for &backend in &settings.backends {
        let mut report = ProbeReport {
            backend,
            adapter: String::new(),
            integer: false,
            failure: None,
        };
        let opened = open_one(backend, settings, dir, &mut report);
        // 이유만 적는다. 자식이 보낸 글에는 오류 종류가 이미 들어 있다.
        report.failure = opened.as_ref().err().map(|e| match e {
            Error::Unsupported(why) => why.clone(),
            e => e.to_string(),
        });
        reports.push(report);
        if let Ok(gpu) = opened {
            return Some(gpu);
        }
    }
    None
}

fn open_one(
    backend: Backend,
    settings: &Settings,
    dir: Option<&Path>,
    report: &mut ProbeReport,
) -> Result<Arc<Gpu>> {
    let file = dir.map(|d| d.join("probe.txt"));
    let mut stored = file.as_deref().map(store::read).unwrap_or_default();
    if let (Some(dir), Some(file)) = (dir, &file)
        && take_stale_marks(dir, backend)
    {
        let entry = entry(
            backend,
            "",
            false,
            Some("the process died while opening this backend"),
        );
        store::merge(file, &BTreeMap::from([entry.clone()]));
        stored.extend([entry]);
    }
    let known = stored.get(backend.name()).and_then(|v| Stored::parse(v));
    if let Some(Stored {
        failure: Some(why),
        adapter,
        at,
        ..
    }) = &known
        && store::now().saturating_sub(*at) < RETRY_AFTER
    {
        report.adapter.clone_from(adapter);
        return Err(Error::Unsupported(format!(
            "{why} (remembered; delete the probe cache to retry)"
        )));
    }
    let mut passed = known
        .filter(|k| k.failure.is_none())
        .map(|k| (k.adapter, k.integer));
    // 저장한 결과가 지금 드라이버의 것이 아니면 한 번 더 시험한다.
    loop {
        let expected = match passed.take() {
            Some((adapter, integer)) => {
                report.integer = integer;
                adapter
            }
            None => {
                let result = run_probe(backend, settings, report);
                // 시험할 장치나 프로그램이 없던 것은 장치의 문제가 아니므로 기억하지 않는다.
                if let Some(file) = &file
                    && !matches!(result, Err(ProbeError::NotRun(_)))
                {
                    let failure = result.as_ref().err().map(ToString::to_string);
                    store::merge(
                        file,
                        &BTreeMap::from([entry(
                            backend,
                            &report.adapter,
                            report.integer,
                            failure.as_deref(),
                        )]),
                    );
                }
                result.map_err(|e| Error::Unsupported(e.to_string()))?;
                report.adapter.clone()
            }
        };
        let adapter = adapter(backend.wgpu(), software())?;
        let found = identity(&adapter.get_info());
        if found != expected {
            if report.adapter == expected && !expected.is_empty() {
                return Err(Error::Unsupported(
                    "the adapter changed between the probe and opening it".into(),
                ));
            }
            continue;
        }
        report.adapter = found;
        let mark = dir.map(|d| Mark::set(d, backend));
        let gpu = Gpu::open(&adapter, settings.timeout, report.integer);
        drop(mark);
        return gpu;
    }
}

struct Stored {
    at: u64,
    adapter: String,
    integer: bool,
    failure: Option<String>,
}

/// 저장 형식은 `시각;장치;정수 커널;실패 이유`다. 통과했으면 이유가 비어 있다.
fn entry(
    backend: Backend,
    adapter: &str,
    integer: bool,
    failure: Option<&str>,
) -> (String, String) {
    let clean = |s: &str| store::line(s).replace(';', ",");
    let value = format!(
        "{};{};{integer};{}",
        store::now(),
        clean(adapter),
        clean(failure.unwrap_or(""))
    );
    (backend.name().to_owned(), value)
}

impl Stored {
    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.splitn(4, ';');
        let (at, adapter) = (parts.next()?.parse().ok()?, parts.next()?);
        let (integer, failure) = (parts.next()?.parse().ok()?, parts.next()?);
        Some(Self {
            at,
            adapter: adapter.to_owned(),
            integer,
            failure: (!failure.is_empty()).then(|| failure.to_owned()),
        })
    }
}

/// 본 프로세스에서 장치를 여는 동안만 존재하는 파일. 남아 있으면 여는 도중 죽은 것이다.
struct Mark(PathBuf);

impl Mark {
    fn set(dir: &Path, backend: Backend) -> Self {
        let path = dir.join(format!("opening-{}-{}", backend.name(), std::process::id()));
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(&path, store::now().to_string());
        Self(path)
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn take_stale_marks(dir: &Path, backend: Backend) -> bool {
    let prefix = format!("opening-{}-", backend.name());
    let mut found = false;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if !entry.file_name().to_string_lossy().starts_with(&prefix) {
            continue;
        }
        let written = std::fs::read_to_string(entry.path())
            .ok()
            .and_then(|t| t.parse().ok())
            .unwrap_or(0);
        // 최근 표식은 다른 프로세스가 지금 여는 중일 수 있다.
        if store::now().saturating_sub(written) >= STALE_MARK {
            found |= std::fs::remove_file(entry.path()).is_ok();
        }
    }
    found
}

#[derive(Debug)]
enum ProbeError {
    NotRun(String),
    Failed(String),
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (ProbeError::NotRun(m) | ProbeError::Failed(m)) = self;
        f.write_str(m)
    }
}

fn default_program() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    if HOOKED.load(Ordering::Relaxed) {
        return Some(exe);
    }
    let sibling = exe.with_file_name(format!("ace-probe{}", std::env::consts::EXE_SUFFIX));
    sibling.is_file().then_some(sibling)
}

fn run_probe(
    backend: Backend,
    settings: &Settings,
    report: &mut ProbeReport,
) -> std::result::Result<(), ProbeError> {
    let not_run = |m: String| ProbeError::NotRun(m);
    let (program, args) = match settings.command.split_first() {
        Some((program, args)) => (PathBuf::from(program), args),
        None => (
            default_program().ok_or_else(|| {
                not_run("no probe is available: call probe_hook() first in main, ship ace-probe next to the program, or set probe_program".into())
            })?,
            &[][..],
        ),
    };
    let mut command = Command::new(&program);
    #[cfg(windows)]
    {
        // 콘솔이 없는 프로그램이 띄워도 창이 뜨지 않게 한다.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(&mut command, CREATE_NO_WINDOW);
    }
    let mut child = command
        .args(args)
        .env(CHILD, backend.name())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| not_run(format!("cannot start {}: {e}", program.display())))?;
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if start.elapsed() < settings.timeout => {
                std::thread::sleep(Duration::from_millis(10))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let mut text = String::new();
    // 출력은 몇 줄뿐이라 파이프가 차서 자식이 멈추는 일은 없다.
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut text);
    }
    let field = |name: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix('\t'))
    };
    report.adapter = field("adapter").unwrap_or_default().to_owned();
    report.integer = field("integer") == Some("true");
    let failed = |m: String| Err(ProbeError::Failed(m));
    match status {
        None => failed(format!(
            "the probe did not finish within {:?}",
            settings.timeout
        )),
        Some(s) if s.success() && text.lines().any(|l| l == "ok") && !report.adapter.is_empty() => {
            Ok(())
        }
        Some(s) => match field("failed") {
            // 장치를 찾지 못했다. 빨리 끝나는 일이고, 기억하면 드라이버를 설치해도 한동안 쓰지 못한다.
            Some(why) if report.adapter.is_empty() => Err(not_run(why.to_owned())),
            Some(why) => failed(why.to_owned()),
            None if s.success() => Err(not_run(format!("{} is not a probe", program.display()))),
            None => failed(format!("the probe process died ({s})")),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_results_round_trip() {
        let (_, v) = entry(Backend::Dx12, "Iris; Xe\n1", false, Some("died\t(1)"));
        let s = Stored::parse(&v).unwrap();
        assert_eq!(
            (s.adapter.as_str(), s.failure.as_deref()),
            ("Iris, Xe 1", Some("died (1)"))
        );
        let (_, v) = entry(Backend::Dx12, "a", true, None);
        let s = Stored::parse(&v).unwrap();
        assert_eq!((s.integer, s.failure), (true, None));
        assert!(Stored::parse("garbage").is_none());
    }

    #[test]
    fn only_old_marks_count_as_crashes() {
        let dir = std::env::temp_dir().join(format!("ace-marks-{}", std::process::id()));
        let mark = Mark::set(&dir, Backend::Vulkan);
        assert!(!take_stale_marks(&dir, Backend::Vulkan));
        std::fs::write(&mark.0, "1").unwrap();
        assert!(!take_stale_marks(&dir, Backend::Dx12));
        assert!(take_stale_marks(&dir, Backend::Vulkan));
        assert!(!take_stale_marks(&dir, Backend::Vulkan));
        drop(mark);
        let _ = std::fs::remove_dir(&dir);
    }
}
