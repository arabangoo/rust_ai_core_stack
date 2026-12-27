//! 시험용 자식 프로세스가 죽거나 멈추거나 엉뚱한 답을 해도 엔진이 CPU로 계산을 마치는지 본다.
//!
//! 자기 자신을 자식으로 띄워야 하므로 표준 시험 틀을 쓰지 않는다.

mod common;
use common::*;
use rust_adaptive_compute_engine::*;
use std::time::{Duration, Instant};

const FAULT: &str = "ACE_TEST_FAULT";

fn main() {
    if std::env::var_os("ACE_PROBE_CHILD").is_some() {
        match std::env::var(FAULT).as_deref() {
            Ok("abort") => std::process::abort(),
            Ok("hang") => std::thread::sleep(Duration::from_secs(60)),
            Ok("silent") => return,
            Ok("absent") => {
                println!("failed\tno adapter");
                std::process::exit(1);
            }
            _ => {}
        }
    }
    probe_hook();

    let dir = std::env::temp_dir().join(format!("ace-probe-test-{}", std::process::id()));
    let backend = if cfg!(windows) {
        Backend::Dx12
    } else if cfg!(target_os = "macos") {
        Backend::Metal
    } else {
        Backend::Vulkan
    };
    let build = |timeout| {
        Engine::builder()
            .backends(&[backend])
            .cache_dir(Some(dir.clone()))
            .gpu_timeout(timeout)
            .build()
    };
    // 바쁜 PC에서는 프로세스가 죽는 데도 1초가 넘게 걸린다. 멈춘 자식에만 짧은 제한을 둔다.
    for (fault, message, remembered, limit) in [
        ("abort", "died", true, 30),
        ("hang", "did not finish", true, 1),
        ("silent", "not a probe", false, 30),
        ("absent", "no adapter", false, 30),
    ] {
        let limit = Duration::from_secs(limit);
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: 이 시험은 스레드를 만들기 전에 환경 변수를 바꾼다.
        unsafe { std::env::set_var(FAULT, fault) };
        let start = Instant::now();
        let engine = build(limit);
        assert!(
            start.elapsed() < limit + Duration::from_secs(20),
            "{fault} took too long"
        );
        assert_eq!(engine.gpu_name(), None);
        let why = engine.probe_reports()[0].failure.clone().unwrap();
        assert!(why.contains(message), "{fault}: {why}");
        works(&engine);

        // 장치 탓인 실패만 기억해 다음 엔진이 다시 겪지 않게 한다.
        let why = build(limit).probe_reports()[0].failure.clone().unwrap();
        assert_eq!(why.contains("remembered"), remembered, "{fault}: {why}");
        println!("{fault}: ok");
    }

    // 정상 시험은 결과가 저장되고, 저장한 장치 이름이 다르면 다시 시험한다.
    let _ = std::fs::remove_dir_all(&dir);
    // SAFETY: 위와 같다. 앞에서 만든 엔진의 작업은 모두 끝났다.
    unsafe { std::env::remove_var(FAULT) };
    let engine = build(Duration::from_secs(60));
    println!("healthy probe: {:?}", engine.probe_reports());
    works(&engine);
    if engine.gpu_name().is_some() {
        let file = dir.join("probe.txt");
        let text = std::fs::read_to_string(&file).unwrap();
        let adapter = engine.probe_reports()[0].adapter.clone();
        assert!(text.contains(&adapter));
        std::fs::write(&file, text.replace(&adapter, "an older driver")).unwrap();
        assert!(build(Duration::from_secs(60)).gpu_name().is_some());
        assert!(std::fs::read_to_string(&file).unwrap().contains(&adapter));
        println!("driver change: ok");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn works(engine: &Engine) {
    let mut rng = Rng(9);
    let w = rng.weight(Format::Q4K, 256, 20);
    let kernel = engine
        .compile(&Program::matmul(&w.weight).unwrap())
        .unwrap();
    let x = rng.values(30 * 256);
    let mut out = vec![0.0; 30 * 20];
    kernel.run(&x, &mut out).unwrap();
    assert!(relative_error(&out, &w.matmul(&widen(&x))) < 2e-2);
}
