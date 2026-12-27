//! 엔진이 별도 프로세스로 띄우는 GPU 시험. 직접 실행하면 이 PC에서 무엇을 쓸 수 있는지 보여 준다.

use rust_adaptive_compute_engine::{Engine, probe_hook};

fn main() {
    probe_hook();
    // 저장한 결과를 쓰지 않고 지금 상태를 새로 잰다.
    let engine = Engine::builder().cache_dir(None).build();
    for r in engine.probe_reports() {
        let result = r.failure.as_deref().unwrap_or("ok");
        println!("{:?}: {result}\n  {}", r.backend, r.adapter);
        if r.failure.is_none() {
            let kernels = if r.integer { "8-bit integer" } else { "f32" };
            println!("  fast precision runs on {kernels} kernels");
        }
    }
    println!("using: {}", engine.gpu_name().unwrap_or("CPU only"));
}
