//! 미리 번역한 DXIL.
//!
//! Windows에 들어 있는 셰이더 컴파일러(FXC)는 바이트 내적 명령을 모르고, CPU가 바쁘면 셰이더 하나에 수십 초가
//! 걸리기도 한다. 더 나은 컴파일러(DXC)를 사용자에게 받게 하는 대신, 자주 쓰는 셰이더를 개발할 때 번역해
//! 크레이트에 넣는다. 원본은 [`super::shaders`]가 만드는 WGSL이고 표는 원본의 지문으로 찾는다. 표에 없는
//! 원본은 실행할 때 FXC로 번역한다. 원본이 바뀌었는데 다시 번역하지 않으면 아래 시험이 실패한다.

mod table;

/// 이 원본을 번역한 것이 있으면 돌려준다.
pub fn find(wgsl: &str) -> Option<&'static [u8]> {
    let key = fingerprint(wgsl);
    table::TABLE
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, dxil)| *dxil)
}

/// FNV-1a.
fn fingerprint(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::super::shaders;
    use super::*;
    use crate::program::{Op, Program};
    use crate::weight::{Format, Weight};
    use std::fmt::Write;
    use std::path::Path;

    /// 형상과 무관한 셰이더 전부와, 게이트 순방향 층의 원소별 셰이더.
    fn sources() -> Vec<(&'static str, String)> {
        let w = Weight::from_f32(1, 1, &[1.0]).unwrap();
        let plan = Program::gated_ffn(&w, &w, &w).unwrap().lower();
        let gate = plan
            .stages
            .iter()
            .find_map(|s| match &s.op {
                Op::Map { leaves, code } => Some(shaders::map(leaves, code)),
                _ => None,
            })
            .unwrap();
        vec![
            ("import", shaders::import()),
            ("export", shaders::export()),
            ("rms_norm", shaders::rms_norm()),
            ("gated_silu", gate),
            ("store", shaders::store()),
            ("attend", shaders::attend()),
            ("quantize", shaders::quantize()),
            ("matmul_f32", shaders::matmul(Format::F32)),
            ("matmul_q4k", shaders::matmul(Format::Q4K)),
            ("matmul_q6k", shaders::matmul(Format::Q6K)),
            ("integer_q4k", shaders::integer_matmul(Format::Q4K)),
            ("integer_q6k", shaders::integer_matmul(Format::Q6K)),
        ]
    }

    #[test]
    fn every_common_shader_is_precompiled() {
        for (name, source) in sources() {
            let dxil = find(&source).unwrap_or_else(|| {
                panic!(
                    "the {name} shader changed: rebuild with \
                     `ACE_DXC=<path to dxc> cargo test bake -- --ignored`"
                )
            });
            assert_eq!(&dxil[..4], b"DXBC");
        }
        assert_eq!(table::TABLE.len(), sources().len());
    }

    /// 원본을 다시 번역한다. `ACE_DXC`에 dxc 실행 파일의 경로를 준다.
    #[test]
    #[ignore = "needs the DirectX shader compiler"]
    fn bake() {
        let dxc = std::env::var_os("ACE_DXC").expect("set ACE_DXC to the dxc executable");
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/gpu/dxil");
        let temporary = std::env::temp_dir().join(format!("ace-bake-{}", std::process::id()));
        std::fs::create_dir_all(&temporary).unwrap();
        let mut table = String::from(
            "// `bake` 시험이 만든 파일이다. 손으로 고치지 않는다.\n\n\
             /// 원본 WGSL의 지문과 번역한 결과.\n\
             pub const TABLE: &[(u64, &[u8])] = &[\n",
        );
        for (name, source) in sources() {
            // 바이트 내적은 셰이더 모델 6.4부터 있다. 나머지는 더 오래된 드라이버도 받는 6.0으로 번역한다.
            let integer = source.contains("dot4I8Packed");
            let input = temporary.join(format!("{name}.hlsl"));
            std::fs::write(&input, hlsl(&source, integer)).unwrap();
            let status = std::process::Command::new(&dxc)
                .args(["-nologo", "-T", if integer { "cs_6_4" } else { "cs_6_0" }])
                .args(["-E", "main", "-HV", "2018", "-O3"])
                .args(["-Qstrip_debug", "-Qstrip_reflect", "-Fo"])
                .arg(dir.join(format!("{name}.dxil")))
                .arg(&input)
                .status()
                .unwrap();
            assert!(status.success(), "{name}");
            let key = fingerprint(&source);
            writeln!(
                table,
                "    (0x{key:016x}, include_bytes!(\"{name}.dxil\")),"
            )
            .unwrap();
        }
        table += "];\n";
        std::fs::write(dir.join("table.rs"), table).unwrap();
        std::fs::remove_dir_all(&temporary).unwrap();
    }

    /// 레지스터는 wgpu가 정하는 대로 종류마다 바인딩 순서로 센다.
    fn hlsl(wgsl: &str, integer: bool) -> String {
        use naga::back::hlsl::{BindTarget, Options, PipelineOptions, ShaderModel, Writer};
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        use naga::{AddressSpace, StorageAccess};
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        let mut options = Options {
            shader_model: if integer {
                ShaderModel::V6_4
            } else {
                ShaderModel::V6_0
            },
            fake_missing_bindings: false,
            zero_initialize_workgroup_memory: false,
            restrict_indexing: false,
            force_loop_bounding: false,
            ..Default::default()
        };
        let mut bound: Vec<_> = module
            .global_variables
            .iter()
            .filter_map(|(_, v)| Some((v.binding?, v.space)))
            .collect();
        bound.sort_by_key(|(b, _)| b.binding);
        let mut next = [0; 3];
        for (binding, space) in bound {
            let class = match space {
                AddressSpace::Uniform => 0,
                AddressSpace::Storage { access } if access.contains(StorageAccess::STORE) => 1,
                _ => 2,
            };
            let register = next[class];
            next[class] += 1;
            options.binding_map.insert(
                binding,
                BindTarget {
                    register,
                    ..Default::default()
                },
            );
        }
        let mut out = String::new();
        Writer::new(&mut out, &options, &PipelineOptions::default())
            .write(&module, &info, None)
            .unwrap();
        assert_eq!(out.contains("dot4add_i8packed"), integer);
        out
    }
}
