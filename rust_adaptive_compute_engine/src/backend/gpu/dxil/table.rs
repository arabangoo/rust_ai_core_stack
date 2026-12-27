// `bake` 시험이 만든 파일이다. 손으로 고치지 않는다.

/// 원본 WGSL의 지문과 번역한 결과.
pub const TABLE: &[(u64, &[u8])] = &[
    (0x74df6f3539b768f1, include_bytes!("import.dxil")),
    (0x97856b6612a0a402, include_bytes!("export.dxil")),
    (0xe950332b9ce7df0c, include_bytes!("rms_norm.dxil")),
    (0x23ef9aa58d547bfd, include_bytes!("gated_silu.dxil")),
    (0x8b7e33573adb20dc, include_bytes!("store.dxil")),
    (0x993456404ebc79cb, include_bytes!("attend.dxil")),
    (0x8ceccca0c496ed53, include_bytes!("quantize.dxil")),
    (0x925fb55478a90200, include_bytes!("matmul_f32.dxil")),
    (0x012c639a13dd5e47, include_bytes!("matmul_q4k.dxil")),
    (0x4af9f00b64146f21, include_bytes!("matmul_q6k.dxil")),
    (0xc910e1765b7fc0e8, include_bytes!("integer_q4k.dxil")),
    (0x1de90b528e6f009c, include_bytes!("integer_q6k.dxil")),
];
