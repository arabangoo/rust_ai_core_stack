//! WGSL 생성.
//!
//! GPU 안의 값은 모두 `[열][행 4개 묶음]`으로 전치해 둔다. 타일 하나가 행 16개를 연속으로 읽는다.
//!
//! Windows에서는 대부분 이 원본을 미리 번역한 DXIL을 실행한다([`super::dxil`]). 원본을 고치면 다시 번역해야 한다.
//! 바인딩은 읽는 버퍼, 쓰는 버퍼, 파라미터 순서로 적는다.
//!
//! 반복 횟수를 일부러 유니폼에서 읽는다. 상수로 적으면 Windows 기본 컴파일러(FXC)가 반복문을
//! 모두 펼치느라 컴파일이 몇 분이 지나도 끝나지 않는다. 결과도 전치 배치로 곧장 써서 배열을
//! 동적 번호로 읽는 코드를 만들지 않는다. 그 코드도 FXC를 멈추게 한다.

use crate::program::{Binary, Instr, Leaf, Unary};
use crate::sequence::CHUNK;
use crate::weight::Format;
use std::fmt::Write;

/// 행렬 곱 작업 묶음의 스레드 수.
pub const THREADS: usize = 128;
/// 스레드 하나가 맡는 출력 수.
const COLUMNS: usize = 2;
/// 작업 묶음 하나가 맡는 출력 수.
pub const GROUP_OUTPUTS: usize = THREADS * COLUMNS;
/// 정수 행렬 곱에서 작업 묶음 하나가 맡는 출력 수. 스레드마다 출력 하나다.
pub const INTEGER_OUTPUTS: usize = 128;
/// 정수 행렬 곱에서 작업 묶음 하나가 맡는 행 수.
pub const INTEGER_ROWS: usize = 32;
/// 양자화 셰이더의 스레드 수.
pub const QUANTIZE_THREADS: usize = 64;
/// 양자화한 입력에 딸린 값의 수. 블록마다 배율 하나와, 32개씩 더해 배율을 곱한 값 여덟이다.
pub const SIDE: usize = 9;
/// 어텐션에서 작업 묶음 하나가 맡는 행 수.
pub const ATTEND_ROWS: usize = 16;
/// 원소별 셰이더의 스레드 수.
pub const MAP_THREADS: usize = 256;

const PARAMS: &str =
    "struct P { m: u32, mp4: u32, n: u32, k: u32, kb: u32, c4: u32, c8: u32, eps: f32 }\n";

/// 가중치 블록 하나의 32비트 낱말 수.
pub fn block_words(format: Format) -> usize {
    match format {
        Format::F32 => 256,
        Format::Q4K => 36,
        // 210바이트에 2바이트를 덧붙여 낱말 경계에 맞춘다.
        Format::Q6K => 53,
    }
}

pub fn matmul(format: Format) -> String {
    let mut s = String::from(PARAMS);
    let words = block_words(format);
    s += "@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> t: array<vec4<f32>, 1024>;
";
    if format == Format::Q4K {
        // 묶음 번호 `2 * half + odd`에서 이동량을 구하면 안 된다. `8 * ((2 * half + 1) & 3)`을
        // 최적화한 FXC 코드가 24 대신 8을 낸다(Intel 30.0.100.9836에서 확인).
        s += "fn scale_min(half: u32, s: u32, h: vec4<u32>) -> vec2<f32> {
  let d = unpack2x16float(h.x);
  let x = (h.y >> s) & 255u; let y = (h.z >> s) & 255u; let z = (h.w >> s) & 255u;
  let low = vec2<u32>(x & 63u, y & 63u);
  let high = vec2<u32>((z & 15u) | ((x >> 6u) << 4u), (z >> 4u) | ((y >> 6u) << 4u));
  return d * vec2<f32>(select(high, low, half < 2u));
}
";
    }
    s += "fn bytes(x: u32, s: u32, mask: u32) -> vec4<u32> {
  return (vec4<u32>(x, x >> 8u, x >> 16u, x >> 24u) >> vec4<u32>(s)) & vec4<u32>(mask);
}
";
    let _ = writeln!(
        s,
        "@compute @workgroup_size({THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{"
    );
    for i in 0..COLUMNS {
        let _ = writeln!(
            s,
            "  let o{i} = g.x * {GROUP_OUTPUTS}u + l + {}u; let n{i} = min(o{i}, p.n - 1u);",
            i * THREADS
        );
        for q in 0..4 {
            let _ = writeln!(s, "  var s{i}{q} = vec4<f32>(0.0);");
        }
    }
    let _ = writeln!(
        s,
        "  for (var b = 0u; b < p.kb; b++) {{
    for (var e = l; e < p.c4 * 256u; e += {THREADS}u) {{
      let k = b * 256u + e / 4u;
      if (k < p.k) {{ t[e] = a[k * p.mp4 + g.y * 4u + e % 4u]; }} else {{ t[e] = vec4<f32>(0.0); }}
    }}
    workgroupBarrier();"
    );
    for i in 0..COLUMNS {
        let _ = writeln!(s, "    let b{i} = (n{i} * p.kb + b) * {words}u;");
    }
    // 원소 네 개짜리 가중치 `v`를 타일의 `at`번째부터 네 줄에 곱해 더한다.
    let accumulate = |s: &mut String, pairs: &[(&str, &str)]| {
        for (y, axis) in ["x", "y", "z", "w"].iter().enumerate() {
            for q in 0..4 {
                *s += "        {";
                for (at, _) in pairs {
                    let _ = write!(s, " let t{at} = t[({at} + {y}u) * 4u + {q}u];");
                }
                for i in 0..COLUMNS {
                    let sum: Vec<String> = pairs
                        .iter()
                        .map(|(at, v)| format!("t{at} * {v}{i}.{axis}"))
                        .collect();
                    let _ = write!(s, " s{i}{q} += {};", sum.join(" + "));
                }
                *s += " }\n";
            }
        }
    };
    match format {
        Format::Q4K => {
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "    let h{i} = vec4<u32>(w[b{i}], w[b{i} + 1u], w[b{i} + 2u], w[b{i} + 3u]);"
                );
            }
            s += "    for (var j = 0u; j < p.c4; j++) {\n      let shift = select(0u, 16u, j == 1u || j == 3u);\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "      let x{i} = scale_min(j, shift, h{i}); let y{i} = scale_min(j, shift + 8u, h{i});"
                );
            }
            s += "      for (var r = 0u; r < p.c8; r++) {\n        let e = j * 64u + r * 4u; let f = e + 32u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let q{i} = w[b{i} + 4u + j * 8u + r];
        let u{i} = x{i}.x * vec4<f32>(bytes(q{i}, 0u, 15u)) - x{i}.y;
        let v{i} = y{i}.x * vec4<f32>(bytes(q{i}, 4u, 15u)) - y{i}.y;"
                );
            }
            accumulate(&mut s, &[("e", "u"), ("f", "v")]);
            s += "      }\n    }\n";
        }
        Format::Q6K => {
            for i in 0..COLUMNS {
                let _ = writeln!(s, "    let d{i} = unpack2x16float(w[b{i} + 52u]).x;");
            }
            s += "    for (var j = 0u; j < p.c4 / 2u; j++) {
      for (var r = 0u; r < p.c8; r++) {
        let e = j * 128u + r * 4u; let f = e + 32u; let g1 = e + 64u; let h1 = e + 96u; let z = e / 16u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let l{i} = w[b{i} + j * 16u + r]; let m{i} = w[b{i} + j * 16u + 8u + r]; let hi{i} = w[b{i} + 32u + j * 8u + r];"
                );
                for (name, low, shift, high, offset) in [
                    ("u", "l", 0, 0, 0),
                    ("v", "m", 0, 2, 2),
                    ("x", "l", 4, 4, 4),
                    ("y", "m", 4, 6, 6),
                ] {
                    let _ = writeln!(
                        s,
                        "        let {name}s{i} = z + {offset}u; let {name}c{i} = f32(extractBits(bitcast<i32>(w[b{i} + 48u + {name}s{i} / 4u]), 8u * ({name}s{i} % 4u), 8u)) * d{i};
        let {name}{i} = {name}c{i} * (vec4<f32>(bytes({low}{i}, {shift}u, 15u) | (bytes(hi{i}, {high}u, 3u) << vec4<u32>(4u))) - 32.0);"
                    );
                }
            }
            accumulate(&mut s, &[("e", "u"), ("f", "v"), ("g1", "x"), ("h1", "y")]);
            s += "      }\n    }\n";
        }
        Format::F32 => {
            s += "    for (var j = 0u; j < p.c8 * 8u; j++) {\n        let e = j * 4u;\n";
            for i in 0..COLUMNS {
                let _ = writeln!(
                    s,
                    "        let u{i} = bitcast<vec4<f32>>(vec4<u32>(w[b{i} + e], w[b{i} + e + 1u], w[b{i} + e + 2u], w[b{i} + e + 3u]));"
                );
            }
            accumulate(&mut s, &[("e", "u")]);
            s += "    }\n";
        }
    }
    s += "    workgroupBarrier();\n  }\n";
    for i in 0..COLUMNS {
        let _ = write!(s, "  if (o{i} < p.n) {{ let o = o{i} * p.mp4 + g.y * 4u;");
        for q in 0..4 {
            let _ = write!(s, " c[o + {q}u] = s{i}{q};");
        }
        s += " }\n";
    }
    s += "}\n";
    s
}

/// 입력을 256개마다 배율 하나를 갖는 8비트 정수로 줄인다. CPU의 정수 커널과 같은 산술이다.
///
/// 스레드 하나가 블록 하나를 행 네 개만큼 맡는다.
pub fn quantize() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> q: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> side: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size({QUANTIZE_THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let i = g.x * {QUANTIZE_THREADS}u + l;
  if (i >= p.kb * p.mp4) {{ return; }}
  let b = i / p.mp4; let r = i % p.mp4;
  var top = vec4<f32>(0.0); var odd = vec4<u32>(0u);
  for (var e = 0u; e < p.c8 * 32u; e++) {{
    let v = x[(b * 256u + e) * p.mp4 + r];
    top = max(top, abs(v));
    odd |= vec4<u32>((bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) == vec4<u32>(0x7f800000u));
  }}
  let inverse = select(vec4<f32>(0.0), 127.0 / top, top > vec4<f32>(0.0));
  // 유한하지 않은 입력은 정수로 나타낼 수 없다. 배율로 흘려보내 결과가 NaN이 되게 한다.
  let nan = bitcast<f32>(p.m | 0x7fc00000u);
  let scale = select(top / 127.0, vec4<f32>(nan), odd != vec4<u32>(0u));
  side[b * {SIDE}u * p.mp4 + r] = scale;
  for (var j = 0u; j < p.c8; j++) {{
    var sum = vec4<i32>(0);
    for (var d = 0u; d < p.c8; d++) {{
      var word = vec4<u32>(0u);
      for (var s = 0u; s < p.c4; s++) {{
        let v = vec4<i32>(round(x[(b * 256u + j * 32u + d * 4u + s) * p.mp4 + r] * inverse));
        sum += v;
        word |= (bitcast<vec4<u32>>(v) & vec4<u32>(255u)) << vec4<u32>(8u * s);
      }}
      q[(b * 64u + j * 8u + d) * p.mp4 + r] = word;
    }}
    side[(b * {SIDE}u + 1u + j) * p.mp4 + r] = scale * vec4<f32>(sum);
  }}
}}\n"
    )
}

/// 8비트 정수 행렬 곱. 바이트 네 쌍을 곱해 더하는 명령 하나를 쓴다.
///
/// 반복문을 직접 펼쳐 적고 누적값을 절반씩 나눠 구하는 것은 레지스터가 넘치지 않게 하기 위해서다.
pub fn integer_matmul(format: Format) -> String {
    const Q: usize = INTEGER_ROWS / 4;
    let words = block_words(format);
    let mut s = format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> side: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> t: array<vec4<u32>, {}>;
var<workgroup> z: array<vec4<f32>, {}>;
fn dot4(x: u32, v: vec4<u32>) -> vec4<i32> {{
  return vec4<i32>(dot4I8Packed(x, v.x), dot4I8Packed(x, v.y), dot4I8Packed(x, v.z), dot4I8Packed(x, v.w));
}}
",
        64 * Q,
        SIDE * Q
    );
    s += match format {
        Format::Q4K => {
            "fn scale_min(half: u32, s: u32, h: vec4<u32>) -> vec2<u32> {
  let x = (h.y >> s) & 255u; let y = (h.z >> s) & 255u; let z = (h.w >> s) & 255u;
  let low = vec2<u32>(x & 63u, y & 63u);
  let high = vec2<u32>((z & 15u) | ((x >> 6u) << 4u), (z >> 4u) | ((y >> 6u) << 4u));
  return select(high, low, half < 2u);
}
"
        }
        Format::Q6K => {
            "// 0에서 63까지의 값 네 개에서 32씩 뺀다. 바이트 사이로 자리 내림이 넘어가지 않는다.
fn centered(low: u32, high: u32) -> u32 {
  let x = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u);
  return ((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
"
        }
        Format::F32 => unreachable!("f32 weights use the f32 kernel"),
    };
    // 가중치는 행 묶음이 바뀌어도 같으므로 행 방향(x)을 먼저 돌아 캐시에 남은 것을 다시 쓴다.
    let _ = writeln!(
        s,
        "@compute @workgroup_size({INTEGER_OUTPUTS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let o = g.y * {INTEGER_OUTPUTS}u + l; let n = min(o, p.n - 1u); let y = g.x * {Q}u;"
    );
    for q in 0..Q {
        let _ = writeln!(s, "  var f{q} = vec4<f32>(0.0);");
    }
    let _ = writeln!(
        s,
        "  for (var b = 0u; b < p.kb; b++) {{
    for (var e = l; e < {}u; e += {INTEGER_OUTPUTS}u) {{ t[e] = a[(b * 64u + e / {Q}u) * p.mp4 + y + e % {Q}u]; }}
    for (var e = l; e < {}u; e += {INTEGER_OUTPUTS}u) {{ z[e] = side[(b * {SIDE}u + e / {Q}u) * p.mp4 + y + e % {Q}u]; }}
    workgroupBarrier();
    let at = (n * p.kb + b) * {words}u;",
        64 * Q,
        SIDE * Q
    );
    for q in 0..Q {
        let _ = writeln!(s, "    var i{q} = vec4<i32>(0);");
    }
    let each = |f: &dyn Fn(usize) -> String| (0..Q).map(f).collect::<String>();
    let zero = each(&|q| format!(" var u{q} = vec4<i32>(0);"));
    let scaled = each(&|q| format!(" i{q} += u{q} * scale;"));
    match format {
        Format::Q4K => {
            s += "    let h = vec4<u32>(w[at], w[at + 1u], w[at + 2u], w[at + 3u]); let d = unpack2x16float(h.x);
    for (var j = 0u; j < 4u; j++) {
      let shift = (j & 1u) * 16u;\n";
            for half in 0..2 {
                let _ = writeln!(
                    s,
                    "      {{ let scale = i32(scale_min(j, shift + {}u, h).x);{zero}",
                    half * 8
                );
                for r in 0..8 {
                    let _ = writeln!(
                        s,
                        "        {{ let v = (w[at + 4u + j * 8u + {r}u] >> {}u) & 0x0f0f0f0fu;{} }}",
                        half * 4,
                        each(&|q| format!(
                            " u{q} += dot4(v, t[(j * 16u + {}u) * {Q}u + {q}u]);",
                            half * 8 + r
                        ))
                    );
                }
                let _ = writeln!(s, "       {scaled} }}");
            }
            s += "    }\n";
            for j in 0..8 {
                let _ = writeln!(
                    s,
                    "    let m{j} = f32(scale_min({}u, {}u, h).y) * d.y;",
                    j / 2,
                    (j % 4) * 8
                );
            }
            for q in 0..Q {
                let mins: Vec<String> = (0..8)
                    .map(|j| format!("z[{}u] * m{j}", (1 + j) * Q + q))
                    .collect();
                let _ = writeln!(
                    s,
                    "    f{q} += vec4<f32>(i{q}) * (z[{q}u] * d.x) - ({});",
                    mins.join(" + ")
                );
            }
        }
        Format::Q6K => {
            s += "    let d = unpack2x16float(w[at + 52u]).x;
    for (var j = 0u; j < 8u; j++) {
      let part = j & 3u; let low = at + (j >> 2u) * 16u + (part & 1u) * 8u; let high = at + 32u + (j >> 2u) * 8u;
      let ls = (part >> 1u) * 4u; let hs = part * 2u; let scales = w[at + 48u + (j >> 1u)] >> ((j & 1u) * 16u);\n";
            for half in 0..2 {
                let _ = writeln!(
                    s,
                    "      {{ let scale = bitcast<i32>(scales << {}u) >> 24u;{zero}",
                    24 - half * 8
                );
                for r in half * 4..half * 4 + 4 {
                    let _ = writeln!(
                        s,
                        "        {{ let v = centered(w[low + {r}u] >> ls, w[high + {r}u] >> hs);{} }}",
                        each(&|q| format!(" u{q} += dot4(v, t[(j * 8u + {r}u) * {Q}u + {q}u]);"))
                    );
                }
                let _ = writeln!(s, "       {scaled} }}");
            }
            s += "    }\n";
            for q in 0..Q {
                let _ = writeln!(s, "    f{q} += vec4<f32>(i{q}) * (z[{q}u] * d);");
            }
        }
        Format::F32 => unreachable!(),
    }
    let _ = writeln!(
        s,
        "    workgroupBarrier();\n  }}\n  if (o < p.n) {{ let e = o * p.mp4 + y;{} }}\n}}",
        each(&|q| format!(" c[e + {q}u] = f{q};"))
    );
    s
}

/// 호출자의 행 우선 입력을 전치 배치로 바꾼다. 남는 행은 0으로 채운다.
pub fn import() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
fn at(r: u32, e: u32) -> f32 {{ if (r < p.m) {{ return x[r * p.n + e]; }} return 0.0; }}
{}
  if (i < p.n * p.mp4) {{ let e = i / p.mp4; let r = (i % p.mp4) * 4u;
    o[i] = vec4<f32>(at(r, e), at(r + 1u, e), at(r + 2u, e), at(r + 3u, e)); }}
}}\n",
        map_entry()
    )
}

/// 전치 배치를 행 우선으로 되돌린다.
pub fn export() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> p: P;
{}
  if (i < p.n * p.mp4) {{ let e = i / p.mp4; let r = (i % p.mp4) * 4u; let v = x[i];
    if (r < p.m) {{ o[r * p.n + e] = v.x; }}
    if (r + 1u < p.m) {{ o[(r + 1u) * p.n + e] = v.y; }}
    if (r + 2u < p.m) {{ o[(r + 2u) * p.n + e] = v.z; }}
    if (r + 3u < p.m) {{ o[(r + 3u) * p.n + e] = v.w; }} }}
}}\n",
        map_entry()
    )
}

fn map_entry() -> String {
    format!(
        "@compute @workgroup_size({MAP_THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let i = (g.y * 65535u + g.x) * {MAP_THREADS}u + l;"
    )
}

/// 작업 묶음 하나가 행 네 개의 원소 묶음 하나를 맡아 열 방향으로 더한다. `n`은 묶음의 폭이다.
pub fn rms_norm() -> String {
    format!(
        "{PARAMS}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> part: array<vec4<f32>, 64>;
var<workgroup> scale: vec4<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let at = g.y * p.n * p.mp4 + g.x;
  var s = vec4<f32>(0.0);
  for (var e = l; e < p.n; e += 64u) {{ let v = x[at + e * p.mp4]; s += v * v; }}
  part[l] = s;
  workgroupBarrier();
  if (l == 0u) {{
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < p.c8 * 8u; i++) {{ sum += part[i]; }}
    scale = 1.0 / sqrt(sum / f32(p.n) + p.eps);
  }}
  workgroupBarrier();
  for (var e = l; e < p.n; e += 64u) {{ o[at + e * p.mp4] = x[at + e * p.mp4] * scale; }}
}}\n"
    )
}

/// 어텐션 셰이더의 파라미터. 다른 셰이더와 크기가 같다.
///
/// `m`은 새 행 수, `mp4`는 행 네 개 묶음의 수, `first`는 첫 행의 자리, `group`은 키 머리 하나를 나눠 쓰는 질의 머리
/// 수, `half`는 머리 폭의 절반이다.
const ATTENTION_PARAMS: &str = "struct P { m: u32, mp4: u32, first: u32, group: u32, half: u32, kv_heads: u32, scale: f32, whole: u32 }\n";

/// 키를 돌려 값과 함께 저장소에 쌓는다. 배치는 [`crate::sequence::Memory`]와 같다.
///
/// 저장소의 낱말 하나에 16비트 값 둘이 들어간다. 스레드 하나가 이웃한 두 자리를 맡아 낱말을 혼자 쓴다.
pub fn store() -> String {
    format!(
        "{ATTENTION_PARAMS}@group(0) @binding(0) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> turn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> memory: array<u32>;
@group(0) @binding(4) var<uniform> p: P;
// 가장 가까운 16비트 값으로 미리 맞춘다. `pack2x16float`는 반올림 방식이 정해져 있지 않고 DirectX에서는 버린다.
fn pack(x: vec2<f32>) -> u32 {{
  let u = bitcast<vec2<u32>>(x);
  let near = (u + 0xfffu + ((u >> vec2<u32>(13u)) & vec2<u32>(1u))) & vec2<u32>(0xffffe000u);
  return pack2x16float(bitcast<vec2<f32>>(select(near, u, (u & vec2<u32>(0x7f800000u)) == vec2<u32>(0x7f800000u))));
}}
fn turned(head: u32, e: u32, row: u32) -> f32 {{
  let low = e % p.half; let q = row / 4u; let c = row % 4u;
  let a = k[(head * 2u * p.half + low) * p.mp4 + q][c]; let b = k[(head * 2u * p.half + low + p.half) * p.mp4 + q][c];
  let x = turn[low * p.mp4 + q][c]; let y = turn[(low + p.half) * p.mp4 + q][c];
  return select(b * x + a * y, a * x - b * y, e < p.half);
}}
@compute @workgroup_size({MAP_THREADS})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let i = (g.y * 65535u + g.x) * {MAP_THREADS}u + l;
  let dim = 2u * p.half; let columns = p.kv_heads * dim;
  let column = i % columns; let head = column / dim; let e = column % dim;
  let base = p.first & ~1u; let end = p.first + p.m;
  let left = base + i / columns * 2u;
  if (left >= end) {{ return; }}
  let at = (left / {CHUNK}u * p.kv_heads + head) * {CHUNK}u * dim;
  // 값: 원소 하나, 자리 둘.
  let word = at + {CHUNK}u * p.half + e * {}u + left % {CHUNK}u / 2u;
  var pair = unpack2x16float(memory[word]);
  if (left >= p.first) {{ let row = left - p.first; pair.x = v[column * p.mp4 + row / 4u][row % 4u]; }}
  if (left + 1u < end) {{ let row = left + 1u - p.first; pair.y = v[column * p.mp4 + row / 4u][row % 4u]; }}
  else {{ pair.y = 0.0; }}
  memory[word] = pack(pair);
  // 키: 자리 하나, 원소 둘. 두 자리의 원소 짝을 원소 번호로 빠짐없이 나눈다.
  let position = left + (e & 1u);
  if (position >= p.first && position < end) {{
    let row = position - p.first; let x = e & ~1u;
    memory[at + position % {CHUNK}u * p.half + e / 2u] = pack(vec2<f32>(turned(head, x, row), turned(head, x + 1u, row)));
  }}
}}\n",
        CHUNK / 2,
    )
}

/// 인과 어텐션. 작업 묶음 하나가 질의 머리 하나와 행 [`ATTEND_ROWS`]개를 맡는다.
///
/// 점수를 저장하지 않고 키 128개씩 훑으며 가중합을 쌓는다. CPU 구현과 같은 방법이다. 스레드는 점수를 구할 때
/// 키 하나씩, 결과를 구할 때 원소 하나씩 맡는다.
pub fn attend() -> String {
    const Q: usize = ATTEND_ROWS / 4;
    let each = |f: &dyn Fn(usize) -> String| (0..Q).map(f).collect::<String>();
    // 낱말 네 개에 든 값 여덟 개를 공유 메모리의 줄 여덟 개와 곱한다.
    let accumulate = |to: &str, table: &str| {
        each(&|q| {
            let terms: Vec<String> = (0..8)
                .map(|j| {
                    let half = ["x", "y"][j / 4];
                    let axis = ["x", "y", "z", "w"][j % 4];
                    format!("{table}[(i * 8u + {j}u) * {Q}u + {q}u] * {half}.{axis}")
                })
                .collect();
            format!("      {to}{q} += {};\n", terms.join(" + "))
        })
    };
    let unpack = "let x = vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); \
                  let y = vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w));";
    format!(
        "{ATTENTION_PARAMS}@group(0) @binding(0) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> turn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> memory: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> t: array<vec4<f32>, {table}>;
var<workgroup> s: array<vec4<f32>, {table}>;
var<workgroup> peak: array<vec4<f32>, {Q}>;
var<workgroup> total: array<vec4<f32>, {Q}>;
var<workgroup> keep: array<vec4<f32>, {Q}>;
const lowest = vec4<f32>(-3e38);
@compute @workgroup_size({CHUNK})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {{
  let dim = 2u * p.half; let row = g.y * {Q}u; let column = g.x * dim;
  for (var e = l; e < dim * {Q}u; e += {CHUNK}u) {{
    let d = e / {Q}u; let low = d % p.half; let q = row + e % {Q}u;
    let a = queries[(column + low) * p.mp4 + q]; let b = queries[(column + low + p.half) * p.mp4 + q];
    let x = turn[low * p.mp4 + q]; let y = turn[(low + p.half) * p.mp4 + q];
    t[e] = select(b * x + a * y, a * x - b * y, d < p.half);
  }}
  if (l < {Q}u) {{ peak[l] = lowest; total[l] = vec4<f32>(0.0); }}
{sums}  let position = p.first + g.y * {ATTEND_ROWS}u;
  let chunks = (min(position + {ATTEND_ROWS}u, p.first + p.m) + {CHUNK}u - 1u) / {CHUNK}u;
  workgroupBarrier();
  for (var c = 0u; c < chunks; c++) {{
    let key = c * {CHUNK}u + l;
    let at = (c * p.kv_heads + g.x / p.group) * {quarter}u * dim;
{scores}    for (var i = 0u; i < p.half / 4u; i++) {{ let w = memory[at + l * (p.half / 4u) + i]; {unpack}
{score}    }}
{masks}    workgroupBarrier();
    if (l < {Q}u) {{
      var top = peak[l];
      for (var i = 0u; i < p.whole; i++) {{ top = max(top, s[i * {Q}u + l]); }}
      let k = exp(max(peak[l] - top, vec4<f32>(-87.0)));
      keep[l] = k; peak[l] = top; total[l] *= k;
    }}
    workgroupBarrier();
{weights}    workgroupBarrier();
    if (l < {Q}u) {{
      var sum = vec4<f32>(0.0);
      for (var i = 0u; i < p.whole; i++) {{ sum += s[i * {Q}u + l]; }}
      total[l] += sum;
    }}
    if (l < dim) {{
      let begin = at + {eighth}u * dim + l * {eighth}u;
      for (var i = 0u; i < p.whole / 8u; i++) {{ let w = memory[begin + i]; {unpack}
{value}      }}
    }}
    workgroupBarrier();
  }}
  if (l < dim) {{ let e = (column + l) * p.mp4 + row;{write} }}
}}\n",
        table = CHUNK * Q,
        quarter = CHUNK / 4,
        eighth = CHUNK / 8,
        sums = each(&|q| format!("  var r{q} = vec4<f32>(0.0);\n")),
        scores = each(&|q| format!("    var a{q} = vec4<f32>(0.0);\n")),
        score = accumulate("a", "t"),
        masks = each(&|q| format!(
            "    let m{q} = vec4<u32>(position) + vec4<u32>({}u, {}u, {}u, {}u) >= vec4<u32>(key); a{q} = select(lowest, a{q} * p.scale, m{q}); s[l * {Q}u + {q}u] = a{q};\n",
            q * 4, q * 4 + 1, q * 4 + 2, q * 4 + 3
        )),
        weights = each(&|q| format!(
            "    s[l * {Q}u + {q}u] = select(vec4<f32>(0.0), exp(max(a{q} - peak[{q}u], vec4<f32>(-87.0))), m{q}); r{q} *= keep[{q}u];\n"
        )),
        value = accumulate("r", "s"),
        write = each(&|q| format!(" o[e + {q}u] = r{q} / total[{q}u];")),
    )
}

/// 이어진 원소별 연산을 셰이더 하나로 만든다. 상수는 열마다 값 하나인 버퍼로 읽는다.
pub fn map(leaves: &[Leaf], code: &[Instr]) -> String {
    let mut s = String::from(PARAMS);
    let mut loads = String::new();
    for (i, leaf) in leaves.iter().enumerate() {
        let (ty, load) = match leaf {
            Leaf::Value(_) => ("vec4<f32>", format!("x{i}[i]")),
            Leaf::Constant(_) => ("f32", format!("vec4<f32>(x{i}[i / p.mp4])")),
        };
        let _ = writeln!(
            s,
            "@group(0) @binding({i}) var<storage, read> x{i}: array<{ty}>;"
        );
        let _ = writeln!(loads, "    let v{i} = {load};");
    }
    let n = leaves.len();
    let _ = writeln!(
        s,
        "@group(0) @binding({n}) var<storage, read_write> o: array<vec4<f32>>;"
    );
    let _ = writeln!(s, "@group(0) @binding({}) var<uniform> p: P;", n + 1);
    s += "fn sigmoid(x: vec4<f32>) -> vec4<f32> {
  let e = exp(-min(abs(x), vec4<f32>(87.0)));
  return select(e, vec4<f32>(1.0), x >= vec4<f32>(0.0)) / (1.0 + e);
}
fn tanh4(x: vec4<f32>) -> vec4<f32> {
  let e = exp(-2.0 * min(abs(x), vec4<f32>(40.0)));
  let small = abs(x) * (1.0 - x * x / 3.0);
  return sign(x) * select((1.0 - e) / (1.0 + e), small, abs(x) < vec4<f32>(0.05));
}
";
    s += &map_entry();
    s += "\n  if (i < p.n * p.mp4) {\n";
    s += &loads;
    let mut stack: Vec<String> = vec![];
    for (at, instr) in code.iter().enumerate() {
        let value = match *instr {
            Instr::Leaf(i) => {
                stack.push(format!("v{i}"));
                continue;
            }
            Instr::Unary(op) => {
                let x = stack.pop().expect("lowering keeps the stack balanced");
                match op {
                    Unary::Silu => format!("{x} * sigmoid({x})"),
                    Unary::GeluTanh => {
                        format!(
                            "0.5 * {x} * (1.0 + tanh4(0.7978846 * ({x} + 0.044715 * {x} * {x} * {x})))"
                        )
                    }
                    Unary::Relu => format!("max({x}, vec4<f32>(0.0))"),
                    Unary::Sigmoid => format!("sigmoid({x})"),
                    Unary::Tanh => format!("tanh4({x})"),
                    Unary::Exp => format!("exp(clamp({x}, vec4<f32>(-87.0), vec4<f32>(88.0)))"),
                    Unary::Abs => format!("abs({x})"),
                    Unary::Square => format!("{x} * {x}"),
                    Unary::Scale(v) => format!("{x} * bitcast<f32>({}u)", v.to_bits()),
                    Unary::Offset(v) => format!("{x} + bitcast<f32>({}u)", v.to_bits()),
                }
            }
            Instr::Binary(op) => {
                let b = stack.pop().expect("lowering keeps the stack balanced");
                let a = stack.pop().expect("lowering keeps the stack balanced");
                match op {
                    Binary::Add => format!("{a} + {b}"),
                    Binary::Sub => format!("{a} - {b}"),
                    Binary::Mul => format!("{a} * {b}"),
                    Binary::Min => format!("min({a}, {b})"),
                    Binary::Max => format!("max({a}, {b})"),
                }
            }
        };
        let _ = writeln!(s, "    let r{at} = {value};");
        stack.push(format!("r{at}"));
    }
    let _ = writeln!(
        s,
        "    o[i] = {};\n  }}\n}}",
        stack.pop().expect("one value remains")
    );
    s
}
