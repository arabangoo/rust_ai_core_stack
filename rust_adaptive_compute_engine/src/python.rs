//! 파이썬 바인딩. `python` 기능을 켜고 maturin으로 빌드한다.
//!
//! 이름과 뜻은 러스트 API를 따른다. 사용자가 읽는 설명과 타입은 `rust_adaptive_compute_engine.pyi`에 있다.
//! 배열은 NumPy로 주고받고, 계산하는 동안에는 GIL을 놓는다.

use crate as ace;
use numpy::{
    Element, PyArray, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::sync::PyOnceLock;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pyo3::create_exception!(rust_adaptive_compute_engine, EngineError, PyRuntimeError);
pyo3::create_exception!(rust_adaptive_compute_engine, UnsupportedError, EngineError);
pyo3::create_exception!(rust_adaptive_compute_engine, DeviceLostError, EngineError);
pyo3::create_exception!(rust_adaptive_compute_engine, OutOfMemoryError, EngineError);

impl From<ace::Error> for PyErr {
    fn from(e: ace::Error) -> Self {
        let text = e.to_string();
        match e {
            ace::Error::Shape(_) => PyValueError::new_err(text),
            ace::Error::Unsupported(_) => UnsupportedError::new_err(text),
            ace::Error::DeviceLost(_) => DeviceLostError::new_err(text),
            ace::Error::OutOfMemory(_) => OutOfMemoryError::new_err(text),
        }
    }
}

/// 이름으로 값을 고른다.
fn choose<T: Copy>(what: &str, name: &str, options: &[(&str, T)]) -> PyResult<T> {
    options
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            let names: Vec<_> = options.iter().map(|(n, _)| *n).collect();
            PyValueError::new_err(format!(
                "unknown {what} {name:?}; expected one of {}",
                names.join(", ")
            ))
        })
}

const FORMATS: [(&str, ace::Format); 3] = [
    ("f32", ace::Format::F32),
    ("q4_k", ace::Format::Q4K),
    ("q6_k", ace::Format::Q6K),
];
const BACKENDS: [(&str, ace::Backend); 3] = [
    ("dx12", ace::Backend::Dx12),
    ("vulkan", ace::Backend::Vulkan),
    ("metal", ace::Backend::Metal),
];

fn name_of<T: PartialEq>(value: T, options: &[(&'static str, T)]) -> &'static str {
    options
        .iter()
        .find(|(_, v)| *v == value)
        .map_or("unknown", |(n, _)| n)
}

#[derive(FromPyObject)]
enum Policy {
    Name(String),
    Share(f32),
}

impl Policy {
    fn parse(self) -> PyResult<ace::Policy> {
        match self {
            Policy::Share(share) => Ok(ace::Policy::Split(share)),
            Policy::Name(name) => choose(
                "policy",
                &name,
                &[
                    ("auto", ace::Policy::Auto),
                    ("cpu", ace::Policy::Cpu),
                    ("gpu", ace::Policy::Gpu),
                ],
            ),
        }
    }
}

/// 행 우선으로 이어진 배열을 빌린다. 그렇지 않은 배열은 복사한다.
fn row_major<'py, T: Element, D: numpy::ndarray::Dimension>(
    array: &Bound<'py, PyArray<T, D>>,
) -> PyResult<PyReadonlyArray<'py, T, D>> {
    // `as_slice`는 열 우선 배열도 이어졌다고 본다. 그대로 쓰면 행렬이 뒤집힌다.
    if array.is_c_contiguous() {
        let view = array.try_readonly()?;
        if view.as_slice().is_ok() {
            return Ok(view);
        }
    }
    let copy = array.call_method1("copy", ("C",))?;
    Ok(copy.cast_into::<PyArray<T, D>>()?.try_readonly()?)
}

/// 2차원 float32 배열만 받는다. 조용히 변환하면 호출마다 복사하는 것을 모르고 지나간다.
fn matrix<'py>(name: &str, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if let Ok(array) = value.cast::<PyArray2<f32>>() {
        return Ok(array.clone());
    }
    let found = match value.cast::<numpy::PyUntypedArray>() {
        Ok(a) => format!("a {}-dimensional {} array", a.ndim(), a.dtype()),
        Err(_) => value.get_type().name()?.to_string(),
    };
    Err(PyTypeError::new_err(format!(
        "{name} must be a 2-dimensional float32 NumPy array, got {found}"
    )))
}

/// 엔진의 스레드는 `fork`한 자식에 없으므로 그대로 부르면 영원히 기다린다.
#[derive(Clone, Copy)]
struct Process(u32);

impl Process {
    fn current() -> Self {
        Self(std::process::id())
    }
    fn check(self) -> PyResult<()> {
        if self.0 == std::process::id() {
            return Ok(());
        }
        Err(PyRuntimeError::new_err(
            "the engine was created before fork(); create it in the child process, \
             or use the \"spawn\" start method of multiprocessing",
        ))
    }
}

#[pyclass(frozen, module = "rust_adaptive_compute_engine")]
struct Weight(ace::Weight);

#[derive(FromPyObject)]
enum Bytes<'py> {
    Raw(PyBackedBytes),
    Array(Bound<'py, PyArrayDyn<u8>>),
}

#[pymethods]
impl Weight {
    #[new]
    fn new(
        py: Python<'_>,
        format: &str,
        inputs: usize,
        outputs: usize,
        data: Bytes<'_>,
    ) -> PyResult<Self> {
        let format = choose("format", format, &FORMATS)?;
        let make = |data: &[u8]| py.detach(|| ace::Weight::new(format, inputs, outputs, data));
        Ok(Self(match data {
            Bytes::Raw(data) => make(&data)?,
            Bytes::Array(data) => make(row_major(&data)?.as_slice()?)?,
        }))
    }

    /// 배열의 한 행이 출력 하나를 만드는 계수다.
    #[staticmethod]
    fn from_f32(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let values = row_major(&matrix("values", values)?)?;
        let (outputs, inputs) = (values.shape()[0], values.shape()[1]);
        let values = values.as_slice()?;
        Ok(Self(py.detach(|| {
            ace::Weight::from_f32(inputs, outputs, values)
        })?))
    }

    #[getter]
    fn format(&self) -> &'static str {
        name_of(self.0.format(), &FORMATS)
    }
    #[getter]
    fn inputs(&self) -> usize {
        self.0.inputs()
    }
    #[getter]
    fn outputs(&self) -> usize {
        self.0.outputs()
    }
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.bytes()
    }

    fn dequantize<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let array = PyArray2::zeros(py, [self.0.outputs(), self.0.inputs()], false);
        let mut view = array.try_readwrite()?;
        let values = view.as_slice_mut()?;
        py.detach(|| {
            values
                .chunks_exact_mut(self.0.inputs())
                .enumerate()
                .try_for_each(|(i, row)| self.0.dequantize_row(i, row))
        })?;
        drop(view);
        Ok(array)
    }

    fn __repr__(&self) -> String {
        format!(
            "Weight(format={:?}, inputs={}, outputs={})",
            self.format(),
            self.inputs(),
            self.outputs()
        )
    }
}

/// 만든 빌더를 함께 기억한다. 러스트의 `Value`는 번호뿐이라 다른 빌더의 값을 넘겨도 걸리지 않는다.
#[pyclass(frozen, module = "rust_adaptive_compute_engine")]
struct Value {
    builder: u64,
    value: ace::Value,
}

#[pyclass(module = "rust_adaptive_compute_engine")]
struct ProgramBuilder {
    id: u64,
    inner: ace::ProgramBuilder,
}

impl ProgramBuilder {
    fn wrap(&self, value: ace::Value) -> Value {
        Value {
            builder: self.id,
            value,
        }
    }
    fn unwrap(&self, value: &Value) -> PyResult<ace::Value> {
        if value.builder == self.id {
            return Ok(value.value);
        }
        Err(PyValueError::new_err(
            "the value belongs to another ProgramBuilder",
        ))
    }
}

#[pymethods]
impl ProgramBuilder {
    #[new]
    fn new(input_width: usize) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            inner: ace::ProgramBuilder::new(input_width),
        }
    }

    fn input(&self) -> Value {
        self.wrap(self.inner.input())
    }

    fn constant(&mut self, values: Vec<f32>) -> Value {
        let value = self.inner.constant(values);
        self.wrap(value)
    }

    fn matmul(&mut self, x: &Value, weight: &Weight) -> PyResult<Value> {
        let value = self.inner.matmul(self.unwrap(x)?, &weight.0)?;
        Ok(self.wrap(value))
    }

    #[pyo3(signature = (x, eps, groups = 1))]
    fn rms_norm(&mut self, x: &Value, eps: f32, groups: usize) -> PyResult<Value> {
        let value = self.inner.grouped_rms_norm(self.unwrap(x)?, groups, eps)?;
        Ok(self.wrap(value))
    }

    #[pyo3(signature = (q, k, v, *, heads, kv_heads = None, rotary_base = None))]
    fn attention(
        &mut self,
        q: &Value,
        k: &Value,
        v: &Value,
        heads: usize,
        kv_heads: Option<usize>,
        rotary_base: Option<f32>,
    ) -> PyResult<Value> {
        let shape = ace::Attention {
            heads,
            kv_heads: kv_heads.unwrap_or(heads),
            rotary_base,
        };
        let (q, k, v) = (self.unwrap(q)?, self.unwrap(k)?, self.unwrap(v)?);
        let value = self.inner.attention(q, k, v, shape)?;
        Ok(self.wrap(value))
    }

    #[pyo3(signature = (op, x, c = None))]
    fn unary(&mut self, op: &str, x: &Value, c: Option<f32>) -> PyResult<Value> {
        let takes_constant = matches!(op, "scale" | "offset");
        if takes_constant != c.is_some() {
            return Err(PyTypeError::new_err(if takes_constant {
                format!("{op:?} needs the constant c")
            } else {
                format!("{op:?} does not take a constant")
            }));
        }
        let c = c.unwrap_or_default();
        let op = choose(
            "operation",
            op,
            &[
                ("silu", ace::Unary::Silu),
                ("gelu_tanh", ace::Unary::GeluTanh),
                ("relu", ace::Unary::Relu),
                ("sigmoid", ace::Unary::Sigmoid),
                ("tanh", ace::Unary::Tanh),
                ("exp", ace::Unary::Exp),
                ("abs", ace::Unary::Abs),
                ("square", ace::Unary::Square),
                ("scale", ace::Unary::Scale(c)),
                ("offset", ace::Unary::Offset(c)),
            ],
        )?;
        let value = self.inner.unary(op, self.unwrap(x)?)?;
        Ok(self.wrap(value))
    }

    fn binary(&mut self, op: &str, a: &Value, b: &Value) -> PyResult<Value> {
        let op = choose(
            "operation",
            op,
            &[
                ("add", ace::Binary::Add),
                ("sub", ace::Binary::Sub),
                ("mul", ace::Binary::Mul),
                ("min", ace::Binary::Min),
                ("max", ace::Binary::Max),
            ],
        )?;
        let value = self.inner.binary(op, self.unwrap(a)?, self.unwrap(b)?)?;
        Ok(self.wrap(value))
    }

    fn finish(&self, output: &Value) -> PyResult<Program> {
        // 가중치와 상수는 공유하므로 복제해도 싸다.
        Ok(Program(self.inner.clone().finish(self.unwrap(output)?)?))
    }
}

#[pyclass(frozen, module = "rust_adaptive_compute_engine")]
struct Program(ace::Program);

#[pymethods]
impl Program {
    #[staticmethod]
    fn matmul(weight: &Weight) -> PyResult<Self> {
        Ok(Self(ace::Program::matmul(&weight.0)?))
    }
    #[staticmethod]
    fn gated_ffn(gate: &Weight, up: &Weight, down: &Weight) -> PyResult<Self> {
        Ok(Self(ace::Program::gated_ffn(&gate.0, &up.0, &down.0)?))
    }
    #[getter]
    fn input_width(&self) -> usize {
        self.0.input_width()
    }
    #[getter]
    fn output_width(&self) -> usize {
        self.0.output_width()
    }
    #[getter]
    fn weight_bytes(&self) -> usize {
        self.0.weight_bytes()
    }
}

#[pyclass(frozen, get_all, module = "rust_adaptive_compute_engine")]
struct ProbeReport {
    backend: &'static str,
    adapter: String,
    integer: bool,
    failure: Option<String>,
}

#[pymethods]
impl ProbeReport {
    fn __repr__(&self) -> String {
        let integer = if self.integer { "True" } else { "False" };
        let failure = match &self.failure {
            Some(why) => format!("{why:?}"),
            None => "None".into(),
        };
        format!(
            "ProbeReport(backend={:?}, adapter={:?}, integer={integer}, failure={failure})",
            self.backend, self.adapter
        )
    }
}

/// 파이썬을 새로 띄워 이 확장 모듈만 읽고 시험하게 하는 명령.
///
/// 파이썬을 품은 프로그램이나 실행 파일로 묶은 앱에서는 `sys.executable`이 그 앱이다. 띄우면 앱이 하나 더
/// 열리므로 이름이 파이썬일 때만 만든다.
fn probe_command(py: Python<'_>) -> PyResult<Option<Vec<OsString>>> {
    const CODE: &str = "import sys, importlib.util as u; \
        s = u.spec_from_file_location('rust_adaptive_compute_engine', sys.argv[1]); \
        m = u.module_from_spec(s); s.loader.exec_module(m); m._probe_child()";
    let sys = py.import("sys")?;
    let executable: Option<PathBuf> = sys.getattr("executable")?.extract()?;
    let (Some(python), Some(module)) = (executable, MODULE.get(py)) else {
        return Ok(None);
    };
    let is_python = python.file_name().is_some_and(|n| {
        let name = n.to_string_lossy().to_ascii_lowercase();
        name.starts_with("python")
    });
    if !is_python || sys.hasattr("frozen")? {
        return Ok(None);
    }
    let module: PathBuf = module.bind(py).getattr("__file__")?.extract()?;
    // -I와 -S는 현재 폴더의 파일과 사용자 설정이 시험에 끼어들지 않게 한다.
    let args = ["-I", "-S", "-c", CODE].map(OsString::from);
    let mut command = vec![python.into_os_string()];
    command.extend(args);
    command.push(module.into_os_string());
    Ok(Some(command))
}

#[pyclass(frozen, module = "rust_adaptive_compute_engine")]
struct Engine {
    inner: ace::Engine,
    process: Process,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (*, precision = "fast", threads = None, cpu_only = false, backends = None,
        gpu_memory_budget = None, gpu_timeout = 60.0, cache = true, cache_dir = None,
        probe_program = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        precision: &str,
        threads: Option<usize>,
        cpu_only: bool,
        backends: Option<Vec<String>>,
        gpu_memory_budget: Option<usize>,
        gpu_timeout: f64,
        cache: bool,
        cache_dir: Option<PathBuf>,
        probe_program: Option<PathBuf>,
    ) -> PyResult<Self> {
        let precision = choose(
            "precision",
            precision,
            &[
                ("fast", ace::Precision::Fast),
                ("exact", ace::Precision::Exact),
            ],
        )?;
        let timeout = Duration::try_from_secs_f64(gpu_timeout)
            .map_err(|e| PyValueError::new_err(format!("gpu_timeout: {e}")))?;
        let mut b = ace::Engine::builder()
            .precision(precision)
            .gpu_timeout(timeout);
        if let Some(threads) = threads {
            b = b.threads(threads);
        }
        if let Some(names) = backends {
            let backends = names
                .iter()
                .map(|n| choose("backend", n, &BACKENDS))
                .collect::<PyResult<Vec<_>>>()?;
            b = b.backends(&backends);
        }
        if let Some(bytes) = gpu_memory_budget {
            b = b.gpu_memory_budget(bytes);
        }
        if !cache {
            b = b.cache_dir(None);
        } else if cache_dir.is_some() {
            b = b.cache_dir(cache_dir);
        }
        if cpu_only {
            b = b.cpu_only();
        } else if let Some(path) = probe_program {
            b = b.probe_program(path);
        } else if let Some(command) = probe_command(py)? {
            b = b.probe_command(command);
        }
        Ok(Self {
            inner: py.detach(|| b.build()),
            process: Process::current(),
        })
    }

    #[getter]
    fn gpu_name(&self) -> Option<&str> {
        self.inner.gpu_name()
    }

    #[getter]
    fn probe_reports(&self) -> Vec<ProbeReport> {
        self.inner
            .probe_reports()
            .iter()
            .map(|r| ProbeReport {
                backend: name_of(r.backend, &BACKENDS),
                adapter: r.adapter.clone(),
                integer: r.integer,
                failure: r.failure.clone(),
            })
            .collect()
    }

    fn compile(&self, py: Python<'_>, program: &Program) -> PyResult<Kernel> {
        self.process.check()?;
        Ok(Kernel {
            inner: py.detach(|| self.inner.compile(&program.0))?,
            process: self.process,
        })
    }

    fn __repr__(&self) -> String {
        format!("Engine(gpu={})", self.gpu_name().unwrap_or("None"))
    }
}

#[pyclass(frozen, get_all, module = "rust_adaptive_compute_engine")]
struct Report {
    rows: usize,
    gpu_rows: usize,
    elapsed: f64,
    cpu_time: Option<f64>,
    gpu_time: Option<f64>,
    recovered: Option<String>,
}

impl From<ace::Report> for Report {
    fn from(r: ace::Report) -> Self {
        let (cpu_time, gpu_time, recovered) = match r.outcome {
            ace::Outcome::AsPlanned { cpu, gpu } => (
                Some(cpu.total().as_secs_f64()),
                Some(gpu.total().as_secs_f64()),
                None,
            ),
            ace::Outcome::Recovered { cause, .. } => (None, None, Some(cause.to_string())),
        };
        Self {
            rows: r.rows,
            gpu_rows: r.gpu_rows,
            elapsed: r.elapsed.as_secs_f64(),
            cpu_time,
            gpu_time,
            recovered,
        }
    }
}

#[pymethods]
impl Report {
    fn __repr__(&self) -> String {
        let recovered = match &self.recovered {
            Some(why) => format!(", recovered={why:?}"),
            None => String::new(),
        };
        format!(
            "Report(rows={}, gpu_rows={}, elapsed={:.6}{recovered})",
            self.rows, self.gpu_rows, self.elapsed
        )
    }
}

#[pyclass(module = "rust_adaptive_compute_engine")]
struct Sequence(ace::Sequence);

#[pymethods]
impl Sequence {
    fn __len__(&self) -> usize {
        self.0.len()
    }
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.bytes()
    }
    fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
    fn copy(&self) -> Self {
        Self(self.0.clone())
    }
    fn __copy__(&self) -> Self {
        self.copy()
    }
}

#[pyclass(frozen, module = "rust_adaptive_compute_engine")]
struct Kernel {
    inner: ace::Kernel,
    process: Process,
}

impl Kernel {
    /// 입력과 출력 배열을 확인하고, GIL을 놓은 채 `compute`를 부른다.
    fn call<'py>(
        &self,
        x: &Bound<'py, PyAny>,
        out: Option<&Bound<'py, PyAny>>,
        compute: impl FnOnce(&[f32], &mut [f32]) -> ace::Result<ace::Report> + Send,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Report)> {
        self.process.check()?;
        let x = matrix("x", x)?;
        let (rows, width) = (x.shape()[0], x.shape()[1]);
        if width != self.inner.input_width() {
            return Err(PyValueError::new_err(format!(
                "x has {width} columns, the kernel takes {}",
                self.inner.input_width()
            )));
        }
        let shape = [rows, self.inner.output_width()];
        let out = match out {
            None => PyArray2::zeros(x.py(), shape, false),
            Some(out) => {
                let out = matrix("out", out)?;
                if out.shape() != shape || !out.is_c_contiguous() {
                    return Err(PyValueError::new_err(format!(
                        "out must be a C-contiguous array of shape ({}, {})",
                        shape[0], shape[1]
                    )));
                }
                out
            }
        };
        let input = row_major(&x)?;
        let input = input.as_slice()?;
        // 입력과 겹치는 출력은 여기서 걸린다.
        let mut view = out
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(format!("out cannot be written: {e}")))?;
        let output = view.as_slice_mut()?;
        let report = x.py().detach(|| compute(input, output))?;
        drop(view);
        Ok((out, report.into()))
    }
}

#[pymethods]
impl Kernel {
    #[pyo3(signature = (x, *, policy = None, out = None))]
    fn run<'py>(
        &self,
        x: &Bound<'py, PyAny>,
        policy: Option<Policy>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Report)> {
        let policy = policy.map_or(Ok(ace::Policy::Auto), Policy::parse)?;
        self.call(x, out, |x, y| self.inner.run_with(policy, x, y))
    }

    fn sequence(&self) -> Sequence {
        Sequence(self.inner.sequence())
    }

    #[pyo3(signature = (sequence, x, *, policy = None, out = None))]
    fn extend<'py>(
        &self,
        sequence: &mut Sequence,
        x: &Bound<'py, PyAny>,
        policy: Option<Policy>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Report)> {
        let policy = policy.map_or(Ok(ace::Policy::Auto), Policy::parse)?;
        let sequence = &mut sequence.0;
        self.call(x, out, |x, y| {
            self.inner.extend_with(policy, sequence, x, y)
        })
    }

    fn planned_gpu_rows(&self, rows: usize) -> usize {
        self.inner.planned_gpu_rows(rows)
    }
    #[getter]
    fn gpu_error(&self) -> Option<String> {
        self.inner.gpu_error().map(ToString::to_string)
    }
    #[getter]
    fn input_width(&self) -> usize {
        self.inner.input_width()
    }
    #[getter]
    fn output_width(&self) -> usize {
        self.inner.output_width()
    }

    fn __repr__(&self) -> String {
        format!(
            "Kernel(input_width={}, output_width={})",
            self.input_width(),
            self.output_width()
        )
    }
}

/// 시험용 자식 프로세스가 부른다.
#[pyfunction]
fn _probe_child() {
    ace::probe_hook();
}

/// 이 모듈 자신. 자식 프로세스에 파일 경로를 알려 줄 때 쓴다.
static MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

#[pymodule]
fn rust_adaptive_compute_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let _ = MODULE.set(py, m.clone().unbind());
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("EngineError", py.get_type::<EngineError>())?;
    m.add("UnsupportedError", py.get_type::<UnsupportedError>())?;
    m.add("DeviceLostError", py.get_type::<DeviceLostError>())?;
    m.add("OutOfMemoryError", py.get_type::<OutOfMemoryError>())?;
    m.add_class::<Engine>()?;
    m.add_class::<Kernel>()?;
    m.add_class::<ProbeReport>()?;
    m.add_class::<Program>()?;
    m.add_class::<ProgramBuilder>()?;
    m.add_class::<Report>()?;
    m.add_class::<Sequence>()?;
    m.add_class::<Value>()?;
    m.add_class::<Weight>()?;
    m.add_function(wrap_pyfunction!(_probe_child, m)?)
}
