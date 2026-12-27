//! wgpu 실행기. 묶음 전체를 되도록 명령 제출 한 번으로 실행하고 마지막 결과만 되돌린다.

mod dxil;
mod shaders;

use super::cpu::{Precision, attention::Rotation, check_memories, check_shape};
use crate::error::{Error, Result};
use crate::program::{Leaf, Op, Plan, Source};
use crate::region::{Region, Stateful, Timing};
use crate::sequence::{CHUNK, Memory};
use crate::weight::{Format, Weight};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use wgpu::BufferUsages as Usage;

/// 함께 계산하는 행 수. 분할 경계도 이 배수에 맞춘다.
pub(crate) const TILE: usize = crate::cost::STEP;
const _: () = assert!(TILE == shaders::INTEGER_ROWS);
/// 한 번에 제출하는 행 수의 상한. 드라이버의 응답 시간 제한을 넘지 않게 한다.
const MAX_ROWS: usize = 1024;

/// 한 번에 제출하는 곱셈 수의 상한. 명령 묶음 하나가 드라이버의 응답 시간 제한(Windows에서 2초)에 가까워지지
/// 않도록, 모델 전체를 묶은 프로그램은 나눠 제출한다. 초당 1조 번 곱하는 GPU에서 약 0.1초다.
const SUBMIT_WORK: usize = 1 << 37;
/// 어텐션 셰이더가 다루는 머리 폭의 상한.
const MAX_HEAD: usize = CHUNK;

/// 셰이더나 버퍼 배치가 바뀌면 올린다. 저장한 탐침 결과와 프로파일이 무효가 된다.
pub(crate) const REVISION: u32 = 3;

/// 열린 GPU. 여러 묶음이 중간 버퍼를 함께 쓰므로 한 번에 하나만 실행한다.
pub(crate) struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    /// [`Precision::Fast`]를 8비트 정수 커널로 계산할지. 아니면 FP32 커널을 쓴다.
    pub integer: bool,
    timeout: Duration,
    lost: Arc<Mutex<Option<String>>>,
    pipelines: Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
    arena: Mutex<Arena>,
    pub used_bytes: Arc<AtomicUsize>,
}

#[derive(Default)]
struct Arena {
    slots: Vec<wgpu::Buffer>,
    /// 회전 위치 부호의 코사인과 사인. 실행할 때마다 채운다.
    turns: Vec<Turn>,
    input: Option<wgpu::Buffer>,
    output: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    /// 버퍼를 새로 만들 때마다 늘어난다. 묶음이 가진 연결 정보가 낡았는지 알려 준다.
    generation: u64,
}

struct Turn {
    buffer: wgpu::Buffer,
    /// 담긴 표의 밑, 머리 폭, 첫 자리, 행 수.
    holds: Option<(Option<u32>, usize, usize, usize)>,
}

/// GPU가 가진 키와 값의 사본.
#[derive(Debug)]
pub(crate) struct Mirror {
    buffer: wgpu::Buffer,
    /// 원본과 같은 자리의 수.
    pub valid: usize,
    /// 한 번이라도 쓴 덩어리의 수.
    touched: usize,
    /// 장치의 메모리 사용량에서 이 사본의 몫. 버릴 때 되돌린다.
    _share: Share,
}

/// 장치 메모리 예산에서 빌린 몫.
#[derive(Debug)]
struct Share {
    used: Arc<AtomicUsize>,
    bytes: usize,
}

impl Share {
    fn take(gpu: &Gpu, bytes: usize, budget: usize, what: &str) -> Result<Self> {
        let used = gpu.used_bytes.fetch_add(bytes, Ordering::Relaxed);
        // 예산을 넘었으면 여기서 버려지며 예약을 되돌린다.
        let share = Self {
            used: gpu.used_bytes.clone(),
            bytes,
        };
        if used.saturating_add(bytes) > budget {
            return Err(Error::OutOfMemory(format!(
                "{what} need {bytes} bytes, {used} of the {budget} byte budget are in use"
            )));
        }
        Ok(share)
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn adapter(backend: wgpu::Backends, software: bool) -> Result<wgpu::Adapter> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = backend;
    // 간접 실행은 쓰지 않는다. 이 검증을 켜 두면 파이프라인을 만들 때마다 간접 실행용 객체도 만드는데,
    // 드라이버에 따라 한 번에 1초가 걸린다(Intel 30.0.100.9836에서 확인).
    desc.flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: software,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| Error::Unsupported(format!("no adapter for {backend:?}: {e}")))?;
    if !software && adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return Err(Error::Unsupported(
            "only a software rasterizer is available".into(),
        ));
    }
    Ok(adapter)
}

impl Gpu {
    pub fn open(adapter: &wgpu::Adapter, timeout: Duration, integer: bool) -> Result<Arc<Self>> {
        // 미리 번역한 셰이더는 DirectX용뿐이다.
        let extra = if adapter.get_info().backend == wgpu::Backend::Dx12 {
            wgpu::Features::PASSTHROUGH_SHADERS & adapter.features()
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ace"),
            required_features: extra,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| Error::Unsupported(format!("device creation failed: {e}")))?;
        let lost = Arc::new(Mutex::new(None));
        let sink = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            lock(&sink).get_or_insert(format!("{reason:?} {message}"));
        });
        // 처리하지 않은 오류의 기본 동작은 패닉이다. 기록해 두고 실행 결과로 돌려준다.
        let sink = lost.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            lock(&sink).get_or_insert(e.to_string());
        }));
        Ok(Arc::new(Self {
            info: adapter.get_info(),
            integer,
            device,
            queue,
            timeout,
            lost,
            pipelines: Mutex::default(),
            arena: Mutex::default(),
            used_bytes: Arc::default(),
        }))
    }

    pub fn check(&self) -> Result<()> {
        match &*lock(&self.lost) {
            Some(m) => Err(Error::DeviceLost(m.clone())),
            None => Ok(()),
        }
    }

    fn fail(&self, message: String) -> Error {
        lock(&self.lost).get_or_insert(message.clone());
        Error::DeviceLost(message)
    }

    fn pipeline(&self, source: String) -> Arc<wgpu::ComputePipeline> {
        let mut cache = lock(&self.pipelines);
        if let Some(p) = cache.get(&source) {
            return p.clone();
        }
        let pipeline = self
            .precompiled(&source)
            .and_then(Result::ok)
            .unwrap_or_else(|| self.compute(&self.translate(&source), None));
        cache.entry(source).or_insert(Arc::new(pipeline)).clone()
    }

    /// 8비트 정수 행렬 곱. 이 장치가 받아들이지 않으면 장치를 버리지 않고 오류만 돌려준다.
    fn integer_matmul(&self, format: Format) -> Result<Arc<wgpu::ComputePipeline>> {
        let source = shaders::integer_matmul(format);
        let mut cache = lock(&self.pipelines);
        if let Some(p) = cache.get(&source) {
            return Ok(p.clone());
        }
        let pipeline = match self.precompiled(&source) {
            Some(result) => result?,
            // FXC는 바이트 내적을 여러 명령으로 풀어 쓴다. 그럴 바에는 FP32 커널이 낫다.
            None if self.info.backend == wgpu::Backend::Dx12 => {
                return Err(Error::Unsupported(
                    "the device does not accept precompiled shaders".into(),
                ));
            }
            None => self.guarded(|| self.compute(&self.translate(&source), None))?,
        };
        Ok(cache.entry(source).or_insert(Arc::new(pipeline)).clone())
    }

    fn translate(&self, source: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
    }

    /// 미리 번역한 셰이더로 만든다. 이 원본이나 이 백엔드에 맞는 것이 없으면 `None`이다.
    #[allow(unsafe_code)]
    fn precompiled(&self, source: &str) -> Option<Result<wgpu::ComputePipeline>> {
        let accepted = self.info.backend == wgpu::Backend::Dx12
            && self
                .device
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS);
        let dxil = accepted.then(|| dxil::find(source)).flatten()?;
        // 번역한 셰이더에서는 wgpu가 배치를 알아낼 수 없다. 우리 셰이더는 언제나 읽는 버퍼, 쓰는 버퍼,
        // 파라미터 순서로 적는다.
        let count = |text: &str| source.matches(text).count() as u32;
        let read = count("var<storage, read>");
        let storage = read + count("var<storage, read_write>");
        let entries: Vec<_> = (0..=storage)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == storage {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding < read,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        Some(self.guarded(|| {
            let entry = wgpu::PassthroughShaderEntryPoint {
                name: "main".into(),
                // Metal에서만 쓰는 값이다.
                workgroup_size: (0, 0, 0),
            };
            // SAFETY: `source`를 번역한 것이고 바인딩도 `source`에서 셌다. 표가 원본과 어긋나지 않는지는 `dxil`의
            // 시험이, 이 장치에서 옳은 답을 내는지는 탐침이 확인한다.
            let module = unsafe {
                self.device.create_shader_module_passthrough(
                    wgpu::ShaderModuleDescriptorPassthrough {
                        entry_points: vec![entry].into(),
                        dxil: Some(dxil.into()),
                        ..Default::default()
                    },
                )
            };
            let group = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &entries,
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&group)],
                    immediate_size: 0,
                });
            self.compute(&module, Some(&layout))
        }))
    }

    /// 셰이더를 만들다 난 오류를 장치의 고장으로 기록하지 않고 돌려준다.
    fn guarded(
        &self,
        make: impl FnOnce() -> wgpu::ComputePipeline,
    ) -> Result<wgpu::ComputePipeline> {
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = make();
        let errors = [validation, internal].map(|scope| pollster::block_on(scope.pop()));
        match errors.into_iter().flatten().next() {
            Some(e) => Err(Error::Unsupported(format!("shader: {e}"))),
            None => Ok(pipeline),
        }
    }

    fn compute(
        &self,
        module: &wgpu::ShaderModule,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> wgpu::ComputePipeline {
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout,
                module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    // 셰이더가 공유 메모리를 읽기 전에 모두 쓴다.
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            })
    }

    fn buffer(&self, size: u64, usage: Usage) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size.max(16).next_multiple_of(16),
            usage,
            mapped_at_creation: false,
        })
    }

    /// 버퍼를 만든다. 메모리가 모자라면 장치를 버리지 않고 오류만 돌려준다.
    fn try_buffer(&self, bytes: usize, usage: Usage) -> Result<wgpu::Buffer> {
        let limits = self.device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if bytes as u64 > limit {
            return Err(Error::OutOfMemory(format!(
                "{bytes} byte buffer exceeds the device limit of {limit}"
            )));
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = self.buffer(bytes as u64, usage);
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(Error::OutOfMemory(e.to_string())),
            None => Ok(buffer),
        }
    }

    /// 버퍼를 만들고 채운다.
    fn upload(&self, bytes: &[u8]) -> Result<wgpu::Buffer> {
        let buffer = self.try_buffer(bytes.len(), Usage::STORAGE | Usage::COPY_DST)?;
        self.queue.write_buffer(&buffer, 0, bytes);
        // 제출하지 않으면 업로드용 임시 메모리가 다음 실행까지 쌓인다.
        self.queue.submit([]);
        self.check()?;
        Ok(buffer)
    }

    fn wait(&self, index: wgpu::SubmissionIndex) -> Result<()> {
        let wait = wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(self.timeout),
        };
        self.device
            .poll(wait)
            .map_err(|e| self.fail(format!("waiting for the device failed: {e}")))?;
        self.check()
    }
}

/// 단계 하나를 실행할 준비물.
struct Step {
    pipeline: Arc<wgpu::ComputePipeline>,
    /// 마지막은 항상 파라미터다.
    buffers: Vec<Bound>,
    params: wgpu::Buffer,
    kind: Kind,
    /// 출력 폭과 입력 폭.
    n: usize,
    k: usize,
    eps: f32,
    /// 정규화에서 한 행을 나눈 묶음의 수.
    parts: usize,
    heads: Heads,
}

/// 어텐션 단계의 모양.
#[derive(Clone, Copy, Default)]
struct Heads {
    queries: usize,
    keys: usize,
    dim: usize,
}

enum Bound {
    Input,
    Output,
    Slot(usize),
    /// `GpuRegion::turns`의 번호.
    Turn(usize),
    /// 키와 값. 실행할 때마다 다른 버퍼일 수 있다.
    Memory(usize),
    Owned(wgpu::Buffer),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    MatMul,
    Quantize,
    IntegerMatMul,
    Elements,
    Norm,
    Store,
    Attend,
}

pub(crate) struct GpuRegion {
    gpu: Arc<Gpu>,
    plan: Plan,
    steps: Vec<Step>,
    /// 자리마다 필요한 폭. 계획이 정한 자리 뒤에 전치한 입력과 출력, 양자화한 입력이 온다.
    slots: Vec<usize>,
    /// 쓰는 회전 위치 부호의 밑과 머리 폭.
    turns: Vec<(Option<f32>, usize)>,
    /// 저장소를 읽는 단계는 실행할 때 연결하므로 `None`이다.
    bindings: Mutex<(u64, Vec<Option<wgpu::BindGroup>>)>,
    budget: usize,
    _share: Share,
    max_rows: usize,
}

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

impl GpuRegion {
    /// 가중치를 올리고 셰이더를 컴파일한다. `budget`은 이 장치의 가중치 총량 상한이다.
    pub fn new(
        gpu: &Arc<Gpu>,
        mut plan: Plan,
        precision: Precision,
        budget: usize,
    ) -> Result<Self> {
        gpu.check()?;
        let weights = std::mem::take(&mut plan.weights);
        let bytes: usize = weights.iter().map(|w| padded_blocks(w) * 4).sum();
        let share = Share::take(gpu, bytes, budget, "weights")?;
        let mut region = Self {
            gpu: gpu.clone(),
            plan,
            steps: vec![],
            slots: vec![],
            turns: vec![],
            bindings: Mutex::new((0, vec![])),
            budget,
            _share: share,
            max_rows: MAX_ROWS,
        };
        for m in &region.plan.memories {
            if m.dim > MAX_HEAD || !m.dim.is_multiple_of(8) {
                return Err(Error::Unsupported(format!(
                    "GPU attention needs heads of up to {MAX_HEAD} values in multiples of 8, got {}",
                    m.dim
                )));
            }
        }
        let mut slots = region.plan.slots.clone();
        let input = slots.len();
        slots.push(region.plan.input_width);
        let output = slots.len();
        slots.push(region.plan.output_width);
        let integer =
            |w: &Weight| gpu.integer && precision == Precision::Fast && w.format != Format::F32;
        // 8비트 값은 네 개가 낱말 하나에 들어간다.
        let quantized = slots.len();
        if let Some(k) = weights
            .iter()
            .filter(|w| integer(w))
            .map(|w| w.inputs)
            .max()
        {
            slots.extend([k / 4, k / 256 * shaders::SIDE]);
        }

        let limits = gpu.device.limits();
        let widest = slots.iter().max().copied().unwrap_or(1) * 4;
        let room = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size) as usize;
        region.max_rows = MAX_ROWS.min(room / widest / TILE * TILE);
        if region.max_rows == 0 {
            return Err(Error::OutOfMemory(
                "one tile of rows exceeds the device limit".into(),
            ));
        }

        let mut buffers = Vec::with_capacity(weights.len());
        for w in &weights {
            buffers.push(gpu.upload(&weight_words(w))?);
        }
        let source = |s: Source| match s {
            Source::Input => Bound::Slot(input),
            Source::Slot(i) => Bound::Slot(i),
        };
        let mut steps = vec![Step::new(
            gpu,
            shaders::import(),
            vec![Bound::Input, Bound::Slot(input)],
            Kind::Elements,
            region.plan.input_width,
        )];
        // 지금 양자화해 둔 값. 같은 입력을 쓰는 행렬 곱이 이어지면 다시 만들지 않는다.
        let mut held = None;
        for stage in &region.plan.stages {
            let target = Bound::Slot(stage.slot.unwrap_or(output));
            let step = match &stage.op {
                Op::MatMul { src, weight } if integer(&weights[*weight]) => {
                    let w = &weights[*weight];
                    if held.replace(*src) != Some(*src) {
                        let bound = vec![
                            source(*src),
                            Bound::Slot(quantized),
                            Bound::Slot(quantized + 1),
                        ];
                        let text = shaders::quantize();
                        steps.push(Step::new(gpu, text, bound, Kind::Quantize, w.inputs));
                    }
                    let bound = vec![
                        Bound::Owned(buffers[*weight].clone()),
                        Bound::Slot(quantized),
                        Bound::Slot(quantized + 1),
                        target,
                    ];
                    let pipeline = gpu.integer_matmul(w.format)?;
                    Step {
                        k: w.inputs,
                        ..Step::with(gpu, pipeline, bound, Kind::IntegerMatMul, stage.width)
                    }
                }
                Op::MatMul { src, weight } => {
                    let w = &weights[*weight];
                    let bound = vec![Bound::Owned(buffers[*weight].clone()), source(*src), target];
                    Step {
                        k: w.inputs,
                        ..Step::new(
                            gpu,
                            shaders::matmul(w.format),
                            bound,
                            Kind::MatMul,
                            stage.width,
                        )
                    }
                }
                Op::RmsNorm { src, eps, groups } => Step {
                    eps: *eps,
                    parts: *groups,
                    ..Step::new(
                        gpu,
                        shaders::rms_norm(),
                        vec![source(*src), target],
                        Kind::Norm,
                        stage.width,
                    )
                },
                Op::Attention {
                    q,
                    k,
                    v,
                    shape,
                    memory,
                } => {
                    let heads = Heads {
                        queries: shape.heads,
                        keys: shape.kv_heads,
                        dim: stage.width / shape.heads,
                    };
                    let turn = (shape.rotary_base, heads.dim);
                    let known = region.turns.iter().position(|t| *t == turn);
                    let turn = known.unwrap_or_else(|| {
                        region.turns.push(turn);
                        region.turns.len() - 1
                    });
                    let bound = vec![
                        source(*k),
                        source(*v),
                        Bound::Turn(turn),
                        Bound::Memory(*memory),
                    ];
                    steps.push(Step {
                        heads,
                        ..Step::new(gpu, shaders::store(), bound, Kind::Store, stage.width)
                    });
                    let bound = vec![
                        source(*q),
                        Bound::Turn(turn),
                        Bound::Memory(*memory),
                        target,
                    ];
                    Step {
                        heads,
                        ..Step::new(gpu, shaders::attend(), bound, Kind::Attend, stage.width)
                    }
                }
                Op::Map { leaves, code } => {
                    let mut bound = vec![];
                    for leaf in leaves {
                        bound.push(match leaf {
                            Leaf::Value(s) => source(*s),
                            Leaf::Constant(c) => Bound::Owned(gpu.upload(bytemuck::cast_slice(c))?),
                        });
                    }
                    bound.push(target);
                    Step::new(
                        gpu,
                        shaders::map(leaves, code),
                        bound,
                        Kind::Elements,
                        stage.width,
                    )
                }
            };
            steps.push(step);
            // 자리는 다시 쓰인다. 덮어쓴 값의 양자화는 낡은 것이다.
            if stage.slot.is_some() && held == stage.slot.map(Source::Slot) {
                held = None;
            }
        }
        steps.push(Step::new(
            gpu,
            shaders::export(),
            vec![Bound::Slot(output), Bound::Output],
            Kind::Elements,
            region.plan.output_width,
        ));
        gpu.check()?;
        region.steps = steps;
        region.slots = slots;
        Ok(region)
    }

    /// 공용 버퍼를 필요한 만큼 키우고 연결 정보를 맞춘다. `kept`는 되돌릴 키와 값의 바이트 수다.
    fn prepare(&self, arena: &mut Arena, rows: usize, kept: usize) -> Result<()> {
        let gpu = &*self.gpu;
        let padded = rows.next_multiple_of(TILE);
        let fits =
            |b: Option<&wgpu::Buffer>, size: usize| b.is_some_and(|b| b.size() >= size as u64);
        let mut grown = false;
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        for (i, width) in self.slots.iter().enumerate() {
            let size = width * padded * 4;
            if !fits(arena.slots.get(i), size) {
                let b = gpu.buffer(size as u64, Usage::STORAGE);
                if i < arena.slots.len() {
                    arena.slots[i] = b;
                } else {
                    arena.slots.push(b);
                }
                grown = true;
            }
        }
        for (i, (_, dim)) in self.turns.iter().enumerate() {
            let size = dim * padded * 4;
            if !fits(arena.turns.get(i).map(|t| &t.buffer), size) {
                let buffer = gpu.buffer(size as u64, Usage::STORAGE | Usage::COPY_DST);
                let b = Turn {
                    buffer,
                    holds: None,
                };
                if i < arena.turns.len() {
                    arena.turns[i] = b;
                } else {
                    arena.turns.push(b);
                }
                grown = true;
            }
        }
        let (input, output) = (
            self.plan.input_width * rows * 4,
            self.plan.output_width * rows * 4,
        );
        for (buffer, size, usage) in [
            (&mut arena.input, input, Usage::STORAGE | Usage::COPY_DST),
            (&mut arena.output, output, Usage::STORAGE | Usage::COPY_SRC),
            (
                &mut arena.staging,
                output + kept,
                Usage::COPY_DST | Usage::MAP_READ,
            ),
        ] {
            if !fits(buffer.as_ref(), size) {
                *buffer = Some(gpu.buffer(size as u64, usage));
                grown = true;
            }
        }
        if grown {
            arena.generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            // 만들다 만 버퍼를 남기면 다음 호출이 그것을 쓴다.
            *arena = Arena::default();
            return Err(Error::OutOfMemory(e.to_string()));
        }
        let mut bindings = lock(&self.bindings);
        if bindings.0 != arena.generation {
            bindings.1 = self
                .steps
                .iter()
                .map(|s| {
                    let fixed = !s.buffers.iter().any(|b| matches!(b, Bound::Memory(_)));
                    fixed.then(|| s.bind(gpu, arena, &[]))
                })
                .collect();
            bindings.0 = arena.generation;
        }
        Ok(())
    }

    /// 키와 값의 사본을 `first + rows`자리까지 쓸 수 있게 하고 원본과 맞춘다.
    fn mirror(
        &self,
        memory: &mut Memory,
        first: usize,
        rows: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let gpu = &*self.gpu;
        let chunk = memory.shape.chunk_len() * 2;
        let need = (first + rows).div_ceil(CHUNK);
        // 원본에만 있는 자리가 남았으면 그 덩어리부터 다시 올린다.
        let kept = |m: &Mirror| {
            if m.valid < first {
                m.valid / CHUNK
            } else {
                first.div_ceil(CHUNK)
            }
        };
        let old = memory.mirror.take();
        let mut mirror = match old {
            Some(m) if m.buffer.size() >= (need * chunk) as u64 => m,
            old => {
                let bytes = need.next_power_of_two() * chunk;
                let share = Share::take(gpu, bytes, self.budget, "keys and values")?;
                let usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
                let buffer = gpu.try_buffer(bytes, usage)?;
                let mut valid = 0;
                if let Some(old) = &old {
                    let whole = kept(old);
                    let bytes = (whole * chunk) as u64;
                    encoder.copy_buffer_to_buffer(&old.buffer, 0, &buffer, 0, bytes);
                    valid = old.valid.min(whole * CHUNK);
                }
                Mirror {
                    buffer,
                    valid,
                    touched: valid.div_ceil(CHUNK),
                    _share: share,
                }
            }
        };
        let from = kept(&mirror);
        let stored = first.div_ceil(CHUNK);
        for (i, source) in memory.chunks[..stored].iter().enumerate().skip(from) {
            let at = (i * chunk) as u64;
            gpu.queue
                .write_buffer(&mirror.buffer, at, bytemuck::cast_slice(source));
        }
        // 잘라 낸 흐름이 남긴 값을 지운다. 가려진 자리에도 0을 곱하므로 유한하지 않은 값이 있으면 안 된다.
        let stale = mirror.touched.min(need);
        if stored < stale {
            let (at, end) = ((stored * chunk) as u64, (stale * chunk) as u64);
            encoder.clear_buffer(&mirror.buffer, at, Some(end - at));
        }
        mirror.touched = mirror.touched.max(need);
        mirror.valid = first;
        memory.mirror = Some(mirror);
        Ok(())
    }

    /// 회전 위치 부호의 표를 채운다. 이어지는 묶음이 같은 자리를 계산하면 그대로 쓴다.
    fn turn(&self, arena: &mut Arena, rows: usize, first: usize) {
        let quads = rows.next_multiple_of(TILE) / 4;
        for (turn, (base, dim)) in arena.turns.iter_mut().zip(&self.turns) {
            let key = (base.map(f32::to_bits), *dim, first, rows);
            if turn.holds == Some(key) {
                continue;
            }
            let half = dim / 2;
            let rotation = Rotation::new(*base, half);
            let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
            let mut table = vec![0f32; dim * quads * 4];
            for row in 0..rows {
                rotation.at(first + row, &mut cos, &mut sin);
                for (i, v) in cos.iter().chain(&sin).enumerate() {
                    table[i * quads * 4 + row] = *v;
                }
            }
            self.gpu
                .queue
                .write_buffer(&turn.buffer, 0, bytemuck::cast_slice(&table));
            turn.holds = Some(key);
        }
    }

    fn run_rows(
        &self,
        arena: &mut Arena,
        input: &[f32],
        output: &mut [f32],
        memories: &mut [Memory],
        first: usize,
    ) -> Result<Timing> {
        let gpu = &*self.gpu;
        let start = Instant::now();
        let rows = input.len() / self.plan.input_width;
        // 새 행이 닿는 덩어리만 되돌린다.
        let fresh = first / CHUNK..(first + rows).div_ceil(CHUNK);
        let kept: usize = memories
            .iter()
            .map(|m| m.shape.chunk_len() * 2 * fresh.len())
            .sum();
        self.prepare(arena, rows, kept)?;
        self.turn(arena, rows, first);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for m in memories.iter_mut() {
            self.mirror(m, first, rows, &mut encoder)?;
        }
        let (Some(source), Some(result), Some(staging)) =
            (&arena.input, &arena.output, &arena.staging)
        else {
            unreachable!("prepare fills every buffer");
        };
        gpu.queue
            .write_buffer(source, 0, bytemuck::cast_slice(input));
        for step in &self.steps {
            let words = step.words(rows, first);
            gpu.queue
                .write_buffer(&step.params, 0, bytemuck::cast_slice(&words));
        }
        {
            let bindings = lock(&self.bindings);
            let mut steps = self.steps.iter().zip(&bindings.1).peekable();
            while steps.peek().is_some() {
                let mut work = 0;
                let mut pass = encoder.begin_compute_pass(&Default::default());
                while work < SUBMIT_WORK
                    && let Some((step, bind)) = steps.next()
                {
                    let made;
                    let bind = match bind {
                        Some(b) => b,
                        None => {
                            made = step.bind(gpu, arena, memories);
                            &made
                        }
                    };
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, bind, &[]);
                    let (x, y) = step.groups(rows, first);
                    pass.dispatch_workgroups(x as u32, y as u32, 1);
                    if matches!(step.kind, Kind::MatMul | Kind::IntegerMatMul) {
                        work += rows * step.n * step.k;
                    }
                }
                drop(pass);
                if steps.peek().is_some() {
                    let next = gpu.device.create_command_encoder(&Default::default());
                    gpu.queue
                        .submit([std::mem::replace(&mut encoder, next).finish()]);
                }
            }
        }
        let bytes = std::mem::size_of_val(output) as u64;
        encoder.copy_buffer_to_buffer(result, 0, staging, 0, bytes);
        let mut to = bytes;
        for m in memories.iter() {
            let chunk = m.shape.chunk_len() as u64 * 2;
            let size = chunk * fresh.len() as u64;
            let mirror = m.mirror.as_ref().expect("made above");
            encoder.copy_buffer_to_buffer(
                &mirror.buffer,
                chunk * fresh.start as u64,
                staging,
                to,
                size,
            );
            to += size;
        }
        let index = gpu.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..to, move |r| {
            let _ = send.send(r);
        });
        let submitted = Instant::now();
        gpu.wait(index)?;
        // 가중치를 올리던 다른 스레드가 이 신호를 넘겨받아 아직 전하는 중일 수 있다.
        if !matches!(receive.recv_timeout(gpu.timeout), Ok(Ok(()))) {
            return Err(gpu.fail("the result buffer could not be mapped".into()));
        }
        let finished = Instant::now();
        {
            let view = staging
                .get_mapped_range(0..to)
                .map_err(|e| gpu.fail(format!("the result buffer could not be read: {e}")))?;
            let (values, mut stored) = view.split_at(bytes as usize);
            output.copy_from_slice(bytemuck::cast_slice(values));
            for m in memories.iter_mut() {
                for chunk in m.writable(first, rows) {
                    let (now, later) = stored.split_at(std::mem::size_of_val(chunk));
                    chunk.copy_from_slice(bytemuck::cast_slice(now));
                    stored = later;
                }
                m.mirror.as_mut().expect("made above").valid = first + rows;
            }
        }
        staging.unmap();
        Ok(Timing {
            prepare: submitted - start,
            execute: finished - submitted,
            read_back: finished.elapsed(),
        })
    }
}

impl Region for GpuRegion {
    fn input_width(&self) -> usize {
        self.plan.input_width
    }
    fn output_width(&self) -> usize {
        self.plan.output_width
    }

    fn run(&self, input: &[f32], output: &mut [f32]) -> Result<Timing> {
        self.advance(input, output, &mut [], 0)
    }
}

impl Stateful for GpuRegion {
    fn advance(
        &self,
        input: &[f32],
        output: &mut [f32],
        memories: &mut [Memory],
        first: usize,
    ) -> Result<Timing> {
        self.gpu.check()?;
        check_memories(&self.plan, memories)?;
        check_shape(&self.plan, input, output)?;
        let mut arena = lock(&self.gpu.arena);
        let mut total = Timing::default();
        let (iw, ow) = (self.plan.input_width, self.plan.output_width);
        for (i, (x, o)) in input
            .chunks(self.max_rows * iw)
            .zip(output.chunks_mut(self.max_rows * ow))
            .enumerate()
        {
            let t = self.run_rows(&mut arena, x, o, memories, first + i * self.max_rows)?;
            total.prepare += t.prepare;
            total.execute += t.execute;
            total.read_back += t.read_back;
        }
        Ok(total)
    }
}

impl Step {
    fn new(gpu: &Gpu, source: String, buffers: Vec<Bound>, kind: Kind, n: usize) -> Self {
        Self::with(gpu, gpu.pipeline(source), buffers, kind, n)
    }

    fn with(
        gpu: &Gpu,
        pipeline: Arc<wgpu::ComputePipeline>,
        buffers: Vec<Bound>,
        kind: Kind,
        n: usize,
    ) -> Self {
        Self {
            pipeline,
            buffers,
            params: gpu.buffer(32, Usage::UNIFORM | Usage::COPY_DST),
            kind,
            n,
            k: n,
            eps: 0.0,
            parts: 1,
            heads: Heads::default(),
        }
    }

    /// 셰이더가 읽는 파라미터.
    fn words(&self, rows: usize, first: usize) -> [u32; 8] {
        let quads = (rows.next_multiple_of(TILE) / 4) as u32;
        let rows = rows as u32;
        if matches!(self.kind, Kind::Store | Kind::Attend) {
            let Heads { queries, keys, dim } = self.heads;
            let scale = 1.0 / (dim as f32).sqrt();
            return [
                rows,
                quads,
                first as u32,
                (queries / keys) as u32,
                (dim / 2) as u32,
                keys as u32,
                scale.to_bits(),
                CHUNK as u32,
            ];
        }
        [
            rows,
            quads,
            (self.n / self.parts) as u32,
            self.k as u32,
            self.k.div_ceil(256) as u32,
            4,
            8,
            self.eps.to_bits(),
        ]
    }

    /// 실행할 작업 묶음의 수.
    fn groups(&self, rows: usize, first: usize) -> (usize, usize) {
        let quads = rows.next_multiple_of(TILE) / 4;
        // 원소마다 도는 셰이더는 줄마다 65,535개로 센다.
        let folded = |items: usize| {
            let groups = items.div_ceil(shaders::MAP_THREADS);
            if groups <= 65_535 {
                (groups, 1)
            } else {
                (65_535, groups.div_ceil(65_535))
            }
        };
        match self.kind {
            Kind::MatMul => (self.n.div_ceil(shaders::GROUP_OUTPUTS), quads / 4),
            Kind::Quantize => (
                (self.k / 256 * quads).div_ceil(shaders::QUANTIZE_THREADS),
                1,
            ),
            Kind::IntegerMatMul => (
                quads * 4 / shaders::INTEGER_ROWS,
                self.n.div_ceil(shaders::INTEGER_OUTPUTS),
            ),
            Kind::Norm => (quads, self.parts),
            Kind::Elements => folded(self.n * quads),
            Kind::Store => {
                let pairs = (first % 2 + rows).div_ceil(2);
                folded(self.heads.keys * self.heads.dim * pairs)
            }
            Kind::Attend => (self.heads.queries, rows.div_ceil(shaders::ATTEND_ROWS)),
        }
    }

    /// `arena`와 `memories`의 버퍼는 미리 준비돼 있어야 한다.
    fn bind(&self, gpu: &Gpu, arena: &Arena, memories: &[Memory]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = self
            .buffers
            .iter()
            .map(|b| match b {
                Bound::Input => arena.input.as_ref().expect("prepared"),
                Bound::Output => arena.output.as_ref().expect("prepared"),
                Bound::Slot(i) => &arena.slots[*i],
                Bound::Turn(i) => &arena.turns[*i].buffer,
                Bound::Memory(i) => &memories[*i].mirror.as_ref().expect("prepared").buffer,
                Bound::Owned(b) => b,
            })
            .chain([&self.params])
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }
}

/// 장치에 올릴 낱말 수.
fn padded_blocks(w: &Weight) -> usize {
    w.inputs.div_ceil(256) * w.outputs * shaders::block_words(w.format)
}

/// 셰이더가 읽는 배치로 바꾼다. Q4_K는 파일과 같은 바이트를 그대로 쓴다.
fn weight_words(w: &Weight) -> std::borrow::Cow<'_, [u8]> {
    let block = shaders::block_words(w.format) * 4;
    match w.format {
        Format::Q4K => (&w.data[..]).into(),
        Format::Q6K => {
            let mut out = Vec::with_capacity(padded_blocks(w) * 4);
            for b in w.data.chunks_exact(210) {
                out.extend_from_slice(b);
                out.extend_from_slice(&[0, 0]);
            }
            out.into()
        }
        Format::F32 if w.inputs.is_multiple_of(256) => (&w.data[..]).into(),
        Format::F32 => {
            let mut out = Vec::with_capacity(padded_blocks(w) * 4);
            for row in w.data.chunks_exact(w.inputs * 4) {
                out.extend_from_slice(row);
                out.resize(out.len().next_multiple_of(block), 0);
            }
            out.into()
        }
    }
}
