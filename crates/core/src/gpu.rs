//! wgpu compute backend for candidate batch scoring.
//!
//! The optimizer keeps the working canvas (now up to 512 x 512) on the CPU.
//! Each layer it uploads a batch of random candidate shapes and asks the GPU
//! to score all of them in parallel: one workgroup per candidate, 64 threads
//! per workgroup, workgroup-shared reductions. Scoring is weighted (see
//! `generator.rs`): the shader reads per-pixel importance weights (paintable
//! pixels) or per-pixel spill costs (transparent pixels) in addition to the
//! target, canvas state and current errors. The local refinement and the
//! rescue phase stay on the CPU. When anything fails (no adapter, shader or
//! device error) the generator transparently falls back to the CPU scorer.
//!
//! The device/queue can be shared with eframe's `egui-wgpu` render state; the
//! crate uses the same wgpu version as eframe 0.38 (wgpu 30).

use std::num::NonZeroU64;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};

use crate::generator::{CanvasState, Candidate, CandidateScore};
use crate::model::{BackgroundMode, HALF_CANVAS};
use crate::target::TargetCanvas;

const CANDIDATE_SIZE: usize = 32;
const RESULT_SIZE: usize = 32;

/// Shared wgpu device/queue plus adapter information.
#[derive(Clone)]
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
}

impl GpuContext {
    /// Creates a standalone wgpu instance + adapter + device (CLI, tests).
    ///
    /// In the GUI the context is built from eframe's `RenderState` instead.
    pub fn new_standalone() -> Result<Self, String> {
        pollster::block_on(async {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::all();
            let instance = wgpu::Instance::new(desc);
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("nenhum adaptador GPU compatível: {e}"))?;
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return Err(format!("apenas adaptador de CPU encontrado ({})", info.name));
            }
            let limits = adapter.limits();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("forza-vinyl-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                })
                .await
                .map_err(|e| format!("falha ao criar o dispositivo GPU: {e}"))?;
            Ok(Self {
                device,
                queue,
                adapter_name: info.name,
                backend: format!("{:?}", info.backend),
            })
        })
    }

    /// Human readable label, e.g. `NVIDIA GeForce RTX 3060 Ti (Vulkan)`.
    pub fn label(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    width: u32,
    height: u32,
    candidate_count: u32,
    spill_cost: f32,
    half_canvas: f32,
    px_size: f32,
    pad0: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCandidate {
    kind: u32,
    x: f32,
    y: f32,
    scale_x: f32,
    scale_y: f32,
    rotation: f32,
    pad0: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
struct GpuResult {
    gain: f32,
    color_r: f32,
    color_g: f32,
    color_b: f32,
    covered: u32,
    spill: u32,
    pad0: u32,
    pad1: u32,
}

impl GpuResult {
    fn to_score(self) -> CandidateScore {
        if self.covered == 0 {
            return CandidateScore {
                gain: f32::NEG_INFINITY,
                color: [0, 0, 0],
                mean: [self.color_r, self.color_g, self.color_b],
                covered: 0,
                spill: self.spill,
            };
        }
        let mean = [self.color_r, self.color_g, self.color_b];
        CandidateScore {
            gain: self.gain,
            color: [
                mean[0].round().clamp(0.0, 255.0) as u8,
                mean[1].round().clamp(0.0, 255.0) as u8,
                mean[2].round().clamp(0.0, 255.0) as u8,
            ],
            mean,
            covered: self.covered,
            spill: self.spill,
        }
    }
}

const SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    candidate_count: u32,
    spill_cost: f32,
    half_canvas: f32,
    px_size: f32,
    pad0: f32,
    pad1: f32,
};

struct Candidate {
    kind: u32,
    x: f32,
    y: f32,
    scale_x: f32,
    scale_y: f32,
    rotation: f32,
    pad0: f32,
    pad1: f32,
};

struct ScoreResult {
    gain: f32,
    color_r: f32,
    color_g: f32,
    color_b: f32,
    covered: u32,
    spill: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> candidates: array<Candidate>;
@group(0) @binding(2) var<storage, read> targets: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> states: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> errors: array<f32>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> results: array<ScoreResult>;

var<workgroup> sh_w: array<f32, 64>;
var<workgroup> sh_r: array<f32, 64>;
var<workgroup> sh_g: array<f32, 64>;
var<workgroup> sh_b: array<f32, 64>;
var<workgroup> sh_t2: array<f32, 64>;
var<workgroup> sh_err: array<f32, 64>;
var<workgroup> sh_spilln: array<f32, 64>;
var<workgroup> sh_spillc: array<f32, 64>;
var<workgroup> sh_n: array<f32, 64>;

const PI: f32 = 3.141592653589793;
const HALF_NATIVE: f32 = 64.0;
const TRI_TOP: f32 = 55.43039;
const TRI_BOTTOM: f32 = -55.430412;
const TRI_SLOPE: f32 = 0.5773503;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let ci = wg.x;
    let c = candidates[ci];
    let w = params.width;
    let h = params.height;

    var sw: f32 = 0.0;
    var sr: f32 = 0.0;
    var sg: f32 = 0.0;
    var sb: f32 = 0.0;
    var st2: f32 = 0.0;
    var serr: f32 = 0.0;
    var sspilln: f32 = 0.0;
    var sspillc: f32 = 0.0;
    var sn: f32 = 0.0;

    let rot = c.rotation * PI / 180.0;
    let cs = cos(rot);
    let sn2 = sin(rot);
    let inv_sx = 1.0 / c.scale_x;
    let inv_sy = 1.0 / c.scale_y;

    // Conservative AABB: the canonical shapes all live inside [-64, 64]^2.
    let hx = HALF_NATIVE * (abs(c.scale_x * cs) + abs(c.scale_y * sn2));
    let hy = HALF_NATIVE * (abs(c.scale_x * sn2) + abs(c.scale_y * cs));
    let fx0 = floor((c.x - hx + params.half_canvas) / params.px_size);
    let fx1 = ceil((c.x + hx + params.half_canvas) / params.px_size);
    let fy0 = floor((params.half_canvas - (c.y + hy)) / params.px_size);
    let fy1 = ceil((params.half_canvas - (c.y - hy)) / params.px_size);

    let x0 = max(i32(fx0), 0);
    let x1 = min(i32(fx1), i32(w));
    let y0 = max(i32(fy0), 0);
    let y1 = min(i32(fy1), i32(h));

    if (x1 > x0 && y1 > y0) {
        let bw = u32(x1 - x0);
        let bh = u32(y1 - y0);
        let total = bw * bh;
        var idx: u32 = lid;
        loop {
            if (idx >= total) {
                break;
            }
            let px = x0 + i32(idx % bw);
            let py = y0 + i32(idx / bw);
            let wx = -params.half_canvas + (f32(px) + 0.5) * params.px_size;
            let wy = params.half_canvas - (f32(py) + 0.5) * params.px_size;
            let dx = wx - c.x;
            let dy = wy - c.y;
            let u = cs * dx + sn2 * dy;
            let v = -sn2 * dx + cs * dy;
            let lx = u * inv_sx;
            let ly = v * inv_sy;

            var inside = false;
            if (c.kind == 0u) {
                inside = abs(lx) <= HALF_NATIVE && abs(ly) <= HALF_NATIVE;
            } else if (c.kind == 1u) {
                inside = lx * lx + ly * ly <= HALF_NATIVE * HALF_NATIVE;
            } else if (c.kind == 2u) {
                inside = ly >= TRI_BOTTOM && ly <= TRI_TOP && abs(lx) <= (TRI_TOP - ly) * TRI_SLOPE;
            } else {
                inside = lx >= -HALF_NATIVE && ly <= HALF_NATIVE && lx + ly <= 0.0;
            }

            if (inside) {
                let pi = u32(py) * w + u32(px);
                let tg = targets[pi];
                if (tg.w > 0.5) {
                    let wi = weights[pi];
                    sw = sw + wi;
                    sr = sr + wi * tg.x;
                    sg = sg + wi * tg.y;
                    sb = sb + wi * tg.z;
                    st2 = st2 + wi * (tg.x * tg.x + tg.y * tg.y + tg.z * tg.z);
                    serr = serr + errors[pi];
                    sn = sn + 1.0;
                } else {
                    let st = states[pi];
                    if (st.w < 0.5) {
                        sspilln = sspilln + 1.0;
                        sspillc = sspillc + weights[pi];
                    }
                }
            }
            idx = idx + 64u;
        }
    }

    sh_w[lid] = sw;
    sh_r[lid] = sr;
    sh_g[lid] = sg;
    sh_b[lid] = sb;
    sh_t2[lid] = st2;
    sh_err[lid] = serr;
    sh_spilln[lid] = sspilln;
    sh_spillc[lid] = sspillc;
    sh_n[lid] = sn;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid < stride) {
            sh_w[lid] = sh_w[lid] + sh_w[lid + stride];
            sh_r[lid] = sh_r[lid] + sh_r[lid + stride];
            sh_g[lid] = sh_g[lid] + sh_g[lid + stride];
            sh_b[lid] = sh_b[lid] + sh_b[lid + stride];
            sh_t2[lid] = sh_t2[lid] + sh_t2[lid + stride];
            sh_err[lid] = sh_err[lid] + sh_err[lid + stride];
            sh_spilln[lid] = sh_spilln[lid] + sh_spilln[lid + stride];
            sh_spillc[lid] = sh_spillc[lid] + sh_spillc[lid + stride];
            sh_n[lid] = sh_n[lid] + sh_n[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid == 0u) {
        let count = sh_n[0];
        let wsum = sh_w[0];
        var res: ScoreResult;
        if (count < 1.0 || wsum <= 0.0) {
            res.gain = -3.0e38;
            res.color_r = 0.0;
            res.color_g = 0.0;
            res.color_b = 0.0;
            res.covered = 0u;
            res.spill = u32(sh_spilln[0]);
            res.pad0 = 0u;
            res.pad1 = 0u;
        } else {
            let mr = sh_r[0] / wsum;
            let mg = sh_g[0] / wsum;
            let mb = sh_b[0] / wsum;
            let after = sh_t2[0] - (sh_r[0] * sh_r[0] + sh_g[0] * sh_g[0] + sh_b[0] * sh_b[0]) / wsum;
            let gain = sh_err[0] - after - sh_spillc[0];
            res.gain = gain;
            res.color_r = mr;
            res.color_g = mg;
            res.color_b = mb;
            res.covered = u32(count);
            res.spill = u32(sh_spilln[0]);
            res.pad0 = 0u;
            res.pad1 = 0u;
        }
        results[ci] = res;
    }
}
"#;

/// GPU scorer bound to one `TargetCanvas` (and its dimensions/state buffers).
pub struct GpuScorer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,

    params_buf: wgpu::Buffer,
    targets_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    states_buf: wgpu::Buffer,
    errors_buf: wgpu::Buffer,
    candidates_buf: wgpu::Buffer,
    results_buf: wgpu::Buffer,
    results_read: wgpu::Buffer,

    width: u32,
    height: u32,
    px_size: f32,
    candidate_capacity: usize,
}

impl GpuScorer {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &TargetCanvas,
        initial: &CanvasState,
    ) -> Result<Self, String> {
        if target.width != target.height {
            return Err("o backend GPU espera um canvas quadrado".to_string());
        }
        let device = device.clone();
        let queue = queue.clone();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forza_vinyl_score_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<GpuParams>() as u64),
                },
                count: None,
            },
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_ro(4),
            storage_ro(5),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("forza_vinyl_score_bgl"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("forza_vinyl_score_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("forza_vinyl_score_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pixel_count = target.len();
        let create = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        let params_buf = create(
            "fvr_params",
            std::mem::size_of::<GpuParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let targets_buf = create(
            "fvr_targets",
            (pixel_count * 16) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let weights_buf = create(
            "fvr_weights",
            (pixel_count * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let states_buf = create(
            "fvr_states",
            (pixel_count * 16) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let errors_buf = create(
            "fvr_errors",
            (pixel_count * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        // Initial uploads: targets/weights are static, states/errors follow the CPU canvas.
        let target_pixels = build_target_pixels(target);
        let state_pixels = build_state_pixels(target, initial);
        queue.write_buffer(&targets_buf, 0, bytemuck::cast_slice(&target_pixels));
        queue.write_buffer(&weights_buf, 0, bytemuck::cast_slice(&target.weight));
        queue.write_buffer(&states_buf, 0, bytemuck::cast_slice(&state_pixels));
        queue.write_buffer(&errors_buf, 0, bytemuck::cast_slice(&initial.err));

        let candidate_capacity = 0usize; // forces allocation on first batch
        let candidates_buf = create(
            "fvr_candidates",
            (CANDIDATE_SIZE * 64) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let results_buf = create(
            "fvr_results",
            (RESULT_SIZE * 64) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let results_read = create(
            "fvr_results_read",
            (RESULT_SIZE * 64) as u64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let bind_group = make_bind_group(
            &device,
            &bind_group_layout,
            &params_buf,
            &candidates_buf,
            &targets_buf,
            &states_buf,
            &errors_buf,
            &weights_buf,
            &results_buf,
        );

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            bind_group,
            params_buf,
            targets_buf,
            weights_buf,
            states_buf,
            errors_buf,
            candidates_buf,
            results_buf,
            results_read,
            width: target.width,
            height: target.height,
            px_size: target.px_size,
            candidate_capacity,
        })
    }

    fn ensure_capacity(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.candidate_capacity {
            return Ok(());
        }
        let cap = needed.next_power_of_two().max(512);
        let candidate_bytes = (CANDIDATE_SIZE * cap) as u64;
        let result_bytes = (RESULT_SIZE * cap) as u64;
        let create = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        self.candidates_buf = create(
            "fvr_candidates",
            candidate_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.results_buf = create(
            "fvr_results",
            result_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        self.results_read = create(
            "fvr_results_read",
            result_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        self.bind_group = make_bind_group(
            &self.device,
            &self.bind_group_layout,
            &self.params_buf,
            &self.candidates_buf,
            &self.targets_buf,
            &self.states_buf,
            &self.errors_buf,
            &self.weights_buf,
            &self.results_buf,
        );
        self.candidate_capacity = cap;
        Ok(())
    }

    /// Scores a batch of random candidates on the GPU.
    pub(crate) fn score_batch(&mut self, candidates: &[Candidate]) -> Result<Vec<CandidateScore>, String> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_capacity(candidates.len())?;
        let n = candidates.len();

        let gpu_cands: Vec<GpuCandidate> = candidates
            .iter()
            .map(|c| GpuCandidate {
                kind: c.kind.gpu_code(),
                x: c.x,
                y: c.y,
                scale_x: c.scale_x,
                scale_y: c.scale_y,
                rotation: c.rotation,
                pad0: 0.0,
                pad1: 0.0,
            })
            .collect();
        self.queue
            .write_buffer(&self.candidates_buf, 0, bytemuck::cast_slice(&gpu_cands));

        let params = GpuParams {
            width: self.width,
            height: self.height,
            candidate_count: n as u32,
            spill_cost: 0.0,
            half_canvas: HALF_CANVAS,
            px_size: self.px_size,
            pad0: 0.0,
            pad1: 0.0,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fvr_score_encoder") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fvr_score_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(n as u32, 1, 1);
        }
        let result_bytes = (RESULT_SIZE * n) as u64;
        encoder.copy_buffer_to_buffer(&self.results_buf, 0, &self.results_read, 0, result_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.results_read.slice(0..result_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("falha ao mapear resultados da GPU: {e:?}")),
            Err(_) => return Err("canal de mapeamento da GPU foi fechado".to_string()),
        }

        let scores = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| format!("falha ao ler resultados da GPU: {e:?}"))?;
            let results: &[GpuResult] = bytemuck::cast_slice(&view[..RESULT_SIZE * n]);
            results.iter().map(|r| r.to_score()).collect::<Vec<_>>()
        };
        self.results_read.unmap();
        Ok(scores)
    }

    /// Uploads the changed rectangle `[x0, x1) x [y0, y1)` of the CPU canvas
    /// state and errors to the GPU buffers (row by row).
    pub(crate) fn sync_region(
        &mut self,
        _target: &TargetCanvas,
        state: &CanvasState,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<(), String> {
        let x0 = x0.min(self.width);
        let x1 = x1.min(self.width);
        let y0 = y0.min(self.height);
        let y1 = y1.min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return Ok(());
        }
        let span = (x1 - x0) as usize;
        let mut row_states: Vec<[f32; 4]> = Vec::with_capacity(span);
        let mut row_errs: Vec<f32> = Vec::with_capacity(span);
        for y in y0..y1 {
            row_states.clear();
            row_errs.clear();
            let base = (y * self.width) as usize;
            for x in x0..x1 {
                let i = base + x as usize;
                let c = state.canvas[i];
                row_states.push([c[0], c[1], c[2], if state.painted[i] { 1.0 } else { 0.0 }]);
                row_errs.push(state.err[i]);
            }
            let state_off = (base + x0 as usize) as u64 * 16;
            let err_off = (base + x0 as usize) as u64 * 4;
            self.queue
                .write_buffer(&self.states_buf, state_off, bytemuck::cast_slice(&row_states));
            self.queue
                .write_buffer(&self.errors_buf, err_off, bytemuck::cast_slice(&row_errs));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params_buf: &wgpu::Buffer,
    candidates_buf: &wgpu::Buffer,
    targets_buf: &wgpu::Buffer,
    states_buf: &wgpu::Buffer,
    errors_buf: &wgpu::Buffer,
    weights_buf: &wgpu::Buffer,
    results_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let entries = [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: params_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: candidates_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: targets_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: states_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 4,
            resource: errors_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 5,
            resource: weights_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 6,
            resource: results_buf.as_entire_binding(),
        },
    ];
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("forza_vinyl_score_bg"),
        layout,
        entries: &entries,
    })
}

fn build_target_pixels(target: &TargetCanvas) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(target.len());
    for i in 0..target.len() {
        let t = target.target_rgb[i];
        let opaque = match target.background {
            BackgroundMode::Solid(_) => 1.0,
            BackgroundMode::Transparent => {
                if target.opaque[i] {
                    1.0
                } else {
                    0.0
                }
            }
        };
        out.push([t[0], t[1], t[2], opaque]);
    }
    out
}

fn build_state_pixels(target: &TargetCanvas, state: &CanvasState) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(target.len());
    for i in 0..target.len() {
        let c = state.canvas[i];
        let painted = if target.background.is_transparent() {
            state.painted[i] || target.opaque[i]
        } else {
            true
        };
        out.push([c[0], c[1], c[2], if painted { 1.0 } else { 0.0 }]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{
        generate, score_candidate_cpu, GenerationConfig, QualityPreset, ShapeSelection, DEFAULT_EDGE_EMPHASIS,
    };
    use crate::model::{ShapeKind, CANVAS_WORLD, NATIVE_SIZE};
    use crate::target::TargetCanvas;
    use image::{Rgba, RgbaImage};
    use std::sync::atomic::AtomicBool;

    fn synthetic(w: u32, h: u32) -> RgbaImage {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let r = (255.0 * fx) as u8;
                let g = (255.0 * fy) as u8;
                let b = (255.0 * ((fx + fy) * 0.5)) as u8;
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        img
    }

    #[test]
    fn gpu_scores_match_cpu_scores_including_weights() {
        let ctx = match GpuContext::new_standalone() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("pulando teste de GPU: {e}");
                return;
            }
        };
        // Transparent image with sharp edges -> exercises weighted scoring and
        // per-pixel spill costs at the same time.
        let mut src = RgbaImage::from_pixel(48, 48, Rgba([0, 0, 0, 0]));
        for y in 8..40 {
            for x in 10..38 {
                let c = if x < 24 { Rgba([230, 40, 40, 255]) } else { Rgba([30, 60, 220, 255]) };
                src.put_pixel(x, y, c);
            }
        }
        let target = TargetCanvas::from_source(&src, 160, BackgroundMode::Transparent, DEFAULT_EDGE_EMPHASIS);
        let state = CanvasState::new(&target);
        let mut scorer = GpuScorer::new(&ctx.device, &ctx.queue, &target, &state).expect("gpu scorer init");
        let cands = vec![
            Candidate { kind: ShapeKind::Square, x: -20.0, y: 10.0, scale_x: 0.6, scale_y: 0.4, rotation: 33.0 },
            Candidate { kind: ShapeKind::Circle, x: 0.0, y: 0.0, scale_x: 1.5, scale_y: 0.8, rotation: 0.0 },
            Candidate { kind: ShapeKind::Triangle, x: 30.0, y: -25.0, scale_x: 0.7, scale_y: 0.9, rotation: 190.0 },
            Candidate {
                kind: ShapeKind::RightTriangle,
                x: -60.0,
                y: -40.0,
                scale_x: 1.1,
                scale_y: 1.3,
                rotation: 271.0,
            },
            Candidate { kind: ShapeKind::Circle, x: 120.0, y: 120.0, scale_x: 0.2, scale_y: 0.2, rotation: 10.0 },
            Candidate { kind: ShapeKind::Square, x: 0.0, y: 0.0, scale_x: 1.6, scale_y: 1.2, rotation: 0.0 },
            Candidate { kind: ShapeKind::Circle, x: 5.0, y: -3.0, scale_x: 0.9, scale_y: 0.5, rotation: 15.0 },
        ];
        let gpu = scorer.score_batch(&cands).expect("gpu score");
        let cpu: Vec<_> = cands.iter().map(|c| score_candidate_cpu(&target, &state, c)).collect();
        assert_eq!(gpu.len(), cpu.len());
        for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(g.covered, c.covered, "candidate {i} covered");
            assert_eq!(g.spill, c.spill, "candidate {i} spill");
            if c.covered == 0 {
                // Both scorers reject the candidate; colours/gain are irrelevant.
                continue;
            }
            let scale = c.gain.abs().max(1.0);
            assert!(
                (g.gain - c.gain).abs() / scale < 3e-3,
                "candidate {i}: gpu gain {} vs cpu gain {}",
                g.gain,
                c.gain
            );
            for ch in 0..3 {
                assert!((g.color[ch] as i32 - c.color[ch] as i32).abs() <= 1, "candidate {i} colour");
            }
        }
    }

    #[test]
    fn gpu_generation_works_and_matches_cpu_quality() {
        let ctx = match GpuContext::new_standalone() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("pulando teste de GPU: {e}");
                return;
            }
        };
        let src = synthetic(64, 64);
        let mut config = GenerationConfig {
            shape_count: 20,
            seed: 11,
            preset: QualityPreset::Draft,
            enabled: ShapeSelection::all(),
            background: BackgroundMode::Solid([12, 34, 56]),
            use_gpu: true,
            edge_emphasis: DEFAULT_EDGE_EMPHASIS,
            smooth_bias: true,
            compact: false,
            auto_stop: false,
            structured: false,
        };
        let cancel = AtomicBool::new(false);
        let gpu_out = generate(&src, &config, Some(&ctx), &cancel, &mut |_| {});
        assert!(gpu_out.backend_used.starts_with("GPU"), "backend: {}", gpu_out.backend_used);
        assert!(!gpu_out.layers.is_empty());
        assert!(gpu_out.layers.iter().all(|l| l.scale_x > 0.0 && l.scale_y > 0.0));

        config.use_gpu = false;
        let cpu_out = generate(&src, &config, None, &cancel, &mut |_| {});
        assert!(cpu_out.backend_used.starts_with("CPU"));
        // GPU uses a larger random batch and CPU refinement for both paths, so
        // its plain RMSE should be comparable (not worse by a wide margin).
        assert!(
            gpu_out.rmse <= cpu_out.rmse + 10.0,
            "gpu rmse {} vs cpu rmse {}",
            gpu_out.rmse,
            cpu_out.rmse
        );
    }

    #[test]
    fn transforms_are_well_formed() {
        assert_eq!(std::mem::size_of::<GpuCandidate>(), CANDIDATE_SIZE);
        assert_eq!(std::mem::size_of::<GpuResult>(), RESULT_SIZE);
        assert_eq!(std::mem::size_of::<GpuParams>(), 32);
        assert_eq!(CANVAS_WORLD / NATIVE_SIZE, 2.0);
    }
}
