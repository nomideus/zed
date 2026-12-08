use crate::{CompositorGpuHint, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use gpui::{
    AtlasTextureId, Background, Bounds, DevicePixels, GpuSpecs, LiquidGlass,
    LiquidGlassBackdropGroup, Path, Point, PrimitiveBatch, ScaledPixels, Scene, Size,
    get_gamma_correction_ratios,
};
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// Shader variant for backends with storage buffer support: the shared shader
/// logic plus the storage-buffer instance transport.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for WebGL2, which has no storage buffers: the shared shader
/// logic plus the texture-based instance transport.
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text rendering requires dual-source blending, which WebGL2 lacks, so
/// this variant only ever runs with the storage-buffer transport. The `enable`
/// directive must precede all declarations.
const SUBPIXEL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

const LIQUID_GLASS_SHADERS: &str = gpui::LIQUID_GLASS_WGSL;

const GLASS_BLIT_SHADER: &str = r#"
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;

struct BlitVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_id: u32) -> BlitVarying {
    let x = f32((vertex_id << 1u) & 2u);
    let y = f32(vertex_id & 2u);
    var out: BlitVarying;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_blit(input: BlitVarying) -> @location(0) vec4<f32> {
    return textureSampleLevel(t_src, s_src, input.uv, 0.0);
}
"#;

const GLASS_BLUR_SHADER: &str = r#"
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(1) @binding(0) var<uniform> blur_params: vec4<f32>;

struct BlurVarying {
    @builtin(position) position: vec4<f32>,
}

const BLUR_W0: f32 = 0.391178;
const BLUR_W1: f32 = 0.244714;
const BLUR_W2: f32 = 0.059697;
const BLUR_T1: f32 = 1.877541;
const BLUR_T2: f32 = 3.768941;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_id: u32) -> BlurVarying {
    let x = f32((vertex_id << 1u) & 2u);
    let y = f32(vertex_id & 2u);
    var out: BlurVarying;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_glass_blur(input: BlurVarying) -> @location(0) vec4<f32> {
    let center = input.position.xy * blur_params.xy;
    let step_dir = blur_params.xy - vec2<f32>(1.0);
    let inv_size = 1.0 / vec2<f32>(textureDimensions(t_src));
    let min_c = vec2<f32>(0.5);
    let max_c = blur_params.zw;
    let tap0 = textureSampleLevel(t_src, s_src, clamp(center, min_c, max_c) * inv_size, 0.0) * BLUR_W0;
    let tap1p = textureSampleLevel(t_src, s_src, clamp(center + step_dir * BLUR_T1, min_c, max_c) * inv_size, 0.0) * BLUR_W1;
    let tap1n = textureSampleLevel(t_src, s_src, clamp(center - step_dir * BLUR_T1, min_c, max_c) * inv_size, 0.0) * BLUR_W1;
    let tap2p = textureSampleLevel(t_src, s_src, clamp(center + step_dir * BLUR_T2, min_c, max_c) * inv_size, 0.0) * BLUR_W2;
    let tap2n = textureSampleLevel(t_src, s_src, clamp(center - step_dir * BLUR_T2, min_c, max_c) * inv_size, 0.0) * BLUR_W2;
    return tap0 + tap1p + tap1n + tap2p + tap2n;
}
"#;

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathSprite {
    bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug)]
#[repr(C)]
struct PathRasterizationVertex {
    xy_position: Point<ScaledPixels>,
    st_position: Point<f32>,
    color: Background,
    bounds: Bounds<ScaledPixels>,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    quads: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_rasterization: wgpu::RenderPipeline,
    paths: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    #[allow(dead_code)]
    surfaces: wgpu::RenderPipeline,
    liquid_glass: Option<wgpu::RenderPipeline>,
    glass_backdrop: Option<wgpu::RenderPipeline>,
    glass_blit: wgpu::RenderPipeline,
    glass_blur: wgpu::RenderPipeline,
}

/// One frame allocation of instance data, ready to bind.
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the WebGL texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    liquid_glass: InstanceBinding,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    surfaces: wgpu::BindGroupLayout,
    glass_blur_params: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // WebGL2 has no storage buffers. A uint texture keeps the records available to both shader
    // stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// Offscreen scene texture allocated lazily when a frame contains `LiquidGlass`.
struct GlassResources {
    width: u32,
    height: u32,
    scene_texture: wgpu::Texture,
    scene_view: wgpu::TextureView,
    scene_blit_bind_group: wgpu::BindGroup,
    blur_params_buffer: wgpu::Buffer,
    blur_params_bind_group: wgpu::BindGroup,
    blur_params_capacity: usize,
    blur_params_stride: u32,
    backdrop: Option<GlassBackdrop>,
}

/// Mipmapped copy of one batch's backdrop region, placed at the texture origin.
///
/// Sized to the largest region seen since the last resize, rounded up to
/// `GLASS_BACKDROP_GRANULARITY`, so a frame does not reallocate it per batch.
struct GlassBackdrop {
    width: u32,
    height: u32,
    mip_count: u32,
    texture: wgpu::Texture,
    mip_views: Vec<wgpu::TextureView>,
    bind_group: wgpu::BindGroup,
    mip_source_bind_groups: Vec<wgpu::BindGroup>,
    blur_scratch_texture: wgpu::Texture,
    blur_scratch_view: wgpu::TextureView,
    blur_scratch_bind_group: wgpu::BindGroup,
}

const GLASS_BACKDROP_GRANULARITY: u32 = 64;
const GLASS_BACKDROP_MAX_MIPS: u32 = 7;

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    /// `None` for an offscreen renderer, which draws into `readback` instead.
    surface: Option<wgpu::Surface<'static>>,
    readback: Option<Readback>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    #[allow(dead_code)]
    surface_sampler: wgpu::Sampler,
    glass_sampler: wgpu::Sampler,
    #[allow(dead_code)]
    surface_uniform_buffer: wgpu::Buffer,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    path_globals_bind_group: wgpu::BindGroup,
    instance_data: InstanceData,
    path_intermediate_texture: Option<wgpu::Texture>,
    path_intermediate_view: Option<wgpu::TextureView>,
    path_msaa_texture: Option<wgpu::Texture>,
    path_msaa_view: Option<wgpu::TextureView>,
    glass_resources: Option<GlassResources>,
}

/// Offscreen render target plus the buffer its pixels are copied into.
struct Readback {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    /// wgpu requires buffer rows aligned to `COPY_BYTES_PER_ROW_ALIGNMENT`.
    padded_bytes_per_row: u32,
}

impl WgpuResources {
    fn invalidate_intermediate_textures(&mut self) {
        self.path_intermediate_texture = None;
        self.path_intermediate_view = None;
        self.path_msaa_texture = None;
        self.path_msaa_view = None;
        self.glass_resources = None;
    }
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    resources: Option<WgpuResources>,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Arc<WgpuAtlas>,
    path_globals_offset: u64,
    gamma_offset: u64,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    uses_webgl_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    adapter_info: wgpu::AdapterInfo,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    last_error: Arc<Mutex<Option<String>>>,
    failed_frame_count: u32,
    device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    surface_configured: bool,
    needs_redraw: bool,
    /// Reused each frame for the batch-annotated copy of `Scene::liquid_glass`.
    liquid_glass_scratch: Vec<LiquidGlass>,
    /// Reused each frame for planned `LiquidGlass` backdrop snapshot groups.
    liquid_glass_groups_scratch: Vec<LiquidGlassBackdropGroup>,
    /// Precomputed dynamic uniform buffer bytes for separable Gaussian backdrop blur passes.
    glass_blur_params_scratch: Vec<u8>,
}

impl WgpuRenderer {
    fn resources(&self) -> &WgpuResources {
        self.resources
            .as_ref()
            .expect("GPU resources not available")
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        self.resources
            .as_mut()
            .expect("GPU resources not available")
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            // Fall back to the display handle already provided via InstanceDescriptor::display.
            raw_display_handle: None,
            raw_window_handle: window_handle.as_raw(),
        };

        // Use the existing context's instance if available, otherwise create a new one.
        // The surface must be created with the same instance that will be used for
        // adapter selection, otherwise wgpu will panic.
        let instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone())
            .unwrap_or_else(|| WgpuContext::instance(Box::new(window.clone())));

        // Safety: The caller guarantees that the window handle is valid for the
        // lifetime of this renderer. In practice, the RawWindow struct is created
        // from the native window handles and the surface is dropped before the window.
        let surface = unsafe {
            instance
                .create_surface_unsafe(target)
                .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        let context = match ctx_ref.as_mut() {
            Some(context) => {
                context.check_compatible_with_surface(&surface)?;
                context
            }
            None => ctx_ref.insert(WgpuContext::new(instance, &surface, compositor_gpu)?),
        };

        let atlas = Arc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            Some(surface),
            config,
            compositor_gpu,
            atlas,
        )
    }

    /// Creates a renderer without a window. Frames are drawn with
    /// [`render_to_pixels`](Self::render_to_pixels) and read back as RGBA, for
    /// hosts that present frames themselves, such as a terminal.
    pub fn new_offscreen(context: &WgpuContext, size: Size<DevicePixels>) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(
            None,
            context,
            None,
            WgpuSurfaceConfig {
                size,
                transparent: false,
                preferred_present_mode: None,
            },
            None,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Arc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, Some(surface), config, None, atlas)
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: Option<wgpu::Surface<'static>>,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Arc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let surface_caps = match &surface {
            Some(surface) => surface.get_capabilities(&context.adapter),
            // Offscreen frames are read back as RGBA, the layout image consumers expect.
            None => wgpu::SurfaceCapabilities {
                formats: vec![wgpu::TextureFormat::Rgba8Unorm],
                present_modes: vec![wgpu::PresentMode::Fifo],
                alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
                usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
            },
        };
        let preferred_formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let surface_format = preferred_formats
            .iter()
            .find(|f| surface_caps.formats.contains(f))
            .copied()
            .or_else(|| surface_caps.formats.iter().find(|f| !f.is_srgb()).copied())
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    context.adapter.get_info().name
                )
            })?;

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            context.adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let device = Arc::clone(&context.device);
        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        // Configure the surface immediately. The adapter selection process already validated
        // that this adapter can successfully configure this surface.
        if let Some(surface) = &surface {
            surface.configure(&context.device, &surface_config);
        }

        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new(&context.adapter, surface_format);
        let uses_webgl_instance_data = context.uses_webgl_instance_data();
        let dual_source_blending =
            context.supports_dual_source_blending() && !uses_webgl_instance_data;
        let bind_group_layouts = Self::create_bind_group_layouts(&device, uses_webgl_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            &bind_group_layouts,
            surface_format,
            alpha_mode,
            rendering_params.path_sample_count,
            dual_source_blending,
            uses_webgl_instance_data,
        );

        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let surface_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("surface_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let glass_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("glass_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let surface_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface_uniform_buffer"),
            size: std::mem::size_of::<SurfaceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment as u64;
        let globals_size = std::mem::size_of::<GlobalParams>() as u64;
        let gamma_size = std::mem::size_of::<GammaParams>() as u64;
        let path_globals_offset = globals_size.next_multiple_of(uniform_alignment);
        let gamma_offset = (path_globals_offset + globals_size).next_multiple_of(uniform_alignment);

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: gamma_offset + gamma_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_webgl_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            // Every frame allocation is exposed as one storage-buffer binding, so
            // its backing buffer must satisfy both the allocation and binding limits.
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = (2 * 1024 * 1024).min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };

        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: 0,
                        size: Some(NonZeroU64::new(globals_size).unwrap()),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: Some(NonZeroU64::new(gamma_size).unwrap()),
                    }),
                },
            ],
        });

        let path_globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path_globals_bind_group"),
            layout: &bind_group_layouts.globals,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: path_globals_offset,
                        size: Some(NonZeroU64::new(globals_size).unwrap()),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &globals_buffer,
                        offset: gamma_offset,
                        size: Some(NonZeroU64::new(gamma_size).unwrap()),
                    }),
                },
            ],
        });

        let adapter_info = context.adapter.get_info();

        let last_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let last_error_clone = Arc::clone(&last_error);
        device.on_uncaptured_error(Arc::new(move |error| {
            let mut guard = last_error_clone.lock().unwrap();
            *guard = Some(error.to_string());
        }));

        let resources = WgpuResources {
            device,
            queue,
            surface,
            readback: None,
            pipelines,
            bind_group_layouts,
            atlas_sampler,
            surface_sampler,
            glass_sampler,
            surface_uniform_buffer,
            globals_buffer,
            globals_bind_group,
            path_globals_bind_group,
            instance_data,
            // Defer intermediate texture creation to first draw call via ensure_intermediate_textures().
            // This avoids panics when the device/surface is in an invalid state during initialization.
            path_intermediate_texture: None,
            path_intermediate_view: None,
            path_msaa_texture: None,
            path_msaa_view: None,
            glass_resources: None,
        };

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            resources: Some(resources),
            surface_config,
            atlas,
            path_globals_offset,
            gamma_offset,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            uses_webgl_instance_data,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            adapter_info,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            last_error,
            failed_frame_count: 0,
            device_lost: context.device_lost_flag(),
            surface_configured: true,
            needs_redraw: false,
            liquid_glass_scratch: Vec::new(),
            liquid_glass_groups_scratch: Vec::new(),
            glass_blur_params_scratch: Vec::new(),
        })
    }

    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_webgl_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_webgl_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let surfaces = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfaces_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SurfaceParams>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let glass_blur_params = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass_blur_params_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(16),
                },
                count: None,
            }],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            texture,
            surfaces,
            glass_blur_params,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        path_sample_count: u32,
        dual_source_blending: bool,
        uses_webgl_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/zed/issues",
                device.features(),
            );
        }
        let dual_source_blending =
            dual_source_blending && device_has_feature && !uses_webgl_instance_data;

        let shader_source = if uses_webgl_instance_data {
            WEBGL_SHADERS
        } else {
            STORAGE_BUFFER_SHADERS
        };
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_shaders"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let subpixel_shader_module = if dual_source_blending {
            Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_subpixel_shaders"),
                source: wgpu::ShaderSource::Wgsl(SUBPIXEL_SHADERS.into()),
            }))
        } else {
            None
        };

        let blend_mode = match alpha_mode {
            wgpu::CompositeAlphaMode::PreMultiplied => {
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
            }
            _ => wgpu::BlendState::ALPHA_BLENDING,
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               sample_count: u32,
                               module: &wgpu::ShaderModule| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let path_rasterization = create_pipeline(
            "path_rasterization",
            "vs_path_rasterization",
            "fs_path_rasterization",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleList,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            path_sample_count,
            &shader_module,
        );

        let paths_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let paths = create_pipeline(
            "paths",
            "vs_path",
            "fs_path",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: Some(paths_blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            1,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_subpixel_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                1,
                subpixel_module,
            ))
        } else {
            None
        };

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            1,
            &shader_module,
        );

        let surfaces = create_pipeline(
            "surfaces",
            "vs_surface",
            "fs_surface",
            &layouts.globals,
            &layouts.surfaces,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target)],
            1,
            &shader_module,
        );

        let (liquid_glass, glass_backdrop) = if !uses_webgl_instance_data {
            let glass_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_liquid_glass_shader"),
                source: wgpu::ShaderSource::Wgsl(LIQUID_GLASS_SHADERS.into()),
            });
            let liquid_glass = create_pipeline(
                "liquid_glass",
                "vs_liquid_glass",
                "fs_liquid_glass",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                1,
                &glass_module,
            );
            let backdrop = create_pipeline(
                "glass_backdrop",
                "vs_glass_backdrop",
                "fs_glass_backdrop",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleList,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                1,
                &glass_module,
            );
            (Some(liquid_glass), Some(backdrop))
        } else {
            (None, None)
        };

        let glass_blit = {
            let blit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_glass_blit_shader"),
                source: wgpu::ShaderSource::Wgsl(GLASS_BLIT_SHADER.into()),
            });
            let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glass_blit_layout"),
                bind_group_layouts: &[Some(&layouts.texture)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass_blit"),
                layout: Some(&blit_layout),
                vertex: wgpu::VertexState {
                    module: &blit_module,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &blit_module,
                    entry_point: Some("fs_blit"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let glass_blur = {
            let blur_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_glass_blur_shader"),
                source: wgpu::ShaderSource::Wgsl(GLASS_BLUR_SHADER.into()),
            });
            let blur_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("glass_blur_layout"),
                bind_group_layouts: &[Some(&layouts.texture), Some(&layouts.glass_blur_params)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass_blur"),
                layout: Some(&blur_layout),
                vertex: wgpu::VertexState {
                    module: &blur_module,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &blur_module,
                    entry_point: Some("fs_glass_blur"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        WgpuPipelines {
            quads,
            shadows,
            path_rasterization,
            paths,
            underlines,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            surfaces,
            liquid_glass,
            glass_backdrop,
            glass_blit,
            glass_blur,
        }
    }

    fn create_path_intermediate(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_intermediate"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_msaa_if_needed(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> Option<(wgpu::Texture, wgpu::TextureView)> {
        if sample_count <= 1 {
            return None;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("path_msaa"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Some((texture, view))
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width != self.surface_config.width || height != self.surface_config.height {
            let clamped_width = width.min(self.max_texture_size);
            let clamped_height = height.min(self.max_texture_size);

            if clamped_width != width || clamped_height != height {
                warn!(
                    "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                     Clamping to ({}, {}). Window content may not fill the entire window.",
                    width, height, self.max_texture_size, clamped_width, clamped_height
                );
            }

            self.surface_config.width = clamped_width.max(1);
            self.surface_config.height = clamped_height.max(1);
            let surface_config = self.surface_config.clone();

            let Some(resources) = self.resources.as_mut() else {
                return;
            };

            // Wait for any in-flight GPU work to complete before destroying textures
            if let Err(e) = resources.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            }) {
                warn!("Failed to poll device during resize: {e:?}");
            }

            // Destroy old textures before allocating new ones to avoid GPU memory spikes
            if let Some(ref texture) = resources.path_intermediate_texture {
                texture.destroy();
            }
            if let Some(ref texture) = resources.path_msaa_texture {
                texture.destroy();
            }
            if let Some(glass) = resources.glass_resources.take() {
                glass.scene_texture.destroy();
                glass.blur_params_buffer.destroy();
                if let Some(backdrop) = glass.backdrop {
                    backdrop.texture.destroy();
                    backdrop.blur_scratch_texture.destroy();
                }
            }

            if let Some(surface) = &resources.surface {
                surface.configure(&resources.device, &surface_config);
            }

            // Invalidate intermediate textures - they will be lazily recreated
            // in draw() after we confirm the surface is healthy. This avoids
            // panics when the device/surface is in an invalid state during resize.
            resources.invalidate_intermediate_textures();
        }
    }

    fn ensure_intermediate_textures(&mut self) {
        if self.resources().path_intermediate_texture.is_some() {
            return;
        }

        let format = self.surface_config.format;
        let width = self.surface_config.width;
        let height = self.surface_config.height;
        let path_sample_count = self.rendering_params.path_sample_count;
        let resources = self.resources_mut();

        let (t, v) = Self::create_path_intermediate(&resources.device, format, width, height);
        resources.path_intermediate_texture = Some(t);
        resources.path_intermediate_view = Some(v);

        let (path_msaa_texture, path_msaa_view) = Self::create_msaa_if_needed(
            &resources.device,
            format,
            width,
            height,
            path_sample_count,
        )
        .map(|(t, v)| (Some(t), Some(v)))
        .unwrap_or((None, None));
        resources.path_msaa_texture = path_msaa_texture;
        resources.path_msaa_view = path_msaa_view;
    }

    fn ensure_glass_resources(&mut self) {
        let width = self.surface_config.width.max(1);
        let height = self.surface_config.height.max(1);
        let format = self.surface_config.format;
        let resources = self.resources_mut();
        if resources
            .glass_resources
            .as_ref()
            .is_some_and(|g| g.width == width && g.height == height)
        {
            return;
        }
        if let Some(old) = resources.glass_resources.take() {
            old.scene_texture.destroy();
            old.blur_params_buffer.destroy();
            if let Some(backdrop) = old.backdrop {
                backdrop.texture.destroy();
                backdrop.blur_scratch_texture.destroy();
            }
        }

        let scene_texture = resources.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glass_scene_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene_view = scene_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let scene_blit_bind_group = Self::glass_texture_bind_group(resources, &scene_view);
        let blur_params_stride = resources
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(16);
        let blur_params_capacity = 16usize;
        let blur_params_buffer = resources.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glass_blur_params_buffer"),
            size: (blur_params_capacity * blur_params_stride as usize) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blur_params_bind_group = Self::glass_blur_params_bind_group(
            &resources.device,
            &resources.bind_group_layouts.glass_blur_params,
            &blur_params_buffer,
        );

        resources.glass_resources = Some(GlassResources {
            width,
            height,
            scene_texture,
            scene_view,
            scene_blit_bind_group,
            blur_params_buffer,
            blur_params_bind_group,
            blur_params_capacity,
            blur_params_stride,
            backdrop: None,
        });
    }

    fn glass_blur_params_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass_blur_params_bind_group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(16),
                }),
            }],
        })
    }

    fn glass_texture_bind_group(
        resources: &WgpuResources,
        view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass_texture_bind_group"),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.glass_sampler),
                    },
                ],
            })
    }

    /// Grows the backdrop texture so it holds every batch region of this frame.
    fn ensure_glass_backdrop(&mut self, min_width: u32, min_height: u32) {
        let format = self.surface_config.format;
        let resources = self.resources_mut();
        let Some(glass) = resources.glass_resources.as_ref() else {
            return;
        };
        // Not clamped to the viewport: a multiple of the granularity halves exactly
        // down every mip, so the mip texel grid, and with it the blurred result, does
        // not depend on how large the cached texture happens to be.
        let max_dimension = resources.device.limits().max_texture_dimension_2d
            / GLASS_BACKDROP_GRANULARITY
            * GLASS_BACKDROP_GRANULARITY;
        let round_up = |value: u32| {
            value
                .max(1)
                .next_multiple_of(GLASS_BACKDROP_GRANULARITY)
                .min(max_dimension)
        };
        let width = round_up(min_width).max(glass.backdrop.as_ref().map_or(0, |b| b.width));
        let height = round_up(min_height).max(glass.backdrop.as_ref().map_or(0, |b| b.height));
        if glass
            .backdrop
            .as_ref()
            .is_some_and(|b| b.width >= width && b.height >= height)
        {
            return;
        }

        let mip_count =
            (u32::BITS - width.max(height).leading_zeros()).clamp(1, GLASS_BACKDROP_MAX_MIPS);
        let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glass_backdrop_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = Self::glass_texture_bind_group(resources, &full_view);
        let mip_views: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("glass_backdrop_mip_view"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let mip_source_bind_groups = mip_views
            .iter()
            .take(mip_count.saturating_sub(1) as usize)
            .map(|view| Self::glass_texture_bind_group(resources, view))
            .collect();
        let blur_scratch_texture = resources.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glass_blur_scratch_texture"),
            size: wgpu::Extent3d {
                width: (width / 2).max(1),
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let blur_scratch_view =
            blur_scratch_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let blur_scratch_bind_group = Self::glass_texture_bind_group(resources, &blur_scratch_view);

        if let Some(glass) = resources.glass_resources.as_mut() {
            if let Some(old) = glass.backdrop.take() {
                old.texture.destroy();
                old.blur_scratch_texture.destroy();
            }
            glass.backdrop = Some(GlassBackdrop {
                width,
                height,
                mip_count,
                texture,
                mip_views,
                bind_group,
                mip_source_bind_groups,
                blur_scratch_texture,
                blur_scratch_view,
                blur_scratch_bind_group,
            });
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };

        if new_alpha_mode != self.surface_config.alpha_mode {
            self.surface_config.alpha_mode = new_alpha_mode;
            let surface_config = self.surface_config.clone();
            let path_sample_count = self.rendering_params.path_sample_count;
            let dual_source_blending = self.dual_source_blending;
            let uses_webgl_instance_data = self.uses_webgl_instance_data;
            let Some(resources) = self.resources.as_mut() else {
                return;
            };
            if let Some(surface) = &resources.surface {
                surface.configure(&resources.device, &surface_config);
            }
            resources.pipelines = Self::create_pipelines(
                &resources.device,
                &resources.bind_group_layouts,
                surface_config.format,
                surface_config.alpha_mode,
                path_sample_count,
                dual_source_blending,
                uses_webgl_instance_data,
            );
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Arc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.dual_source_blending
    }

    pub fn gpu_specs(&self) -> GpuSpecs {
        GpuSpecs {
            is_software_emulated: self.adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: self.adapter_info.name.clone(),
            driver_name: self.adapter_info.driver.clone(),
            driver_info: self.adapter_info.driver_info.clone(),
        }
    }

    pub fn gpu_context(&self) -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
        let resources = self.resources();
        (resources.device.clone(), resources.queue.clone())
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if self.surface_configured {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.surface_configured = false;
            }
            return false;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        if !self.surface_configured {
            return false;
        }

        let last_error = self.last_error.lock().unwrap().take();
        if let Some(error) = last_error {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                if let Some(res) = self.resources.as_mut() {
                    res.invalidate_intermediate_textures();
                }
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }

        self.atlas.before_frame();

        let Some(surface) = self.resources().surface.as_ref() else {
            log::error!("draw() called on an offscreen renderer; use render_to_pixels()");
            return false;
        };
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&self.resources().device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&self.resources().device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                *self.last_error.lock().unwrap() =
                    Some("Surface texture validation error".to_string());
                return false;
            }
        };

        // Now that we know the surface is healthy, ensure intermediate textures exist
        self.ensure_intermediate_textures();

        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.write_globals();

        if let Err(error) = self.record_frame(scene, &frame_view) {
            log::error!("{error:#}");
            self.resources().queue.submit(std::iter::empty());
            return false;
        }

        frame.present();
        true
    }

    fn write_globals(&self) {
        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };

        let globals = GlobalParams {
            viewport_size: [
                self.surface_config.width as f32,
                self.surface_config.height as f32,
            ],
            premultiplied_alpha: if self.surface_config.alpha_mode
                == wgpu::CompositeAlphaMode::PreMultiplied
            {
                1
            } else {
                0
            },
            pad: 0,
        };

        let path_globals = GlobalParams {
            premultiplied_alpha: 0,
            ..globals
        };

        {
            let resources = self.resources();
            resources.queue.write_buffer(
                &resources.globals_buffer,
                0,
                bytemuck::bytes_of(&globals),
            );
            resources.queue.write_buffer(
                &resources.globals_buffer,
                self.path_globals_offset,
                bytemuck::bytes_of(&path_globals),
            );
            resources.queue.write_buffer(
                &resources.globals_buffer,
                self.gamma_offset,
                bytemuck::bytes_of(&gamma_params),
            );
        }
    }

    /// Renders `scene` offscreen and copies it into `pixels` as tightly packed
    /// RGBA rows. `pixels` must hold `width * height * 4` bytes. Blocks until
    /// the GPU finished, so the caller can hand the pixels on right away.
    pub fn render_to_pixels(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        pixels: &mut [u8],
    ) -> Result<()> {
        anyhow::ensure!(
            self.resources().surface.is_none(),
            "render_to_pixels needs a renderer from new_offscreen"
        );
        anyhow::ensure!(!self.device_lost(), "the GPU device was lost");
        let width = (size.width.0.max(1) as u32).min(self.max_texture_size);
        let height = (size.height.0.max(1) as u32).min(self.max_texture_size);
        let unpadded_bytes_per_row = width * 4;
        anyhow::ensure!(
            pixels.len() == unpadded_bytes_per_row as usize * height as usize,
            "pixel buffer does not match {width}x{height}"
        );

        self.update_drawable_size(size);
        self.atlas.before_frame();
        self.ensure_intermediate_textures();
        self.ensure_readback(width, height);
        self.write_globals();

        let view = self
            .resources()
            .readback
            .as_ref()
            .map(|readback| readback.view.clone())
            .context("readback target was just created")?;
        self.record_frame(scene, &view)?;

        let resources = self.resources();
        let readback = resources
            .readback
            .as_ref()
            .context("readback target was just created")?;
        let mut encoder =
            resources
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback_encoder"),
                });
        encoder.copy_texture_to_buffer(
            readback.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(readback.padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = resources.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        resources
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| anyhow::anyhow!("waiting for the GPU: {error:?}"))?;
        receiver
            .recv()
            .context("the readback map callback never ran")?
            .map_err(|error| anyhow::anyhow!("mapping the readback buffer: {error}"))?;

        {
            let mapped = slice.get_mapped_range();
            let padded = readback.padded_bytes_per_row as usize;
            let unpadded = unpadded_bytes_per_row as usize;
            for (source, target) in mapped
                .chunks_exact(padded)
                .zip(pixels.chunks_exact_mut(unpadded))
            {
                target.copy_from_slice(&source[..unpadded]);
            }
        }
        readback.buffer.unmap();

        if let Some(error) = self.last_error.lock().unwrap().take() {
            anyhow::bail!("GPU error during offscreen frame: {error}");
        }
        Ok(())
    }

    fn ensure_readback(&mut self, width: u32, height: u32) {
        let format = self.surface_config.format;
        let resources = self.resources_mut();
        if resources
            .readback
            .as_ref()
            .is_some_and(|readback| readback.width == width && readback.height == height)
        {
            return;
        }
        let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("readback_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let padded_bytes_per_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = resources.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buffer"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        resources.readback = Some(Readback {
            texture,
            view,
            buffer,
            width,
            height,
            padded_bytes_per_row,
        });
    }

    fn record_frame(&mut self, scene: &Scene, frame_view: &wgpu::TextureView) -> Result<()> {
        let use_glass_target =
            !scene.liquid_glass.is_empty() && self.resources().pipelines.liquid_glass.is_some();
        // Taken out of self for the frame, since recording borrows self mutably.
        let mut liquid_glass = std::mem::take(&mut self.liquid_glass_scratch);
        let mut liquid_glass_groups = std::mem::take(&mut self.liquid_glass_groups_scratch);
        if use_glass_target {
            scene.plan_liquid_glass_batches(
                self.surface_config.width,
                self.surface_config.height,
                &mut liquid_glass,
                &mut liquid_glass_groups,
            );
        } else {
            liquid_glass.clear();
            liquid_glass_groups.clear();
        }
        let mut instance_offset = 0;
        let instance_bindings = self
            .write_instances(scene, &liquid_glass, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites, {} liquid glass",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.liquid_glass.len(),
                )
            })?;

        if use_glass_target {
            self.ensure_glass_resources();
            let (max_width, max_height) = liquid_glass_groups
                .iter()
                .fold((0.0f32, 0.0f32), |(w, h), g| {
                    (w.max(g.rect[2]), h.max(g.rect[3]))
                });
            self.ensure_glass_backdrop(max_width.ceil() as u32, max_height.ceil() as u32);
            self.upload_glass_blur_params(&liquid_glass_groups);
        }
        let active_view: wgpu::TextureView = if use_glass_target {
            self.resources()
                .glass_resources
                .as_ref()
                .expect("glass resources ensured")
                .scene_view
                .clone()
        } else {
            frame_view.clone()
        };

        let mut encoder =
            self.resources()
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                });

        {
            let mut next_group_idx = 0usize;
            let mut next_blur_slot = 0usize;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &active_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            for batch in scene.batches() {
                match batch {
                    PrimitiveBatch::Quads(range) => self.draw_instances(
                        &instance_bindings.quads,
                        &self.resources().pipelines.quads,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Shadows(range) => self.draw_instances(
                        &instance_bindings.shadows,
                        &self.resources().pipelines.shadows,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Paths(range) => {
                        let paths = &scene.paths[range];
                        if paths.is_empty() {
                            continue;
                        }

                        drop(pass);
                        let rasterized = self.draw_paths_to_intermediate(
                            &mut encoder,
                            paths,
                            &mut instance_offset,
                        )?;

                        pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("main_pass_continued"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &active_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                                depth_slice: None,
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });

                        if rasterized {
                            self.draw_paths_from_intermediate(
                                paths,
                                &mut instance_offset,
                                &mut pass,
                            )?;
                        }
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_instances(
                        &instance_bindings.underlines,
                        &self.resources().pipelines.underlines,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => self.draw_sprites(
                        &instance_bindings.monochrome_sprites,
                        texture_id,
                        &self.resources().pipelines.mono_sprites,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        let resources = self.resources();
                        self.draw_sprites(
                            &instance_bindings.subpixel_sprites,
                            texture_id,
                            resources
                                .pipelines
                                .subpixel_sprites
                                .as_ref()
                                .unwrap_or(&resources.pipelines.mono_sprites),
                            instance_range(range),
                            &mut pass,
                        );
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => self.draw_sprites(
                        &instance_bindings.polychrome_sprites,
                        texture_id,
                        &self.resources().pipelines.poly_sprites,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Surfaces(range) => {
                        self.draw_surfaces(&scene.surfaces[range], &mut pass)
                    }
                    PrimitiveBatch::LiquidGlass(range) => {
                        if !use_glass_target || range.is_empty() {
                            continue;
                        }
                        if liquid_glass_groups
                            .get(next_group_idx)
                            .is_some_and(|group| group.first_instance == range.start as u32)
                        {
                            let group = liquid_glass_groups[next_group_idx];
                            next_group_idx += 1;
                            drop(pass);
                            self.prepare_glass_backdrop(
                                &mut encoder,
                                &instance_bindings.liquid_glass,
                                group.first_instance,
                                group.rect,
                                group.mip_count,
                                &mut next_blur_slot,
                            );

                            pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("main_pass_after_glass_backdrop"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &active_view,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                    depth_slice: None,
                                })],
                                depth_stencil_attachment: None,
                                ..Default::default()
                            });
                        }

                        self.draw_liquid_glass(
                            &instance_bindings.liquid_glass,
                            instance_range(range),
                            &mut pass,
                        );
                    }
                }
            }
        }

        if use_glass_target {
            let resources = self.resources();
            let glass = resources
                .glass_resources
                .as_ref()
                .expect("glass resources ensured");
            let mut blit_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass_final_blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            blit_pass.set_pipeline(&resources.pipelines.glass_blit);
            blit_pass.set_bind_group(0, &glass.scene_blit_bind_group, &[]);
            blit_pass.draw(0..3, 0..1);
        }

        self.resources()
            .queue
            .submit(std::iter::once(encoder.finish()));
        self.liquid_glass_scratch = liquid_glass;
        self.liquid_glass_groups_scratch = liquid_glass_groups;
        Ok(())
    }

    fn upload_glass_blur_params(&mut self, groups: &[LiquidGlassBackdropGroup]) {
        let mut params_bytes = std::mem::take(&mut self.glass_blur_params_scratch);
        {
            let resources = self.resources_mut();
            if let Some(glass) = resources.glass_resources.as_mut()
                && let Some(backdrop) = glass.backdrop.as_ref()
            {
                let stride = glass.blur_params_stride as usize;
                let needed_slots: usize = groups
                    .iter()
                    .map(|group| (group.mip_count.clamp(1, backdrop.mip_count) - 1) as usize * 2)
                    .sum();
                if needed_slots > 0 {
                    if needed_slots > glass.blur_params_capacity {
                        let new_capacity = needed_slots.next_power_of_two();
                        glass.blur_params_buffer.destroy();
                        glass.blur_params_buffer =
                            resources.device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("glass_blur_params_buffer"),
                                size: (new_capacity * stride) as u64,
                                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                        glass.blur_params_bind_group = Self::glass_blur_params_bind_group(
                            &resources.device,
                            &resources.bind_group_layouts.glass_blur_params,
                            &glass.blur_params_buffer,
                        );
                        glass.blur_params_capacity = new_capacity;
                    }

                    params_bytes.clear();
                    params_bytes.resize(needed_slots * stride, 0);
                    let mut slot = 0usize;
                    for group in groups {
                        let used_mips = group.mip_count.clamp(1, backdrop.mip_count);
                        let step = 1u32 << (used_mips - 1);
                        let active = |extent: f32, limit: u32| {
                            (extent.max(0.0).ceil() as u32 + step)
                                .next_multiple_of(step)
                                .min(limit)
                        };
                        let active_width = active(group.rect[2], backdrop.width);
                        let active_height = active(group.rect[3], backdrop.height);
                        for mip in 1..used_mips {
                            let src_active_w = (active_width >> (mip - 1)).max(1);
                            let src_active_h = (active_height >> (mip - 1)).max(1);
                            let dst_active_w = (active_width >> mip).max(1);
                            let prev_scale = (1u32 << (mip - 1)) as f32;
                            let clamp_x = (group.rect[2] / prev_scale - 0.5)
                                .clamp(0.5, src_active_w as f32 - 0.5);
                            let clamp_y = (group.rect[3] / prev_scale - 0.5)
                                .clamp(0.5, src_active_h as f32 - 0.5);
                            let h_params: [f32; 4] = [2.0, 1.0, clamp_x, src_active_h as f32 - 0.5];
                            let v_params: [f32; 4] = [1.0, 2.0, dst_active_w as f32 - 0.5, clamp_y];

                            let h_offset = slot * stride;
                            params_bytes[h_offset..h_offset + 16]
                                .copy_from_slice(bytemuck::bytes_of(&h_params));
                            let v_offset = (slot + 1) * stride;
                            params_bytes[v_offset..v_offset + 16]
                                .copy_from_slice(bytemuck::bytes_of(&v_params));
                            slot += 2;
                        }
                    }
                    resources
                        .queue
                        .write_buffer(&glass.blur_params_buffer, 0, &params_bytes);
                }
            }
        }
        self.glass_blur_params_scratch = params_bytes;
    }

    /// Copies a batch region with edge extension, then rebuilds the required mip chain
    /// with a separable 10-tap Gaussian filter so frosted glass samples one pre-blurred LOD.
    fn prepare_glass_backdrop(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        instances: &InstanceBinding,
        first: u32,
        rect: [f32; 4],
        needed_mips: u32,
        next_blur_slot: &mut usize,
    ) {
        let resources = self.resources();
        let Some(glass) = resources.glass_resources.as_ref() else {
            return;
        };
        let Some(backdrop) = glass.backdrop.as_ref() else {
            return;
        };
        let Some(pipeline) = resources.pipelines.glass_backdrop.as_ref() else {
            return;
        };
        // Only the batch's corner of each mip is ever sampled, so a small batch after a
        // large one does not rebuild the whole cache. The corner is the rect plus one
        // top-mip texel, rounded to whole top-mip texels so every level halves it exactly.
        let used_mips = needed_mips.clamp(1, backdrop.mip_count);
        let step = 1u32 << (used_mips - 1);
        let active = |extent: f32, limit: u32| {
            (extent.max(0.0).ceil() as u32 + step)
                .next_multiple_of(step)
                .min(limit)
        };
        let active_width = active(rect[2], backdrop.width);
        let active_height = active(rect[3], backdrop.height);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass_backdrop_extend"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &backdrop.mip_views[0],
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            pass.set_scissor_rect(0, 0, active_width, active_height);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &resources.globals_bind_group, &[]);
            pass.set_bind_group(1, &instances.bind_group, &[]);
            pass.set_bind_group(2, &glass.scene_blit_bind_group, &[]);
            let first = instances.first_instance + first;
            pass.draw(0..3, first..first + 1);
        }

        for mip in 1..used_mips as usize {
            let src_active_h = (active_height >> (mip - 1)).max(1);
            let dst_active_w = (active_width >> mip).max(1);
            let dst_active_h = (active_height >> mip).max(1);
            let h_offset = (*next_blur_slot as u32) * glass.blur_params_stride;
            let v_offset = ((*next_blur_slot + 1) as u32) * glass.blur_params_stride;
            *next_blur_slot += 2;

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("glass_backdrop_blur_h"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &backdrop.blur_scratch_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_scissor_rect(0, 0, dst_active_w, src_active_h);
                pass.set_pipeline(&resources.pipelines.glass_blur);
                pass.set_bind_group(0, &backdrop.mip_source_bind_groups[mip - 1], &[]);
                pass.set_bind_group(1, &glass.blur_params_bind_group, &[h_offset]);
                pass.draw(0..3, 0..1);
            }

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("glass_backdrop_blur_v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &backdrop.mip_views[mip],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_scissor_rect(0, 0, dst_active_w, dst_active_h);
                pass.set_pipeline(&resources.pipelines.glass_blur);
                pass.set_bind_group(0, &backdrop.blur_scratch_bind_group, &[]);
                pass.set_bind_group(1, &glass.blur_params_bind_group, &[v_offset]);
                pass.draw(0..3, 0..1);
            }
        }
    }

    fn draw_liquid_glass(
        &self,
        instances: &InstanceBinding,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let resources = self.resources();
        let Some(pipeline) = resources.pipelines.liquid_glass.as_ref() else {
            return;
        };
        let Some(backdrop) = resources
            .glass_resources
            .as_ref()
            .and_then(|glass| glass.backdrop.as_ref())
        else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &resources.globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &backdrop.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    // Ported from gpui-ce #39 / #121: sample an RGBA wgpu texture in the scene.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn draw_surfaces(&self, surfaces: &[gpui::PaintSurface], pass: &mut wgpu::RenderPass<'_>) {
        let resources = self.resources();
        for surface in surfaces {
            let Some(wgpu_texture) = surface.texture.downcast_ref::<wgpu::Texture>() else {
                continue;
            };

            let texture_view = wgpu_texture.create_view(&wgpu::TextureViewDescriptor::default());

            let params = SurfaceParams {
                bounds: surface.bounds.into(),
                content_mask: surface.content_mask.bounds.into(),
            };

            resources.queue.write_buffer(
                &resources.surface_uniform_buffer,
                0,
                bytemuck::bytes_of(&params),
            );

            let bind_group = resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("surface_bind_group"),
                    layout: &resources.bind_group_layouts.surfaces,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: resources.surface_uniform_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&texture_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&resources.surface_sampler),
                        },
                    ],
                });

            pass.set_pipeline(&resources.pipelines.surfaces);
            pass.set_bind_group(0, &resources.globals_bind_group, &[]);
            pass.set_bind_group(1, &bind_group, &[]);
            pass.draw(0..4, 0..1);
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
    fn draw_surfaces(&self, _surfaces: &[gpui::PaintSurface], _pass: &mut wgpu::RenderPass<'_>) {}

    fn write_instances(
        &mut self,
        scene: &Scene,
        liquid_glass: &[LiquidGlass],
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        Ok(InstanceBindings {
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
            liquid_glass: self.write_instance_binding(
                "liquid_glass_bind_group",
                instance_offset,
                liquid_glass,
            )?,
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let texture_info = self.atlas.get_texture_info(texture_id);
        let texture =
            self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.resources().globals_bind_group, &[]);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    fn draw_paths_from_intermediate(
        &mut self,
        paths: &[Path<ScaledPixels>],
        instance_offset: &mut u64,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let first_path = &paths[0];
        let sprites: Vec<PathSprite> = if paths.last().map(|p| &p.order) == Some(&first_path.order)
        {
            paths
                .iter()
                .map(|p| PathSprite {
                    bounds: p.clipped_bounds(),
                })
                .collect()
        } else {
            let mut bounds = first_path.clipped_bounds();
            for path in paths.iter().skip(1) {
                bounds = bounds.union(&path.clipped_bounds());
            }
            vec![PathSprite { bounds }]
        };

        let Some(path_intermediate_view) = self.resources().path_intermediate_view.clone() else {
            return Ok(());
        };
        let instances =
            self.write_instance_binding("path_sprites_bind_group", instance_offset, &sprites)?;
        let texture = self.create_texture_bind_group(
            "path_intermediate_texture_bind_group",
            &path_intermediate_view,
        );
        let resources = self.resources();
        pass.set_pipeline(&resources.pipelines.paths);
        pass.set_bind_group(0, &resources.globals_bind_group, &[]);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        pass.draw(
            0..4,
            instances.first_instance..instances.first_instance + sprites.len() as u32,
        );
        Ok(())
    }

    fn draw_paths_to_intermediate(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        paths: &[Path<ScaledPixels>],
        instance_offset: &mut u64,
    ) -> Result<bool> {
        let mut vertices = Vec::new();
        for path in paths {
            let bounds = path.clipped_bounds();
            vertices.extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                xy_position: v.xy_position,
                st_position: v.st_position,
                color: path.color,
                bounds,
            }));
        }

        if vertices.is_empty() {
            return Ok(false);
        }

        let vertex_binding = self.write_instance_binding(
            "path_rasterization_bind_group",
            instance_offset,
            &vertices,
        )?;

        let resources = self.resources();
        let Some(path_intermediate_view) = resources.path_intermediate_view.as_ref() else {
            return Ok(false);
        };

        let (target_view, resolve_target) = if let Some(ref msaa_view) = resources.path_msaa_view {
            (msaa_view, Some(path_intermediate_view))
        } else {
            (path_intermediate_view, None)
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("path_rasterization_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            pass.set_pipeline(&resources.pipelines.path_rasterization);
            pass.set_bind_group(0, &resources.path_globals_bind_group, &[]);
            pass.set_bind_group(1, &vertex_binding.bind_group, &[]);
            // The path rasterization shader loads records by vertex index
            // rather than instance index, so the allocation's base shifts the
            // vertex range here.
            pass.draw(
                vertex_binding.first_instance
                    ..vertex_binding.first_instance + vertices.len() as u32,
                0..1,
            );
        }

        Ok(true)
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let data = unsafe { Self::instance_bytes(instances) };
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = (data.len() as u64).max(16);
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) = if self.uses_webgl_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        };
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_webgl_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => resources.queue.write_buffer(buffer, offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: match &resources.instance_data {
                        InstanceData::Storage(buffer) => {
                            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer,
                                offset,
                                size: NonZeroU64::new(size),
                            })
                        }
                        InstanceData::Texture { view, .. } => {
                            wgpu::BindingResource::TextureView(view)
                        }
                    },
                }],
            });
        Ok(InstanceBinding {
            bind_group,
            first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        let uses_webgl_instance_data = self.uses_webgl_instance_data;
        let resources = self.resources_mut();
        if uses_webgl_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
        Ok(())
    }

    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.surface_configured = false;
        // Drop intermediate textures since they reference the old surface size.
        if let Some(res) = self.resources.as_mut() {
            res.invalidate_intermediate_textures();
        }
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        {
            let res = self
                .resources
                .as_mut()
                .expect("GPU resources not available");
            surface.configure(&res.device, &self.surface_config);
            res.surface = Some(surface);

            // Invalidate intermediate textures — they'll be recreated lazily.
            res.invalidate_intermediate_textures();
        }

        self.surface_configured = true;

        Ok(())
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.resources.take();
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.resources = None;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let instance = WgpuContext::instance(Box::new(window.clone()));
            let surface = create_surface(&instance, window_handle.as_raw())?;
            let new_context =
                WgpuContext::new_rejecting_software(instance, &surface, self.compositor_gpu)?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };
        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.resources = None;
        self.atlas.handle_device_lost(context);

        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            Some(surface),
            config,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;

        log::info!("GPU recovery complete");
        Ok(())
    }
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

struct RenderingParameters {
    path_sample_count: u32,
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new(adapter: &wgpu::Adapter, surface_format: wgpu::TextureFormat) -> Self {
        use std::env;

        let format_features = adapter.get_texture_format_features(surface_format);
        let path_sample_count = [4, 2, 1]
            .into_iter()
            .find(|&n| format_features.flags.sample_count_supported(n))
            .unwrap_or(1);

        let gamma = env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            path_sample_count,
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ContentMask, Corners, Edges, LiquidGlass, MonochromeSprite, PolychromeSprite,
        Quad, Shadow, SubpixelSprite, Underline, point, rgb, size, transparent_black,
    };

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn liquid_glass_shader_is_valid_wgsl() {
        validate_wgsl(LIQUID_GLASS_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn glass_blit_shader_is_valid_wgsl() {
        validate_wgsl(GLASS_BLIT_SHADER, naga::valid::Capabilities::empty());
    }

    #[test]
    fn glass_blur_shader_is_valid_wgsl() {
        validate_wgsl(GLASS_BLUR_SHADER, naga::valid::Capabilities::empty());
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathRasterizationVertex>(), 26 * 4);
        assert_eq!(std::mem::size_of::<PathSprite>(), 4 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
        assert_eq!(std::mem::size_of::<LiquidGlass>(), 132 * 4);
    }

    // gpui-ce samples an RGBA wgpu texture, not YCbCr video planes.
    // https://github.com/gpui-ce/gpui-ce/commit/6d043b22e477
    #[test]
    fn surface_shader_samples_a_single_rgba_texture() {
        assert!(
            STORAGE_BUFFER_SHADERS.contains("@group(1) @binding(1) var t_surface: texture_2d<f32>")
        );
        assert!(!STORAGE_BUFFER_SHADERS.contains("var t_y: texture_2d<f32>"));
        assert!(!STORAGE_BUFFER_SHADERS.contains("var t_cb_cr: texture_2d<f32>"));
        assert!(WEBGL_SHADERS.contains("@group(1) @binding(1) var t_surface: texture_2d<f32>"));
    }

    fn full_mask(w: f32, h: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
        }
    }

    fn solid_quad(
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        hex: u32,
        mask: ContentMask<ScaledPixels>,
    ) -> Quad {
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
            content_mask: mask,
            background: Background::from(rgb(hex)),
            border_color: transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn write_uncompressed_png(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(payload);
            let mut crc_buf = Vec::with_capacity(4 + payload.len());
            crc_buf.extend_from_slice(tag);
            crc_buf.extend_from_slice(payload);
            out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
        }

        let row_bytes = width as usize * 4;
        let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
        for y in 0..height as usize {
            raw.push(0); // filter = None
            raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
        }

        let mut adler_s1 = 1u32;
        let mut adler_s2 = 0u32;
        for &b in &raw {
            adler_s1 = (adler_s1 + u32::from(b)) % 65521;
            adler_s2 = (adler_s2 + adler_s1) % 65521;
        }
        let adler = (adler_s2 << 16) | adler_s1;

        let mut zlib = vec![0x78, 0x01]; // zlib header, stored DEFLATE
        let mut pos = 0usize;
        while pos < raw.len() {
            let chunk_len = (raw.len() - pos).min(65535);
            let is_last = pos + chunk_len == raw.len();
            zlib.push(u8::from(is_last));
            zlib.extend_from_slice(&(chunk_len as u16).to_le_bytes());
            zlib.extend_from_slice(&(!(chunk_len as u16)).to_le_bytes());
            zlib.extend_from_slice(&raw[pos..pos + chunk_len]);
            pos += chunk_len;
        }
        zlib.extend_from_slice(&adler.to_be_bytes());

        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(path, png).expect("write verification PNG");
    }

    #[test]
    fn liquid_glass_does_not_depend_on_cached_backdrop_size() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        // An odd viewport would give a viewport-clamped backdrop odd dimensions.
        let dimensions = Size {
            width: DevicePixels(513),
            height: DevicePixels(257),
        };
        let mask = full_mask(513.0, 257.0);
        let scene = |lens: Bounds<ScaledPixels>| {
            let mut scene = Scene::default();
            for column in 0..33 {
                let hex = if column % 2 == 0 { 0xe63946 } else { 0x1d3557 };
                scene.insert_primitive(solid_quad(
                    column as f32 * 16.0,
                    0.0,
                    16.0,
                    257.0,
                    hex,
                    mask,
                ));
            }
            scene.insert_primitive(LiquidGlass {
                bounds: lens,
                body_bounds: lens,
                content_mask: mask,
                corner_radii: Corners::all(ScaledPixels(20.0)),
                field_radii: Corners::all(ScaledPixels(20.0)),
                ..Default::default()
            });
            scene.finish();
            scene
        };
        let edge_lens = scene(Bounds::new(
            point(ScaledPixels(453.0), ScaledPixels(40.0)),
            size(ScaledPixels(60.0), ScaledPixels(120.0)),
        ));
        let render = |renderer: &mut WgpuRenderer, scene: &Scene| {
            let mut pixels = vec![0; 513 * 257 * 4];
            renderer
                .render_to_pixels(scene, dimensions, &mut pixels)
                .expect("glass pixels");
            pixels
        };

        let mut fresh = WgpuRenderer::new_offscreen(&context, dimensions).expect("renderer");
        let expected = render(&mut fresh, &edge_lens);
        // A full-viewport lens first grows the cached backdrop to its largest size.
        let mut cached = WgpuRenderer::new_offscreen(&context, dimensions).expect("renderer");
        render(&mut cached, &scene(mask.bounds));
        let actual = render(&mut cached, &edge_lens);

        let worst = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(worst <= 1, "cached backdrop changed the lens by {worst}");
    }

    #[test]
    fn liquid_glass_frost_does_not_sample_previous_batch_or_transparent_padding() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        // Odd viewport dimensions exercise mip chains that do not halve exactly.
        let dimensions = Size {
            width: DevicePixels(513),
            height: DevicePixels(257),
        };
        let mask = full_mask(513.0, 257.0);
        let mut renderer = WgpuRenderer::new_offscreen(&context, dimensions).expect("renderer");
        for (index, (x, y, width, height, color)) in [
            (0.0, 0.0, 513.0, 257.0, 0xff00ff),
            (473.0, 217.0, 40.0, 40.0, 0x24718f),
            (510.0, 254.0, 3.0, 3.0, 0x24718f),
        ]
        .into_iter()
        .enumerate()
        {
            let mut scene = Scene::default();
            if index > 0 {
                // Force a larger, earlier batch in the same frame as well as reuse
                // between frames. The next backdrop must use the later instance's rect.
                scene.insert_primitive(solid_quad(0.0, 0.0, 513.0, 257.0, 0xff00ff, mask));
                scene.insert_primitive(LiquidGlass {
                    bounds: mask.bounds,
                    body_bounds: mask.bounds,
                    content_mask: mask,
                    ..Default::default()
                });
            }
            scene.insert_primitive(solid_quad(0.0, 0.0, 513.0, 257.0, color, mask));
            if index > 0 {
                scene.insert_primitive(solid_quad(0.0, 0.0, 256.0, 257.0, 0xff00ff, mask));
            }
            let body = Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(width), ScaledPixels(height)),
            );
            scene.insert_primitive(LiquidGlass {
                bounds: body,
                body_bounds: body,
                content_mask: mask,
                flags: LiquidGlass::FLAG_TEXTURED,
                refraction_a: [0.0; 4],
                refraction_b: [0.0, 0.0, 0.0, 16.0],
                lighting_a: [0.0; 4],
                lighting_b: [0.0; 4],
                shadow_params: [0.0; 4],
                ..Default::default()
            });
            scene.finish();
            let mut pixels = vec![0; 513 * 257 * 4];
            renderer
                .render_to_pixels(&scene, dimensions, &mut pixels)
                .expect("glass pixels");
            if let Some(path) = std::env::var_os("GPUI_LIQUID_GLASS_DUMP_PNG") {
                let path =
                    std::path::Path::new(&path).with_file_name(format!("glass-cache-{index}.png"));
                write_uncompressed_png(&path, 513, 257, &pixels);
            }
            if index > 0 {
                // A uniform backdrop stays uniform through refraction and blur.
                let expected = [0x24u8, 0x71, 0x8f, 255];
                for row in y as usize..257 {
                    for col in x as usize..513 {
                        let pixel = &pixels[(row * 513 + col) * 4..][..4];
                        assert!(
                            pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                            "stale/transparent mip at ({col},{row}), frame {index}: {pixel:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn liquid_glass_region_matches_full_backdrop_for_negative_magnify() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        let size_px = Size {
            width: DevicePixels(1024),
            height: DevicePixels(512),
        };
        let mut renderer = WgpuRenderer::new_offscreen(&context, size_px).expect("renderer");
        let mask = full_mask(1024.0, 512.0);
        let mut saturated_interior = None;
        for magnify in [0.0, -0.5, -0.75, -1.0, -2.0, 0.5] {
            let mut outputs = Vec::new();
            for full_backdrop in [false, true] {
                let mut scene = Scene::default();
                for col in 0..128 {
                    let color =
                        ((col * 37 % 256) << 16) | ((col * 71 % 256) << 8) | (col * 19 % 256);
                    scene.insert_primitive(solid_quad(
                        col as f32 * 8.0,
                        0.0,
                        8.0,
                        512.0,
                        color,
                        mask,
                    ));
                }
                let body = Bounds::new(
                    point(ScaledPixels(352.0), ScaledPixels(192.0)),
                    size(ScaledPixels(320.0), ScaledPixels(128.0)),
                );
                scene.insert_primitive(LiquidGlass {
                    bounds: body.dilate(ScaledPixels(16.0)),
                    body_bounds: body,
                    content_mask: mask,
                    metrics: [1.0, 1.0, 1.0, 8.0],
                    refraction_a: [0.0, 0.0, magnify, 0.0],
                    refraction_b: [0.0, 0.0, 0.0, 0.0],
                    // Edge mode ignores bezel pull, but its conservative sample bound
                    // forces a full-frame copy without changing raster geometry.
                    bezel_params: [0.0, if full_backdrop { 1024.0 } else { 0.0 }, 1.0, 0.0],
                    shadow_params: [0.0; 4],
                    flags: LiquidGlass::FLAG_TEXTURED,
                    ..Default::default()
                });
                scene.finish();
                let mut pixels = vec![0; 1024 * 512 * 4];
                renderer
                    .render_to_pixels(&scene, size_px, &mut pixels)
                    .expect("glass pixels");
                if let Some(path) = std::env::var_os("GPUI_LIQUID_GLASS_DUMP_PNG") {
                    let path = std::path::Path::new(&path).with_file_name(format!(
                        "glass-magnify-{magnify}-full-{full_backdrop}.png"
                    ));
                    write_uncompressed_png(&path, 1024, 512, &pixels);
                }
                outputs.push(pixels);
            }
            let max_error = outputs[0]
                .iter()
                .zip(&outputs[1])
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(
                max_error <= 1,
                "ROI must preserve sampling for magnify={magnify}, max error={max_error}"
            );
            // Here h=1: all magnify <= -0.75 must produce the same 4x expansion.
            let interior: Vec<u8> = (245..267)
                .flat_map(|y| {
                    outputs[0][(y * 1024 + 440) * 4..(y * 1024 + 580) * 4]
                        .iter()
                        .copied()
                })
                .collect();
            if magnify == -0.75 {
                saturated_interior = Some(interior);
            } else if magnify < -0.75 {
                assert!(
                    saturated_interior.as_ref() == Some(&interior),
                    "magnify must saturate before division by zero"
                );
            }
        }
    }

    #[test]
    fn liquid_glass_clip_preserves_sampling_and_cuts_shadows_at_fractional_dpi() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        for scale in [1.0_f32, 1.25, 1.5, 2.0] {
            let width = (384.0 * scale) as u32;
            let height = (256.0 * scale) as u32;
            let size_px = size(DevicePixels(width as i32), DevicePixels(height as i32));
            let mut renderer = WgpuRenderer::new_offscreen(&context, size_px).expect("renderer");
            let mask = full_mask(width as f32, height as f32);
            let clip = ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(104.0 * scale), ScaledPixels(88.0 * scale)),
                    size(ScaledPixels(152.0 * scale), ScaledPixels(72.0 * scale)),
                ),
            };
            let body = Bounds::new(
                point(ScaledPixels(72.25 * scale), ScaledPixels(64.75 * scale)),
                size(ScaledPixels(184.5 * scale), ScaledPixels(72.0 * scale)),
            );
            let unit = 72.0 / 120.0 * scale;
            let mut outputs = Vec::new();
            // Baseline, full glass, clipped glass, clipped glass with a full-frame backdrop.
            for mode in 0..4 {
                let mut scene = Scene::default();
                for col in 0..48 {
                    scene.insert_primitive(solid_quad(
                        col as f32 * 8.0 * scale,
                        0.0,
                        8.0 * scale,
                        height as f32,
                        if col % 2 == 0 { 0xe9c46a } else { 0x264653 },
                        mask,
                    ));
                }
                if mode != 0 {
                    scene.insert_primitive(LiquidGlass {
                        bounds: body.dilate(ScaledPixels(48.0 * scale)),
                        body_bounds: body,
                        content_mask: if mode == 1 { mask } else { clip },
                        corner_radii: Corners::all(ScaledPixels(24.0 * scale)),
                        field_radii: Corners::all(ScaledPixels(24.0 * scale)),
                        metrics: [unit, 1.0 / unit, scale / unit, 62.0],
                        refraction_a: [21.7, 37.0, -0.5, 0.12],
                        refraction_b: [0.35, 2.2, 0.7, 10.0],
                        bezel_params: [
                            0.0,
                            if mode == 3 { width as f32 / unit } else { 0.0 },
                            1.0,
                            0.0,
                        ],
                        shadow_params: [0.3, 24.0, 22.0, 0.0],
                        flags: LiquidGlass::FLAG_TEXTURED,
                        ..Default::default()
                    });
                }
                scene.finish();
                let mut pixels = vec![0; (width * height * 4) as usize];
                renderer
                    .render_to_pixels(&scene, size_px, &mut pixels)
                    .expect("pixels");
                if mode == 2
                    && let Some(path) = std::env::var_os("GPUI_LIQUID_GLASS_DUMP_PNG")
                {
                    write_uncompressed_png(
                        &std::path::Path::new(&path)
                            .with_file_name(format!("glass-clipped-dpi-{scale}.png")),
                        width,
                        height,
                        &pixels,
                    );
                }
                outputs.push(pixels);
            }
            let mut changed_inside = 0;
            let mut clipped_shadow = 0;
            for y in 0..height {
                for x in 0..width {
                    let offset = ((y * width + x) * 4) as usize;
                    let pixel = |mode: usize| &outputs[mode][offset..offset + 4];
                    let inside = x as f32 + 0.5 >= 104.0 * scale
                        && (x as f32 + 0.5) < 256.0 * scale
                        && y as f32 + 0.5 >= 88.0 * scale
                        && (y as f32 + 0.5) < 160.0 * scale;
                    let expected = if inside { pixel(1) } else { pixel(0) };
                    assert!(
                        pixel(2)
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.abs_diff(*b) <= 1),
                        "clip mismatch scale={scale} at ({x},{y})"
                    );
                    assert!(
                        pixel(2)
                            .iter()
                            .zip(pixel(3))
                            .all(|(a, b)| a.abs_diff(*b) <= 1),
                        "ROI mismatch scale={scale} at ({x},{y})"
                    );
                    if inside && pixel(2) != pixel(0) {
                        changed_inside += 1;
                    }
                    if !inside && y as f32 > 160.0 * scale && pixel(1) != pixel(0) {
                        clipped_shadow += 1;
                    }
                }
            }
            assert!(
                changed_inside > 1000,
                "glass must actually render at scale={scale}"
            );
            assert!(
                clipped_shadow > 100,
                "the clip must cut a visible shadow at scale={scale}"
            );
        }
    }

    #[test]
    fn liquid_glass_renders_refraction_and_frost_offscreen() {
        let context =
            WgpuContext::new_offscreen().expect("offscreen WgpuContext should initialize");
        let size_px = Size {
            width: DevicePixels(256),
            height: DevicePixels(256),
        };
        let mut renderer = WgpuRenderer::new_offscreen(&context, size_px)
            .expect("offscreen WgpuRenderer should initialize");

        // 1. Clear Edge lens over alternating vibrant red/blue stripes.
        let mask = full_mask(256.0, 256.0);
        let mut plain_scene = Scene::default();
        for col in 0..16 {
            let color = if col % 2 == 0 { 0xe63946 } else { 0x1d3557 };
            plain_scene.insert_primitive(solid_quad(
                col as f32 * 16.0,
                0.0,
                16.0,
                256.0,
                color,
                mask,
            ));
        }
        plain_scene.finish();
        let mut plain_pixels = vec![0u8; 256 * 256 * 4];
        renderer
            .render_to_pixels(&plain_scene, size_px, &mut plain_pixels)
            .expect("plain backdrop render should succeed");

        let mut glass_scene = Scene::default();
        for col in 0..16 {
            let color = if col % 2 == 0 { 0xe63946 } else { 0x1d3557 };
            glass_scene.insert_primitive(solid_quad(
                col as f32 * 16.0,
                0.0,
                16.0,
                256.0,
                color,
                mask,
            ));
        }
        let unit = 48.0 / 120.0;
        let body = Bounds::new(
            point(ScaledPixels(56.0), ScaledPixels(104.0)),
            size(ScaledPixels(144.0), ScaledPixels(48.0)),
        );
        let bounds = Bounds::new(
            point(ScaledPixels(32.0), ScaledPixels(84.0)),
            size(ScaledPixels(192.0), ScaledPixels(112.0)),
        );
        glass_scene.insert_primitive(LiquidGlass {
            bounds,
            body_bounds: body,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(24.0)),
            field_radii: Corners::all(ScaledPixels(24.0)),
            surface_color: [0.95, 0.96, 0.98, 1.0],
            tint_color: [1.0, 1.0, 1.0, 0.0],
            border_color: [1.0, 1.0, 1.0, 0.35],
            metrics: [unit, 1.0 / unit, 1.0 / unit, 62.0],
            ..Default::default()
        });
        glass_scene.finish();
        let mut glass_pixels = vec![0u8; 256 * 256 * 4];
        renderer
            .render_to_pixels(&glass_scene, size_px, &mut glass_pixels)
            .expect("liquid glass render should succeed");

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let idx = (y * 256 + x) * 4;
            [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
        };

        // Distant top-left corner must remain untouched.
        assert_eq!(px_at(&glass_pixels, 8, 8), px_at(&plain_pixels, 8, 8));

        // Drop shadow below the glass pill must darken the backdrop.
        let plain_shadow = px_at(&plain_pixels, 128, 162);
        let glass_shadow = px_at(&glass_pixels, 128, 162);
        let luma = |p: [u8; 4]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
        assert!(
            luma(glass_shadow) < luma(plain_shadow),
            "expected shadow darkening below pill: plain={plain_shadow:?}, glass={glass_shadow:?}"
        );

        // Rim refraction must bend and light the stripe pixels inside the bevel.
        let mut rim_diffs = 0usize;
        for x in 58..198 {
            if px_at(&glass_pixels, x, 110) != px_at(&plain_pixels, x, 110) {
                rim_diffs += 1;
            }
        }
        assert!(
            rim_diffs > 80,
            "expected refracted/lit pixels across glass pill, got {rim_diffs}"
        );

        // 2. Frosted Radial card over high-frequency black/white stripes must markedly reduce variance.
        let mut stripe_scene = Scene::default();
        for col in 0..64 {
            let color = if col % 2 == 0 { 0xffffff } else { 0x111111 };
            stripe_scene.insert_primitive(solid_quad(
                col as f32 * 4.0,
                0.0,
                4.0,
                256.0,
                color,
                mask,
            ));
        }
        stripe_scene.finish();
        let mut plain_stripes = vec![0u8; 256 * 256 * 4];
        renderer
            .render_to_pixels(&stripe_scene, size_px, &mut plain_stripes)
            .expect("plain stripes render should succeed");

        let mut frosted_scene = Scene::default();
        for col in 0..64 {
            let color = if col % 2 == 0 { 0xffffff } else { 0x111111 };
            frosted_scene.insert_primitive(solid_quad(
                col as f32 * 4.0,
                0.0,
                4.0,
                256.0,
                color,
                mask,
            ));
        }
        let card_body = Bounds::new(
            point(ScaledPixels(40.0), ScaledPixels(40.0)),
            size(ScaledPixels(176.0), ScaledPixels(176.0)),
        );
        let card_bounds = Bounds::new(
            point(ScaledPixels(16.0), ScaledPixels(16.0)),
            size(ScaledPixels(224.0), ScaledPixels(232.0)),
        );
        let card_unit = 176.0 / 120.0;
        frosted_scene.insert_primitive(LiquidGlass {
            bend_mode: LiquidGlass::BEND_RADIAL,
            bounds: card_bounds,
            body_bounds: card_body,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(24.0)),
            field_radii: Corners::all(ScaledPixels(24.0)),
            surface_color: [0.95, 0.96, 0.98, 1.0],
            tint_color: [1.0, 1.0, 1.0, 0.2],
            border_color: [1.0, 1.0, 1.0, 0.45],
            metrics: [card_unit, 1.0 / card_unit, 1.0 / card_unit, 20.0],
            refraction_b: [0.35, 2.2, 0.0, 12.0 / card_unit],
            dir_radial: [0.70710677, -0.70710677, 16.0 / card_unit, 16.0 / card_unit],
            ..Default::default()
        });
        frosted_scene.finish();
        let mut frosted_pixels = vec![0u8; 256 * 256 * 4];
        renderer
            .render_to_pixels(&frosted_scene, size_px, &mut frosted_pixels)
            .expect("frosted card render should succeed");

        let horizontal_contrast = |buf: &[u8]| -> u32 {
            (80..176)
                .map(|x| px_at(buf, x, 128)[0].abs_diff(px_at(buf, x + 1, 128)[0]) as u32)
                .sum()
        };
        let plain_c = horizontal_contrast(&plain_stripes);
        let frosted_c = horizontal_contrast(&frosted_pixels);
        assert!(
            frosted_c * 3 < plain_c,
            "expected frosted glass blur to suppress high-frequency contrast: plain={plain_c}, frosted={frosted_c}"
        );

        // 2b. Frosted BEND_EDGE panel over high-frequency stripes must blur without washing out to solid white.
        let mut frosted_edge_scene = Scene::default();
        for col in 0..64 {
            let color = if col % 2 == 0 { 0x1d4ed8 } else { 0xe11d48 };
            frosted_edge_scene.insert_primitive(solid_quad(
                col as f32 * 4.0,
                0.0,
                4.0,
                256.0,
                color,
                mask,
            ));
        }
        frosted_edge_scene.insert_primitive(LiquidGlass {
            bend_mode: LiquidGlass::BEND_EDGE,
            bounds: card_bounds,
            body_bounds: card_body,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(24.0)),
            field_radii: Corners::all(ScaledPixels(24.0)),
            surface_color: [0.95, 0.96, 0.98, 1.0],
            tint_color: [1.0, 1.0, 1.0, 0.06],
            border_color: [1.0, 1.0, 1.0, 0.45],
            metrics: [card_unit, 1.0 / card_unit, 1.0 / card_unit, 24.0],
            refraction_b: [0.35, 2.2, 0.16, 14.0 / card_unit],
            ..Default::default()
        });
        frosted_edge_scene.finish();
        let mut frosted_edge_pixels = vec![0u8; 256 * 256 * 4];
        renderer
            .render_to_pixels(&frosted_edge_scene, size_px, &mut frosted_edge_pixels)
            .expect("frosted BEND_EDGE render should succeed");
        let center_px = px_at(&frosted_edge_pixels, 128, 128);
        let center_luma =
            (u32::from(center_px[0]) + u32::from(center_px[1]) + u32::from(center_px[2])) / 3;
        assert!(
            center_luma < 220,
            "expected frosted BEND_EDGE interior to remain translucent rather than opaque white: center_px={center_px:?}"
        );
        let edge_frosted_c = horizontal_contrast(&frosted_edge_pixels);
        assert!(
            edge_frosted_c * 3 < plain_c,
            "expected frosted BEND_EDGE blur to suppress high-frequency contrast: plain={plain_c}, edge_frosted={edge_frosted_c}"
        );

        // 3. Render a 512x256 visual verification showcase PNG covering edge, radial frost, bezel, and cohesion.
        let show_size = Size {
            width: DevicePixels(512),
            height: DevicePixels(256),
        };
        let show_mask = full_mask(512.0, 256.0);
        let mut showcase = Scene::default();
        let palette = [
            0x1b263b, 0x415a77, 0xe63946, 0xf4a261, 0x2a9d8f, 0x457b9d, 0xf1faee, 0xa8dadc,
        ];
        for (i, &hex) in palette.iter().enumerate() {
            showcase.insert_primitive(solid_quad(
                i as f32 * 64.0,
                0.0,
                64.0,
                256.0,
                hex,
                show_mask,
            ));
        }
        // Horizontal color band for rich vertical + horizontal refraction cues.
        showcase.insert_primitive(solid_quad(0.0, 112.0, 512.0, 32.0, 0x264653, show_mask));
        showcase.insert_primitive(solid_quad(0.0, 124.0, 512.0, 8.0, 0xe9c46a, show_mask));

        // Top-left: Clear Edge pill button
        let u_btn = 52.0 / 120.0;
        showcase.insert_primitive(LiquidGlass {
            bounds: Bounds::new(
                point(ScaledPixels(20.0), ScaledPixels(20.0)),
                size(ScaledPixels(216.0), ScaledPixels(100.0)),
            ),
            body_bounds: Bounds::new(
                point(ScaledPixels(40.0), ScaledPixels(36.0)),
                size(ScaledPixels(176.0), ScaledPixels(52.0)),
            ),
            content_mask: show_mask,
            corner_radii: Corners::all(ScaledPixels(26.0)),
            field_radii: Corners::all(ScaledPixels(26.0)),
            metrics: [u_btn, 1.0 / u_btn, 1.0 / u_btn, 62.0],
            glow: [0.0, 0.0, 90.0, 0.35],
            ..Default::default()
        });

        // Top-right: Frosted Radial card
        let u_card = 96.0 / 120.0;
        showcase.insert_primitive(LiquidGlass {
            bend_mode: LiquidGlass::BEND_RADIAL,
            bounds: Bounds::new(
                point(ScaledPixels(258.0), ScaledPixels(10.0)),
                size(ScaledPixels(244.0), ScaledPixels(126.0)),
            ),
            body_bounds: Bounds::new(
                point(ScaledPixels(276.0), ScaledPixels(20.0)),
                size(ScaledPixels(208.0), ScaledPixels(96.0)),
            ),
            content_mask: show_mask,
            corner_radii: Corners::all(ScaledPixels(22.0)),
            field_radii: Corners::all(ScaledPixels(22.0)),
            tint_color: [1.0, 1.0, 1.0, 0.25],
            metrics: [u_card, 1.0 / u_card, 1.0 / u_card, 22.0],
            refraction_b: [0.35, 2.2, 0.0, 10.0 / u_card],
            dir_radial: [0.70710677, -0.70710677, 16.0 / u_card, 16.0 / u_card],
            ..Default::default()
        });

        // Bottom-left: Bezel dome lens
        showcase.insert_primitive(LiquidGlass {
            bend_mode: LiquidGlass::BEND_BEZEL,
            bounds: Bounds::new(
                point(ScaledPixels(24.0), ScaledPixels(138.0)),
                size(ScaledPixels(208.0), ScaledPixels(108.0)),
            ),
            body_bounds: Bounds::new(
                point(ScaledPixels(44.0), ScaledPixels(152.0)),
                size(ScaledPixels(168.0), ScaledPixels(60.0)),
            ),
            content_mask: show_mask,
            corner_radii: Corners::all(ScaledPixels(30.0)),
            field_radii: Corners::all(ScaledPixels(30.0)),
            metrics: [0.5, 2.0, 2.0, 62.0],
            bezel_params: [30.0, 24.0, 1.15, 0.75],
            refraction_a: [30.0, 37.0, 0.0, 0.6],
            ..Default::default()
        });

        // Bottom-right: Cohesion-melted pill pair
        let mut near_box = [[0.0; 4]; 4];
        let mut near_shape = [[0.0; 4]; 4];
        near_box[0] = [108.0 / u_btn, 0.0, 48.0 / u_btn, 26.0 / u_btn];
        near_shape[0] = [26.0 / u_btn, 26.0 / u_btn, 28.0 / u_btn, 62.0];
        showcase.insert_primitive(LiquidGlass {
            bounds: Bounds::new(
                point(ScaledPixels(262.0), ScaledPixels(142.0)),
                size(ScaledPixels(236.0), ScaledPixels(104.0)),
            ),
            body_bounds: Bounds::new(
                point(ScaledPixels(280.0), ScaledPixels(156.0)),
                size(ScaledPixels(96.0), ScaledPixels(52.0)),
            ),
            content_mask: show_mask,
            corner_radii: Corners::all(ScaledPixels(26.0)),
            field_radii: Corners::all(ScaledPixels(26.0)),
            near_count: 1,
            near_box,
            near_shape,
            metrics: [u_btn, 1.0 / u_btn, 1.0 / u_btn, 62.0],
            ..Default::default()
        });

        showcase.finish();
        let mut show_pixels = vec![0u8; 512 * 256 * 4];
        renderer
            .render_to_pixels(&showcase, show_size, &mut show_pixels)
            .expect("showcase render should succeed");
        if let Some(out_path) = std::env::var_os("GPUI_LIQUID_GLASS_DUMP_PNG") {
            write_uncompressed_png(std::path::Path::new(&out_path), 512, 256, &show_pixels);
        }
    }

    #[test]
    fn liquid_glass_shared_group_and_nested_overlap_render_correctly() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        let dimensions = Size {
            width: DevicePixels(512),
            height: DevicePixels(160),
        };
        let mask = full_mask(512.0, 160.0);
        let mut renderer = WgpuRenderer::new_offscreen(&context, dimensions).expect("renderer");

        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 256.0, 160.0, 0x1d4ed8, mask));
        scene.insert_primitive(solid_quad(256.0, 0.0, 256.0, 160.0, 0xe11d48, mask));

        // Lens 0 on the left, separated from Lens 1 on the right by an intervening quad over
        // Lens 0. Lens 1 does not intersect either Lens 0 or that quad, so it shares group 0.
        let left_lens = Bounds::new(
            point(ScaledPixels(24.0), ScaledPixels(24.0)),
            size(ScaledPixels(120.0), ScaledPixels(96.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: left_lens,
            body_bounds: left_lens,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            tint_color: [0.1, 0.9, 0.4, 0.65],
            flags: LiquidGlass::FLAG_TEXTURED | LiquidGlass::FLAG_TINTED,
            refraction_b: [0.0, 0.0, 0.0, 6.0],
            ..Default::default()
        });
        // Quad drawn inside left_lens forces a batch break before right_lens.
        scene.insert_primitive(solid_quad(40.0, 40.0, 60.0, 24.0, 0xfacc15, mask));

        let right_lens = Bounds::new(
            point(ScaledPixels(368.0), ScaledPixels(24.0)),
            size(ScaledPixels(120.0), ScaledPixels(96.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: right_lens,
            body_bounds: right_lens,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            refraction_b: [0.0, 0.0, 0.0, 6.0],
            ..Default::default()
        });

        // Lens 2 overlapping left_lens must split into a second snapshot group and see the
        // yellow quad painted on top of left_lens.
        let nested_lens = Bounds::new(
            point(ScaledPixels(44.0), ScaledPixels(32.0)),
            size(ScaledPixels(72.0), ScaledPixels(52.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: nested_lens,
            body_bounds: nested_lens,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(16.0)),
            field_radii: Corners::all(ScaledPixels(16.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            ..Default::default()
        });
        scene.finish();

        let mut instances = Vec::new();
        let mut groups = Vec::new();
        scene.plan_liquid_glass_batches(512, 160, &mut instances, &mut groups);
        assert_eq!(groups.len(), 2);

        let mut pixels = vec![0u8; 512 * 160 * 4];
        renderer
            .render_to_pixels(&scene, dimensions, &mut pixels)
            .expect("grouped + overlapping glass render should succeed");

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 512 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        // The right lens sits purely over #e11d48 and must keep that red hue (not blue/yellow).
        let right_px = px_at(&pixels, 428, 72);
        assert!(
            right_px[0] > 180 && right_px[2] < 100,
            "right lens sampled wrong backdrop: {right_px:?}"
        );
        // The nested lens sits directly over the yellow quad (#facc15) painted after group 0.
        let nested_px = px_at(&pixels, 70, 52);
        assert!(
            nested_px[0] > 180 && nested_px[1] > 150 && nested_px[2] < 100,
            "nested overlapping lens failed to trigger second snapshot: {nested_px:?}"
        );
    }

    #[test]
    fn liquid_glass_backdrop_group_shares_adjacent_snapshot_and_splits_for_nested_lens() {
        let context = WgpuContext::new_offscreen().expect("offscreen context");
        let dimensions = Size {
            width: DevicePixels(512),
            height: DevicePixels(160),
        };
        let mask = full_mask(512.0, 160.0);
        let mut renderer = WgpuRenderer::new_offscreen(&context, dimensions).expect("renderer");

        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 256.0, 160.0, 0x1d4ed8, mask));
        scene.insert_primitive(solid_quad(256.0, 0.0, 256.0, 160.0, 0xe11d48, mask));

        scene.push_liquid_glass_group(mask.bounds);

        // Two adjacent frosted cards separated by only 10px (well inside conservative reach).
        let card_left = Bounds::new(
            point(ScaledPixels(20.0), ScaledPixels(20.0)),
            size(ScaledPixels(214.0), ScaledPixels(120.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: card_left,
            body_bounds: card_left,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            refraction_b: [0.0, 0.0, 0.0, 8.0],
            ..Default::default()
        });

        let card_right = Bounds::new(
            point(ScaledPixels(244.0), ScaledPixels(20.0)),
            size(ScaledPixels(240.0), ScaledPixels(120.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: card_right,
            body_bounds: card_right,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            refraction_b: [0.0, 0.0, 0.0, 8.0],
            ..Default::default()
        });

        // Intervening bright green quad painted over card_left.
        scene.insert_primitive(solid_quad(40.0, 40.0, 160.0, 40.0, 0x22c55e, mask));

        // Nested lens inside the same group over the green quad: something it covers was
        // drawn after the group's snapshot, so it takes a new one and sees the green quad.
        let nested_in_group = Bounds::new(
            point(ScaledPixels(48.0), ScaledPixels(44.0)),
            size(ScaledPixels(64.0), ScaledPixels(32.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: nested_in_group,
            body_bounds: nested_in_group,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(12.0)),
            field_radii: Corners::all(ScaledPixels(12.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            ..Default::default()
        });

        scene.pop_liquid_glass_group(mask.bounds);

        // Ungrouped overlay painted after the group pops: takes its own snapshot and sees
        // the green quad underneath it.
        let overlay_outside = Bounds::new(
            point(ScaledPixels(128.0), ScaledPixels(44.0)),
            size(ScaledPixels(64.0), ScaledPixels(32.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: overlay_outside,
            body_bounds: overlay_outside,
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(12.0)),
            field_radii: Corners::all(ScaledPixels(12.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            ..Default::default()
        });
        scene.finish();

        let mut instances = Vec::new();
        let mut groups = Vec::new();
        scene.plan_liquid_glass_batches(512, 160, &mut instances, &mut groups);
        assert_eq!(
            groups.len(),
            3,
            "adjacent cards share one snapshot; the nested lens and the overlay take their own"
        );
        assert_eq!(groups[0].first_instance, 0);
        assert_eq!(groups[1].first_instance, 2);

        let mut pixels = vec![0u8; 512 * 160 * 4];
        renderer
            .render_to_pixels(&scene, dimensions, &mut pixels)
            .expect("backdrop group render should succeed");

        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 512 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        let nested_px = px_at(&pixels, 80, 60);
        assert!(
            nested_px[1] > nested_px[2] + 40,
            "nested lens inside group should see the green quad it covers: {nested_px:?}"
        );
        let overlay_px = px_at(&pixels, 160, 60);
        assert!(
            overlay_px[1] > overlay_px[2] + 40,
            "overlay after group pop should snapshot green quad: {overlay_px:?}"
        );
        let right_px = px_at(&pixels, 364, 80);
        assert!(
            right_px[0] > 140 && right_px[2] < 100,
            "right card in shared group must preserve red backdrop: {right_px:?}"
        );
    }
}
