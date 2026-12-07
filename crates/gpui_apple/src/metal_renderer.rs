use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block::ConcreteBlock;
use cocoa::{
    base::{NO, YES},
    foundation::{NSSize, NSUInteger},
    quartzcore::AutoresizingMask,
};
use gpui::{
    AtlasTextureId, Background, Bounds, ContentMask, DevicePixels, LiquidGlass,
    LiquidGlassBackdropGroup, PaintSurface, Path, Point, PrimitiveBatch, ScaledPixels, Scene, Size,
    point, size,
};
#[cfg(any(test, feature = "test-support"))]
use image::RgbaImage;

use core_foundation::base::TCFType;
use core_video::{
    metal_texture::CVMetalTextureGetTexture, metal_texture_cache::CVMetalTextureCache,
    pixel_buffer::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
};
use foreign_types::{ForeignType, ForeignTypeRef};
use metal::{
    CAMetalLayer, CommandQueue, MTLGPUFamily, MTLPixelFormat, MTLResourceOptions, NSRange,
};
use objc::{self, msg_send, sel, sel_impl};
use parking_lot::Mutex;

use std::{cell::Cell, ffi::c_void, mem, mem::MaybeUninit, ops::Range, ptr, slice, sync::Arc};

// Exported to metal
pub(crate) type PointF = gpui::Point<f32>;

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// `gpui_wgpu`'s Liquid Glass WGSL, translated by naga in `build.rs`.
#[cfg(feature = "runtime_shaders")]
const LIQUID_GLASS_SOURCE_FILE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/liquid_glass.metal"));
/// Backdrop textures grow in steps of this many pixels, so a resizing lens does not
/// reallocate every frame.
const GLASS_BACKDROP_GRANULARITY: u64 = 64;
const GLASS_BACKDROP_MAX_MIPS: u64 = 7;
/// The 2D texture limit of every Mac GPU family, a multiple of the granularity.
const GLASS_BACKDROP_MAX_DIMENSION: u64 = 16384;
// Use 4x MSAA, all devices support it.
// https://developer.apple.com/documentation/metal/mtldevice/1433355-supportstexturesamplecount
const PATH_SAMPLE_COUNT: u32 = 4;
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub unsafe fn new_renderer(
    context: self::Context,
    _native_window: *mut c_void,
    _native_view: *mut c_void,
    _bounds: gpui::Size<f32>,
    transparent: bool,
) -> Renderer {
    MetalRenderer::new(context, transparent)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<metal::Buffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

pub(crate) struct InstanceBuffer {
    metal_buffer: metal::Buffer,
    size: usize,
}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    pub(crate) fn acquire(
        &mut self,
        device: &metal::Device,
        unified_memory: bool,
    ) -> InstanceBuffer {
        let buffer = self.buffers.pop().unwrap_or_else(|| {
            let options = if unified_memory {
                MTLResourceOptions::StorageModeShared
                    // Buffers are write only which can benefit from the combined cache
                    // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            };

            device.new_buffer(self.buffer_size as u64, options)
        });
        InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        }
    }

    pub(crate) fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer.metal_buffer)
        }
    }
}

pub struct MetalRenderer {
    device: metal::Device,
    layer: Option<metal::MetalLayer>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    command_queue: CommandQueue,
    paths_rasterization_pipeline_state: metal::RenderPipelineState,
    path_sprites_pipeline_state: metal::RenderPipelineState,
    shadows_pipeline_state: metal::RenderPipelineState,
    quads_pipeline_state: metal::RenderPipelineState,
    underlines_pipeline_state: metal::RenderPipelineState,
    monochrome_sprites_pipeline_state: metal::RenderPipelineState,
    polychrome_sprites_pipeline_state: metal::RenderPipelineState,
    surfaces_pipeline_state: metal::RenderPipelineState,
    liquid_glass_pipeline_state: metal::RenderPipelineState,
    glass_backdrop_pipeline_state: metal::RenderPipelineState,
    glass_downsample_pipeline_state: metal::RenderPipelineState,
    glass_blit_pipeline_state: metal::RenderPipelineState,
    glass_sampler: metal::SamplerState,
    /// Reused each frame for the batch-annotated copy of `Scene::liquid_glass`.
    liquid_glass_scratch: Vec<LiquidGlass>,
    /// Reused each frame for planned `LiquidGlass` backdrop snapshot groups.
    liquid_glass_groups_scratch: Vec<LiquidGlassBackdropGroup>,
    /// Render target for frames with Liquid Glass when the output texture is
    /// framebuffer-only, because lenses copy from what was already drawn.
    glass_scene_texture: Option<metal::Texture>,
    /// One batch's backdrop region, copied to the origin and mipmapped.
    glass_backdrop_texture: Option<metal::Texture>,
    /// Half-width scratch render target for the separable Gaussian backdrop blur pass.
    glass_blur_scratch_texture: Option<metal::Texture>,
    unit_vertices: metal::Buffer,
    #[allow(clippy::arc_with_non_send_sync)]
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: core_video::metal_texture_cache::CVMetalTextureCache,
    path_intermediate_texture: Option<metal::Texture>,
    path_intermediate_msaa_texture: Option<metal::Texture>,
    path_sample_count: u32,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "test-support"))]
    headless_render_target: Option<metal::Texture>,
    /// CPU-readable render target reused across `render_scene_to_pixels` calls.
    readback_target: Option<metal::Texture>,
    /// Format of every render target and pipeline output.
    pixel_format: MTLPixelFormat,
}

#[repr(C)]
pub struct PathRasterizationVertex {
    pub xy_position: Point<ScaledPixels>,
    pub st_position: Point<f32>,
    pub color: Background,
    pub bounds: Bounds<ScaledPixels>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>, transparent: bool) -> Self {
        let device = Self::create_device();

        let layer = metal::MetalLayer::new();
        layer.set_device(&device);
        layer.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.set_opaque(!transparent);
        layer.set_maximum_drawable_count(3);
        // Allow texture reading for visual tests (captures screenshots without ScreenCaptureKit)
        #[cfg(any(test, feature = "test-support"))]
        layer.set_framebuffer_only(false);
        unsafe {
            let _: () = msg_send![&*layer, setAllowsNextDrawableTimeout: NO];
            let _: () = msg_send![&*layer, setNeedsDisplayOnBoundsChange: YES];
            let _: () = msg_send![
                &*layer,
                setAutoresizingMask: AutoresizingMask::WIDTH_SIZABLE
                    | AutoresizingMask::HEIGHT_SIZABLE
            ];
        }

        Self::new_internal(
            device,
            Some(layer),
            !transparent,
            instance_buffer_pool,
            MTLPixelFormat::BGRA8Unorm,
        )
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_pixels()` to render scenes.
    ///
    /// `pixel_format` is the format of the produced pixels: `BGRA8Unorm` or
    /// `RGBA8Unorm`. Rendering in the consumer's format avoids a CPU swizzle.
    pub fn new_headless(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        pixel_format: MTLPixelFormat,
    ) -> Self {
        let device = Self::create_device();
        Self::new_internal(device, None, true, instance_buffer_pool, pixel_format)
    }

    fn create_device() -> metal::Device {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(d) = metal::Device::all()
            .into_iter()
            .min_by_key(|d| (d.is_removable(), !d.is_low_power()))
        {
            d
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            metal::Device::system_default().unwrap_or_else(|| {
                log::error!("unable to access a compatible graphics device");
                std::process::exit(1);
            })
        }
    }

    fn new_internal(
        device: metal::Device,
        layer: Option<metal::MetalLayer>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        pixel_format: MTLPixelFormat,
    ) -> Self {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .new_library_with_source(&SHADERS_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building metal library");
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .new_library_with_data(SHADERS_METALLIB)
            .expect("error building metal library");

        fn to_float2_bits(point: PointF) -> u64 {
            let mut output = point.y.to_bits() as u64;
            output <<= 32;
            output |= point.x.to_bits() as u64;
            output
        }

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        let is_unified_memory = device.has_unified_memory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supports_family(MTLGPUFamily::Apple1);

        let unit_vertices = [
            to_float2_bits(point(0., 0.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(1., 1.)),
        ];
        let unit_vertices = device.new_buffer_with_data(
            unit_vertices.as_ptr() as *const c_void,
            mem::size_of_val(&unit_vertices) as u64,
            if is_unified_memory {
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            },
        );

        let paths_rasterization_pipeline_state = build_path_rasterization_pipeline_state(
            &device,
            &library,
            "paths_rasterization",
            "path_rasterization_vertex",
            "path_rasterization_fragment",
            pixel_format,
            PATH_SAMPLE_COUNT,
        );
        let path_sprites_pipeline_state = build_path_sprite_pipeline_state(
            &device,
            &library,
            "path_sprites",
            "path_sprite_vertex",
            "path_sprite_fragment",
            pixel_format,
        );
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            pixel_format,
        );
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            pixel_format,
        );
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            pixel_format,
        );
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            pixel_format,
        );
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            pixel_format,
        );
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            pixel_format,
        );

        #[cfg(feature = "runtime_shaders")]
        let glass_library = device
            .new_library_with_source(LIQUID_GLASS_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building liquid glass metal library");
        #[cfg(not(feature = "runtime_shaders"))]
        let glass_library = library.clone();
        let liquid_glass_pipeline_state = build_premultiplied_pipeline_state(
            &device,
            &glass_library,
            "liquid_glass",
            "vs_liquid_glass",
            "fs_liquid_glass",
            pixel_format,
        );
        let glass_backdrop_pipeline_state = build_opaque_pipeline_state(
            &device,
            &glass_library,
            "glass_backdrop",
            "vs_glass_backdrop",
            "fs_glass_backdrop",
            pixel_format,
        );
        let glass_downsample_pipeline_state = build_opaque_pipeline_state(
            &device,
            &library,
            "glass_downsample",
            "glass_blit_vertex",
            "glass_downsample_fragment",
            pixel_format,
        );
        let glass_blit_pipeline_state = build_opaque_pipeline_state(
            &device,
            &library,
            "glass_blit",
            "glass_blit_vertex",
            "glass_blit_fragment",
            pixel_format,
        );
        let glass_sampler = {
            let descriptor = metal::SamplerDescriptor::new();
            descriptor.set_min_filter(metal::MTLSamplerMinMagFilter::Linear);
            descriptor.set_mag_filter(metal::MTLSamplerMinMagFilter::Linear);
            descriptor.set_mip_filter(metal::MTLSamplerMipFilter::Linear);
            descriptor.set_address_mode_s(metal::MTLSamplerAddressMode::ClampToEdge);
            descriptor.set_address_mode_t(metal::MTLSamplerAddressMode::ClampToEdge);
            device.new_sampler(&descriptor)
        };

        let command_queue = device.new_command_queue();
        let sprite_atlas = Arc::new(MetalAtlas::new(device.clone(), is_apple_gpu));
        let core_video_texture_cache =
            CVMetalTextureCache::new(None, device.clone(), None).unwrap();

        Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            command_queue,
            paths_rasterization_pipeline_state,
            path_sprites_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            liquid_glass_pipeline_state,
            glass_backdrop_pipeline_state,
            glass_downsample_pipeline_state,
            glass_blit_pipeline_state,
            glass_sampler,
            liquid_glass_scratch: Vec::new(),
            liquid_glass_groups_scratch: Vec::new(),
            glass_scene_texture: None,
            glass_backdrop_texture: None,
            glass_blur_scratch_texture: None,
            unit_vertices,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            path_intermediate_texture: None,
            path_intermediate_msaa_texture: None,
            path_sample_count: PATH_SAMPLE_COUNT,
            #[cfg(any(test, feature = "test-support"))]
            headless_render_target: None,
            readback_target: None,
            pixel_format,
        }
    }

    pub fn layer(&self) -> Option<&metal::MetalLayerRef> {
        self.layer.as_ref().map(|l| l.as_ref())
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|l| l.as_ptr())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.set_presents_with_transaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            let ns_size = NSSize {
                width: size.width.0 as f64,
                height: size.height.0 as f64,
            };
            unsafe {
                let _: () = msg_send![
                    layer.as_ref(),
                    setDrawableSize: ns_size
                ];
            }
        }
        self.update_path_intermediate_textures(size);
        // The backdrop cache only grows while the window keeps its size; reallocate it
        // for the new size, as the wgpu renderer does, so shrinking frees it.
        self.glass_backdrop_texture = None;
        self.glass_blur_scratch_texture = None;
    }

    fn update_path_intermediate_textures(&mut self, size: Size<DevicePixels>) {
        // We are uncertain when this happens, but sometimes size can be 0 here. Most likely before
        // the layout pass on window creation. Zero-sized texture creation causes SIGABRT.
        // https://github.com/zed-industries/zed/issues/36229
        if size.width.0 <= 0 || size.height.0 <= 0 {
            self.path_intermediate_texture = None;
            self.path_intermediate_msaa_texture = None;
            return;
        }

        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(self.pixel_format);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        self.path_intermediate_texture = Some(self.device.new_texture(&texture_descriptor));

        if self.path_sample_count > 1 {
            // https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus
            // Rendering MSAA textures are done in a single pass, so we can use memory-less storage on Apple Silicon
            let storage_mode = if self.is_apple_gpu {
                metal::MTLStorageMode::Memoryless
            } else {
                metal::MTLStorageMode::Private
            };

            let msaa_descriptor = texture_descriptor;
            msaa_descriptor.set_texture_type(metal::MTLTextureType::D2Multisample);
            msaa_descriptor.set_storage_mode(storage_mode);
            msaa_descriptor.set_sample_count(self.path_sample_count as _);
            self.path_intermediate_msaa_texture = Some(self.device.new_texture(&msaa_descriptor));
        } else {
            self.path_intermediate_msaa_texture = None;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.set_opaque(!transparent);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = if let Some(drawable) = layer.next_drawable() {
            drawable
        } else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                viewport_size
            );
            return;
        };

        let command_buffer = match self.render_frame(scene, drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.wait_until_scheduled();
            drawable.present();
        } else {
            command_buffer.present_drawable(drawable);
            command_buffer.commit();
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Result<metal::CommandBuffer> {
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        );
        // Taken out of self for the frame, since drawing borrows self mutably.
        let mut liquid_glass = mem::take(&mut self.liquid_glass_scratch);
        let mut liquid_glass_groups = mem::take(&mut self.liquid_glass_groups_scratch);
        scene.plan_liquid_glass_batches(
            viewport_size.width.0.max(0) as u32,
            viewport_size.height.0.max(0) as u32,
            &mut liquid_glass,
            &mut liquid_glass_groups,
        );
        let instance_bindings = write_instances(scene, &liquid_glass, &mut writer).with_context(|| {
            format!(
                "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let command_buffer = self.draw_primitives_to_texture(
            scene,
            &liquid_glass,
            &liquid_glass_groups,
            &instance_bindings,
            &mut writer,
            texture,
            viewport_size,
        )?;
        self.liquid_glass_scratch = liquid_glass;
        self.liquid_glass_groups_scratch = liquid_glass_groups;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let instance_buffer = Cell::new(Some(writer.finish()));
        let block = ConcreteBlock::new(move |_| {
            if let Some(instance_buffer) = instance_buffer.take() {
                instance_buffer_pool.lock().release(instance_buffer);
            }
        });
        let block = block.copy();
        command_buffer.add_completed_handler(&block);

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = layer
            .next_drawable()
            .ok_or_else(|| anyhow::anyhow!("Failed to get drawable for render_to_image"))?;

        let command_buffer = self.render_frame(scene, drawable.texture(), viewport_size)?;

        // Commit and wait for completion without presenting
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(drawable.texture())
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Update path intermediate textures for this size
        self.update_path_intermediate_textures(size);

        // Create an offscreen texture as render target
        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Managed);
        let target_texture = self.device.new_texture(&texture_descriptor);

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // On discrete GPUs (non-unified memory), Managed textures require an
        // explicit blit synchronize before the CPU can read back the rendered
        // data. Without this, get_bytes returns stale zeros.
        if !self.is_unified_memory {
            let blit = command_buffer.new_blit_command_encoder();
            blit.synchronize_resource(&target_texture);
            blit.end_encoding();
        }

        // Commit and wait for completion
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        self.update_path_intermediate_textures(size);

        let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
            texture.width() != size.width.0 as u64 || texture.height() != size.height.0 as u64
        });
        if needs_new_target {
            let texture_descriptor = metal::TextureDescriptor::new();
            texture_descriptor.set_width(size.width.0 as u64);
            texture_descriptor.set_height(size.height.0 as u64);
            texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            texture_descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            self.headless_render_target = Some(self.device.new_texture(&texture_descriptor));
        }
        let target_texture = self
            .headless_render_target
            .clone()
            .expect("just ensured the render target exists");

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Commit without waiting, mirroring presentation to a real window where
        // the CPU doesn't block on the GPU.
        command_buffer.commit();
        Ok(())
    }

    /// Renders a scene offscreen and copies the result into `pixels` as
    /// tightly packed rows in the renderer's pixel format, reusing the render
    /// target between frames. `pixels` must be `width * height * 4` bytes.
    ///
    /// This is the presentation path for hosts that display frames themselves,
    /// such as a terminal, rather than through a `CAMetalLayer`.
    pub fn render_scene_to_pixels(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        pixels: &mut [u8],
    ) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_pixels: {:?}", size);
        }
        let bytes_per_row = size.width.0 as usize * 4;
        anyhow::ensure!(
            pixels.len() == bytes_per_row * size.height.0 as usize,
            "pixel buffer does not match {size:?}"
        );

        let needs_new_target = self.readback_target.as_ref().is_none_or(|texture| {
            texture.width() != size.width.0 as u64 || texture.height() != size.height.0 as u64
        });
        if needs_new_target {
            self.update_path_intermediate_textures(size);
            let texture_descriptor = metal::TextureDescriptor::new();
            texture_descriptor.set_width(size.width.0 as u64);
            texture_descriptor.set_height(size.height.0 as u64);
            texture_descriptor.set_pixel_format(self.pixel_format);
            texture_descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            // Shared storage lets the CPU read the texture without a blit on
            // unified memory. Discrete GPUs cannot share textures.
            texture_descriptor.set_storage_mode(if self.is_unified_memory {
                metal::MTLStorageMode::Shared
            } else {
                metal::MTLStorageMode::Managed
            });
            self.readback_target = Some(self.device.new_texture(&texture_descriptor));
        }
        let target_texture = self
            .readback_target
            .clone()
            .context("readback target was just created")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;
        if !self.is_unified_memory {
            let blit = command_buffer.new_blit_command_encoder();
            blit.synchronize_resource(&target_texture);
            blit.end_encoding();
        }
        command_buffer.commit();
        command_buffer.wait_until_completed();

        target_texture.get_bytes(
            pixels.as_mut_ptr() as *mut c_void,
            bytes_per_row as u64,
            metal::MTLRegion {
                origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
                size: metal::MTLSize {
                    width: size.width.0 as u64,
                    height: size.height.0 as u64,
                    depth: 1,
                },
            },
            0,
        );
        Ok(())
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        liquid_glass: &[LiquidGlass],
        liquid_glass_groups: &[LiquidGlassBackdropGroup],
        instance_bindings: &InstanceBindings,
        writer: &mut InstanceBufferWriter,
        output_texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Result<metal::CommandBuffer> {
        let liquid_glass_byte_size = u32::try_from(mem::size_of_val(liquid_glass))
            .context("liquid glass instance buffer exceeds Metal's 32-bit shader size")?;
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue.new_command_buffer();
        let alpha = if self.opaque { 1. } else { 0. };

        // A lens samples what was drawn before it, and a framebuffer-only drawable
        // cannot be a copy source, so such frames render offscreen first.
        let glass_scene_texture = if !liquid_glass.is_empty() && output_texture.framebuffer_only() {
            Some(self.ensure_glass_scene_texture(viewport_size))
        } else {
            None
        };
        if !liquid_glass_groups.is_empty() {
            let (width, height) = liquid_glass_groups
                .iter()
                .fold((0.0f32, 0.0f32), |(w, h), g| {
                    (w.max(g.rect[2]), h.max(g.rect[3]))
                });
            self.ensure_glass_backdrop_texture(width.ceil() as u64, height.ceil() as u64);
        }
        let texture: &metal::TextureRef = glass_scene_texture.as_deref().unwrap_or(output_texture);

        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            texture,
            viewport_size,
            Some(metal::MTLClearColor::new(0., 0., 0., alpha)),
        );
        let mut next_group_idx = 0usize;

        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    self.draw_quads(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::Paths(range) => {
                    let paths = &scene.paths[range];
                    command_encoder.end_encoding();

                    let did_draw = self.draw_paths_to_intermediate(
                        paths,
                        writer,
                        viewport_size,
                        command_buffer,
                    )?;

                    command_encoder = new_command_encoder_for_texture(
                        command_buffer,
                        texture,
                        viewport_size,
                        None,
                    );

                    if did_draw {
                        if let Err(error) = self.draw_paths_from_intermediate(
                            paths,
                            writer,
                            viewport_size,
                            command_encoder,
                        ) {
                            command_encoder.end_encoding();
                            return Err(error);
                        }
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, viewport_size, command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(
                    &scene.surfaces[range.clone()],
                    range.start,
                    instance_bindings,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::LiquidGlass(range) => {
                    if range.is_empty() {
                        continue;
                    }
                    if liquid_glass_groups
                        .get(next_group_idx)
                        .is_some_and(|group| group.first_instance == range.start as u32)
                    {
                        let group = liquid_glass_groups[next_group_idx];
                        next_group_idx += 1;
                        command_encoder.end_encoding();
                        self.prepare_glass_backdrop(
                            command_buffer,
                            texture,
                            group.first_instance as usize,
                            group.rect,
                            group.mip_count,
                            liquid_glass_byte_size,
                            instance_bindings,
                        );
                        command_encoder = new_command_encoder_for_texture(
                            command_buffer,
                            texture,
                            viewport_size,
                            None,
                        );
                    }
                    self.draw_liquid_glass(
                        range,
                        liquid_glass_byte_size,
                        instance_bindings,
                        viewport_size,
                        command_encoder,
                    );
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.end_encoding();

        if let Some(scene_texture) = &glass_scene_texture {
            let render_pass_descriptor = metal::RenderPassDescriptor::new();
            let color_attachment = render_pass_descriptor
                .color_attachments()
                .object_at(0)
                .unwrap();
            color_attachment.set_texture(Some(output_texture));
            color_attachment.set_load_action(metal::MTLLoadAction::DontCare);
            color_attachment.set_store_action(metal::MTLStoreAction::Store);
            let blit = command_buffer.new_render_command_encoder(render_pass_descriptor);
            blit.set_render_pipeline_state(&self.glass_blit_pipeline_state);
            blit.set_fragment_texture(0, Some(scene_texture));
            blit.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
            blit.end_encoding();
        }

        // Dynamic atlas updates use CPU replacement, so retain the newest
        // submission as a fence until the GPU has finished sampling it.
        self.sprite_atlas.track_submission(command_buffer);
        Ok(command_buffer.to_owned())
    }

    fn ensure_glass_scene_texture(&mut self, viewport_size: Size<DevicePixels>) -> metal::Texture {
        let width = viewport_size.width.0.max(1) as u64;
        let height = viewport_size.height.0.max(1) as u64;
        if let Some(texture) = &self.glass_scene_texture
            && texture.width() == width
            && texture.height() == height
        {
            return texture.clone();
        }
        let descriptor = metal::TextureDescriptor::new();
        descriptor.set_width(width);
        descriptor.set_height(height);
        descriptor.set_pixel_format(self.pixel_format);
        descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        let texture = self.device.new_texture(&descriptor);
        self.glass_scene_texture = Some(texture.clone());
        texture
    }

    /// Grows the backdrop texture so it holds every batch region of this frame.
    fn ensure_glass_backdrop_texture(&mut self, min_width: u64, min_height: u64) {
        // Not clamped to the viewport: a multiple of the granularity halves exactly
        // down every mip, so the mip texel grid, and with it the blurred result, does
        // not depend on how large the cached texture happens to be.
        let round_up = |value: u64| {
            value
                .max(1)
                .next_multiple_of(GLASS_BACKDROP_GRANULARITY)
                .min(GLASS_BACKDROP_MAX_DIMENSION)
        };
        // Keep both dimensions of the current texture, as the wgpu renderer does,
        // so batches that alternate wide and tall regions do not reallocate.
        let existing = self.glass_backdrop_texture.as_ref();
        let width = round_up(min_width).max(existing.map_or(0, |t| t.width()));
        let height = round_up(min_height).max(existing.map_or(0, |t| t.height()));
        if self
            .glass_backdrop_texture
            .as_ref()
            .is_some_and(|texture| texture.width() >= width && texture.height() >= height)
            && self.glass_blur_scratch_texture.is_some()
        {
            return;
        }
        let mip_count = (u64::BITS - width.max(height).leading_zeros()) as u64;
        let descriptor = metal::TextureDescriptor::new();
        descriptor.set_width(width);
        descriptor.set_height(height);
        descriptor.set_mipmap_level_count(mip_count.clamp(1, GLASS_BACKDROP_MAX_MIPS));
        descriptor.set_pixel_format(self.pixel_format);
        descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        descriptor
            .set_usage(metal::MTLTextureUsage::ShaderRead | metal::MTLTextureUsage::RenderTarget);
        self.glass_backdrop_texture = Some(self.device.new_texture(&descriptor));

        let scratch_descriptor = metal::TextureDescriptor::new();
        scratch_descriptor.set_width((width / 2).max(1));
        scratch_descriptor.set_height(height);
        scratch_descriptor.set_mipmap_level_count(1);
        scratch_descriptor.set_pixel_format(self.pixel_format);
        scratch_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        scratch_descriptor
            .set_usage(metal::MTLTextureUsage::ShaderRead | metal::MTLTextureUsage::RenderTarget);
        self.glass_blur_scratch_texture = Some(self.device.new_texture(&scratch_descriptor));
    }

    /// Extends the batch's edge pixels over the cache before generating the required mip chain.
    fn prepare_glass_backdrop(
        &self,
        command_buffer: &metal::CommandBufferRef,
        scene_texture: &metal::TextureRef,
        first: usize,
        rect: [f32; 4],
        needed_mips: u32,
        liquid_glass_byte_size: u32,
        instance_bindings: &InstanceBindings,
    ) {
        let Some(backdrop) = &self.glass_backdrop_texture else {
            return;
        };
        let Some(scratch) = &self.glass_blur_scratch_texture else {
            return;
        };
        let used_mips = (needed_mips as u64).clamp(1, backdrop.mipmap_level_count());
        let (active_width, active_height) =
            glass_backdrop_active_size(rect, backdrop.width(), backdrop.height(), used_mips);
        let encoder = new_command_encoder_for_texture(
            command_buffer,
            backdrop,
            size(
                DevicePixels(backdrop.width() as i32),
                DevicePixels(backdrop.height() as i32),
            ),
            Some(metal::MTLClearColor::new(0.0, 0.0, 0.0, 0.0)),
        );
        encoder.set_scissor_rect(metal::MTLScissorRect {
            x: 0,
            y: 0,
            width: active_width,
            height: active_height,
        });
        encoder.set_render_pipeline_state(&self.glass_backdrop_pipeline_state);
        encoder.set_vertex_buffer(
            1,
            Some(&instance_bindings.liquid_glass.buffer),
            instance_bindings.liquid_glass.offset as u64,
        );
        encoder.set_vertex_bytes(
            2,
            mem::size_of_val(&liquid_glass_byte_size) as u64,
            &liquid_glass_byte_size as *const _ as *const _,
        );
        encoder.set_fragment_texture(0, Some(scene_texture));
        encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            3,
            1,
            first as u64,
        );
        encoder.end_encoding();

        // generate_mipmaps would rebuild every level of the whole cache; only the
        // batch's corner and required mip levels are ever sampled. Build a separable
        // 10-tap Gaussian pyramid (Pass H -> scratch, Pass V -> mip `level`) so
        // `liquid_glass.wgsl` can read a single pre-blurred LOD for frosted glass.
        for level in 1..used_mips {
            let src_active_w = (active_width >> (level - 1)).max(1);
            let src_active_h = (active_height >> (level - 1)).max(1);
            let dst_active_w = (active_width >> level).max(1);
            let dst_active_h = (active_height >> level).max(1);
            let prev_scale = (1u64 << (level - 1)) as f32;
            let clamp_x = (rect[2] / prev_scale - 0.5).clamp(0.5, src_active_w as f32 - 0.5);
            let clamp_y = (rect[3] / prev_scale - 0.5).clamp(0.5, src_active_h as f32 - 0.5);
            let h_params: [f32; 4] = [2.0, 1.0, clamp_x, src_active_h as f32 - 0.5];
            let v_params: [f32; 4] = [1.0, 2.0, dst_active_w as f32 - 0.5, clamp_y];

            let source = backdrop.new_texture_view_from_slice(
                self.pixel_format,
                metal::MTLTextureType::D2,
                metal::NSRange::new(level - 1, 1),
                metal::NSRange::new(0, 1),
            );
            let h_descriptor = metal::RenderPassDescriptor::new();
            let h_attachment = h_descriptor.color_attachments().object_at(0).unwrap();
            h_attachment.set_texture(Some(scratch));
            h_attachment.set_level(0);
            h_attachment.set_load_action(metal::MTLLoadAction::DontCare);
            h_attachment.set_store_action(metal::MTLStoreAction::Store);
            let h_encoder = command_buffer.new_render_command_encoder(h_descriptor);
            h_encoder.set_viewport(metal::MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: scratch.width() as f64,
                height: scratch.height() as f64,
                znear: 0.0,
                zfar: 1.0,
            });
            h_encoder.set_scissor_rect(metal::MTLScissorRect {
                x: 0,
                y: 0,
                width: dst_active_w,
                height: src_active_h,
            });
            h_encoder.set_render_pipeline_state(&self.glass_downsample_pipeline_state);
            h_encoder.set_fragment_texture(0, Some(&source));
            h_encoder.set_fragment_bytes(
                0,
                mem::size_of_val(&h_params) as u64,
                h_params.as_ptr() as *const _,
            );
            h_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
            h_encoder.end_encoding();

            let v_descriptor = metal::RenderPassDescriptor::new();
            let v_attachment = v_descriptor.color_attachments().object_at(0).unwrap();
            v_attachment.set_texture(Some(backdrop));
            v_attachment.set_level(level);
            v_attachment.set_load_action(metal::MTLLoadAction::DontCare);
            v_attachment.set_store_action(metal::MTLStoreAction::Store);
            let v_encoder = command_buffer.new_render_command_encoder(v_descriptor);
            v_encoder.set_viewport(metal::MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: (backdrop.width() >> level).max(1) as f64,
                height: (backdrop.height() >> level).max(1) as f64,
                znear: 0.0,
                zfar: 1.0,
            });
            v_encoder.set_scissor_rect(metal::MTLScissorRect {
                x: 0,
                y: 0,
                width: dst_active_w,
                height: dst_active_h,
            });
            v_encoder.set_render_pipeline_state(&self.glass_downsample_pipeline_state);
            v_encoder.set_fragment_texture(0, Some(scratch));
            v_encoder.set_fragment_bytes(
                0,
                mem::size_of_val(&v_params) as u64,
                v_params.as_ptr() as *const _,
            );
            v_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 3);
            v_encoder.end_encoding();
        }
    }

    fn draw_liquid_glass(
        &self,
        range: Range<usize>,
        liquid_glass_byte_size: u32,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if range.is_empty() {
            return;
        }
        // Matches `GlobalParams` in liquid_glass.wgsl.
        let globals: [u32; 4] = [
            (viewport_size.width.0 as f32).to_bits(),
            (viewport_size.height.0 as f32).to_bits(),
            1,
            0,
        ];
        // naga's `_mslBufferSizes`: the byte length of the bound lens array.
        let buffer_sizes = [liquid_glass_byte_size];
        command_encoder.set_render_pipeline_state(&self.liquid_glass_pipeline_state);
        for set_bytes in [
            metal::RenderCommandEncoderRef::set_vertex_bytes,
            metal::RenderCommandEncoderRef::set_fragment_bytes,
        ] {
            set_bytes(
                command_encoder,
                0,
                mem::size_of_val(&globals) as u64,
                globals.as_ptr() as *const _,
            );
            set_bytes(
                command_encoder,
                2,
                mem::size_of_val(&buffer_sizes) as u64,
                buffer_sizes.as_ptr() as *const _,
            );
        }
        command_encoder.set_vertex_buffer(
            1,
            Some(&instance_bindings.liquid_glass.buffer),
            instance_bindings.liquid_glass.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            1,
            Some(&instance_bindings.liquid_glass.buffer),
            instance_bindings.liquid_glass.offset as u64,
        );
        command_encoder.set_fragment_texture(0, self.glass_backdrop_texture.as_deref());
        command_encoder.set_fragment_sampler_state(0, Some(&self.glass_sampler));
        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::TriangleStrip,
            0,
            4,
            range.len() as u64,
            range.start as u64,
        );
    }

    fn draw_paths_to_intermediate(
        &self,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_buffer: &metal::CommandBufferRef,
    ) -> Result<bool> {
        if paths.is_empty() {
            return Ok(false);
        }
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        let mut vertices = Vec::new();
        for path in paths {
            vertices.extend(path.vertices.iter().map(|v| PathRasterizationVertex {
                xy_position: v.xy_position,
                st_position: v.st_position,
                color: path.color,
                bounds: path.bounds.intersect(&path.content_mask.bounds),
            }));
        }
        let vertex_instance_bindings = writer.write(&vertices)?;

        let render_pass_descriptor = metal::RenderPassDescriptor::new();
        let color_attachment = render_pass_descriptor
            .color_attachments()
            .object_at(0)
            .unwrap();
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(metal::MTLClearColor::new(0., 0., 0., 0.));

        if let Some(msaa_texture) = &self.path_intermediate_msaa_texture {
            color_attachment.set_texture(Some(msaa_texture));
            color_attachment.set_resolve_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::MultisampleResolve);
        } else {
            color_attachment.set_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::Store);
        }

        let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
        command_encoder.set_render_pipeline_state(&self.paths_rasterization_pipeline_state);
        command_encoder.set_vertex_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            PathRasterizationInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.draw_primitives(
            metal::MTLPrimitiveType::Triangle,
            0,
            vertices.len() as u64,
        );

        command_encoder.end_encoding();
        Ok(true)
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.shadows_pipeline_state);
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            ShadowInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            shadows.len() as u64,
            shadows.start as u64,
        );
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.quads_pipeline_state);
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            QuadInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            quads.len() as u64,
            quads.start as u64,
        );
    }

    fn draw_paths_from_intermediate(
        &self,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) -> Result<()> {
        let Some(first_path) = paths.first() else {
            return Ok(());
        };
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        command_encoder.set_render_pipeline_state(&self.path_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.set_fragment_texture(
            SpriteInputIndex::AtlasTexture as u64,
            Some(intermediate_texture),
        );

        // When copying paths from the intermediate texture to the drawable,
        // each pixel must only be copied once, in case of transparent paths.
        //
        // If all paths have the same draw order, then their bounds are all
        // disjoint, so we can copy each path's bounds individually. If this
        // batch combines different draw orders, we perform a single copy
        // for a minimal spanning rect.
        let sprites;
        if paths.last().unwrap().order == first_path.order {
            sprites = paths
                .iter()
                .map(|path| PathSprite {
                    bounds: path.clipped_bounds(),
                })
                .collect();
        } else {
            let mut bounds = first_path.clipped_bounds();
            for path in paths.iter().skip(1) {
                bounds = bounds.union(&path.clipped_bounds());
            }
            sprites = vec![PathSprite { bounds }];
        }

        let sprite_instance_bindings = writer.write(&sprites)?;
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&sprite_instance_bindings.buffer),
            sprite_instance_bindings.offset as u64,
        );

        command_encoder.draw_primitives_instanced(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
        );
        Ok(())
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.underlines_pipeline_state);
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            UnderlineInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            underlines.len() as u64,
            underlines.start as u64,
        );
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.monochrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(&self.polychrome_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if surfaces.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(&self.surfaces_pipeline_state);
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Surfaces as u64,
            Some(&instance_bindings.surfaces.buffer),
            instance_bindings.surfaces.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SurfaceInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        for (index, surface) in surfaces.iter().enumerate() {
            let texture_size = size(
                DevicePixels::from(surface.image_buffer.get_width() as i32),
                DevicePixels::from(surface.image_buffer.get_height() as i32),
            );

            assert_eq!(
                surface.image_buffer.get_pixel_format(),
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            );

            let y_texture = self
                .core_video_texture_cache
                .create_texture_from_image(
                    surface.image_buffer.as_concrete_TypeRef(),
                    None,
                    MTLPixelFormat::R8Unorm,
                    surface.image_buffer.get_width_of_plane(0),
                    surface.image_buffer.get_height_of_plane(0),
                    0,
                )
                .unwrap();
            let cb_cr_texture = self
                .core_video_texture_cache
                .create_texture_from_image(
                    surface.image_buffer.as_concrete_TypeRef(),
                    None,
                    MTLPixelFormat::RG8Unorm,
                    surface.image_buffer.get_width_of_plane(1),
                    surface.image_buffer.get_height_of_plane(1),
                    1,
                )
                .unwrap();

            command_encoder.set_vertex_bytes(
                SurfaceInputIndex::TextureSize as u64,
                mem::size_of_val(&texture_size) as u64,
                &texture_size as *const Size<DevicePixels> as *const _,
            );
            // let y_texture = y_texture.get_texture().unwrap().
            command_encoder.set_fragment_texture(SurfaceInputIndex::YTexture as u64, unsafe {
                let texture = CVMetalTextureGetTexture(y_texture.as_concrete_TypeRef());
                Some(metal::TextureRef::from_ptr(texture as *mut _))
            });
            command_encoder.set_fragment_texture(SurfaceInputIndex::CbCrTexture as u64, unsafe {
                let texture = CVMetalTextureGetTexture(cb_cr_texture.as_concrete_TypeRef());
                Some(metal::TextureRef::from_ptr(texture as *mut _))
            });

            command_encoder.draw_primitives_instanced_base_instance(
                metal::MTLPrimitiveType::Triangle,
                0,
                6,
                1,
                (first_surface + index) as u64,
            );
        }
    }
}

fn new_command_encoder_for_texture<'a>(
    command_buffer: &'a metal::CommandBufferRef,
    texture: &'a metal::TextureRef,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<metal::MTLClearColor>,
) -> &'a metal::RenderCommandEncoderRef {
    let render_pass_descriptor = metal::RenderPassDescriptor::new();
    let color_attachment = render_pass_descriptor
        .color_attachments()
        .object_at(0)
        .unwrap();
    color_attachment.set_texture(Some(texture));
    color_attachment.set_store_action(metal::MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(clear_color);
    } else {
        color_attachment.set_load_action(metal::MTLLoadAction::Load);
    }

    let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
    command_encoder.set_viewport(metal::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    command_encoder
}

#[cfg(any(test, feature = "test-support"))]
fn read_texture_to_image(texture: &metal::TextureRef) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = metal::MTLRegion {
        origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
        size: metal::MTLSize {
            width: width as u64,
            height: height as u64,
            depth: 1,
        },
    };
    texture.get_bytes(
        pixels.as_mut_ptr() as *mut std::ffi::c_void,
        bytes_per_row as u64,
        region,
        0,
    );

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("failed to create RgbaImage from pixel data")
}

fn build_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::One);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

/// Blends premultiplied color, which the Liquid Glass shader emits.
fn build_premultiplied_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

/// Overwrites the target, for copying the offscreen glass frame to the drawable.
/// The corner of the backdrop cache one batch can sample, in mip 0 pixels.
///
/// The rect plus one texel of the top mip, rounded to a whole top-mip texel, so every
/// level halves it exactly and holds each texel a clamped sample reads.
fn glass_backdrop_active_size(
    rect: [f32; 4],
    width: u64,
    height: u64,
    mip_count: u64,
) -> (u64, u64) {
    let step = 1 << mip_count.saturating_sub(1);
    let active = |extent: f32, limit: u64| {
        (extent.max(0.0).ceil() as u64 + step)
            .next_multiple_of(step)
            .min(limit)
    };
    (active(rect[2], width), active(rect[3], height))
}

fn build_opaque_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(false);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_path_sprite_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::One);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_path_rasterization_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
    path_sample_count: u32,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    if path_sample_count > 1 {
        descriptor.set_raster_sample_count(path_sample_count as _);
        descriptor.set_alpha_to_coverage_enabled(false);
    }
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: metal::Buffer,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    liquid_glass: InstanceBinding,
}

fn write_instances(
    scene: &Scene,
    liquid_glass: &[LiquidGlass],
    writer: &mut InstanceBufferWriter,
) -> Result<InstanceBindings> {
    Ok(InstanceBindings {
        liquid_glass: writer.write(liquid_glass)?,
        quads: writer.write(&scene.quads)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
    })
}

struct InstanceBufferWriter {
    device: metal::Device,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &metal::Device,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Self {
        let current = pool.lock().acquire(device, unified_memory);
        Self {
            device: device.clone(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        }
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // Safety: the reservation lies within a buffer this frame owns
        // exclusively, and never overlaps one handed out earlier.
        let values = unsafe {
            let start = (self.current.metal_buffer.contents() as *mut u8).add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory);
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: *written as NSUInteger,
                });
            }
            if offset > 0 {
                current.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: offset as NSUInteger,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Vertices = 0,
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Vertices = 0,
    Quads = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum UnderlineInputIndex {
    Vertices = 0,
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Vertices = 0,
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Vertices = 0,
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathRasterizationInputIndex {
    Vertices = 0,
    ViewportSize = 1,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct PathSprite {
    pub bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
}

#[cfg(any(test, feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Self {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer =
            MetalRenderer::new_headless(instance_buffer_pool, MTLPixelFormat::BGRA8Unorm);
        Self { renderer }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.renderer.render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{BorderStyle, Corners, Edges, Quad, rgb, transparent_black};

    const SIZE: i32 = 256;

    fn mask() -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(SIZE as f32), ScaledPixels(SIZE as f32)),
            ),
        }
    }

    fn stripes(scene: &mut Scene) {
        for column in 0..16 {
            scene.insert_primitive(Quad {
                order: 0,
                border_style: BorderStyle::Solid,
                bounds: Bounds::new(
                    point(ScaledPixels(column as f32 * 16.0), ScaledPixels(0.0)),
                    size(ScaledPixels(16.0), ScaledPixels(SIZE as f32)),
                ),
                content_mask: mask(),
                background: if column % 2 == 0 {
                    rgb(0xe63946)
                } else {
                    rgb(0x1d3557)
                }
                .into(),
                border_color: transparent_black(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
        }
    }

    fn lens(opacity: f32) -> LiquidGlass {
        let unit = 48.0 / 120.0;
        LiquidGlass {
            bounds: Bounds::new(
                point(ScaledPixels(32.0), ScaledPixels(84.0)),
                size(ScaledPixels(192.0), ScaledPixels(112.0)),
            ),
            body_bounds: Bounds::new(
                point(ScaledPixels(56.0), ScaledPixels(104.0)),
                size(ScaledPixels(144.0), ScaledPixels(48.0)),
            ),
            content_mask: mask(),
            corner_radii: Corners::all(ScaledPixels(24.0)),
            field_radii: Corners::all(ScaledPixels(24.0)),
            metrics: [unit, 1.0 / unit, 1.0 / unit, 62.0],
            opacity,
            ..Default::default()
        }
    }

    fn render(glass: Option<LiquidGlass>) -> RgbaImage {
        let mut renderer = MetalRenderer::new_headless(
            Arc::new(Mutex::new(InstanceBufferPool::default())),
            MTLPixelFormat::BGRA8Unorm,
        );
        let mut scene = Scene::default();
        stripes(&mut scene);
        if let Some(glass) = glass {
            scene.insert_primitive(glass);
        }
        scene.finish();
        renderer
            .render_scene_to_image(&scene, size(DevicePixels(SIZE), DevicePixels(SIZE)))
            .expect("render")
    }

    #[test]
    fn liquid_glass_refracts_the_backdrop_on_metal() {
        let plain = render(None);
        let glass = render(Some(lens(1.0)));
        let luma = |p: &image::Rgba<u8>| p[0] as u32 + p[1] as u32 + p[2] as u32;

        assert_eq!(glass.get_pixel(8, 8), plain.get_pixel(8, 8));
        let refracted = (58..198)
            .filter(|&x| glass.get_pixel(x, 110) != plain.get_pixel(x, 110))
            .count();
        assert!(
            refracted > 80,
            "only {refracted} pixels changed across the lens"
        );
        assert!(
            luma(glass.get_pixel(128, 162)) < luma(plain.get_pixel(128, 162)),
            "the drop shadow below the lens must darken the backdrop"
        );
    }

    #[test]
    fn tinted_liquid_glass_shows_the_backdrop_through_its_tint_on_metal() {
        let mut tinted = lens(1.0);
        tinted.flags |= LiquidGlass::FLAG_TINTED;
        tinted.tint_color = [0.12, 0.16, 0.23, 0.3];
        tinted.refraction_b[2] = 0.24;
        let clear = render(Some(lens(1.0)));
        let tinted = render(Some(tinted));
        let luma = |p: &image::Rgba<u8>| p[0] as i32 + p[1] as i32 + p[2] as i32;

        // Neighbouring stripes still differ through the tint.
        let (red, navy) = (
            luma(tinted.get_pixel(120, 128)),
            luma(tinted.get_pixel(136, 128)),
        );
        assert!(
            (red - navy).abs() > 60,
            "tinted body is opaque: {red} vs {navy}"
        );
        assert!(
            luma(tinted.get_pixel(120, 128)) < luma(clear.get_pixel(120, 128)),
            "the dark tint must darken the body"
        );
    }

    #[test]
    fn liquid_glass_opacity_scales_the_whole_lens_on_metal() {
        let plain = render(None);
        let hidden = render(Some(lens(0.0)));
        assert_eq!(
            hidden, plain,
            "a lens at opacity 0 must leave the frame untouched"
        );

        let full = render(Some(lens(1.0)));
        let half = render(Some(lens(0.5)));
        let (x, y) = (128, 128);
        for channel in 0..3 {
            let (p, h, f) = (
                plain.get_pixel(x, y)[channel] as i32,
                half.get_pixel(x, y)[channel] as i32,
                full.get_pixel(x, y)[channel] as i32,
            );
            assert!(
                (h - (p + f) / 2).abs() <= 2,
                "channel {channel}: half opacity {h} is not between {p} and {f}"
            );
        }
    }

    #[test]
    fn liquid_glass_shared_group_and_nested_overlap_render_correctly_on_metal() {
        let mut renderer = MetalRenderer::new_headless(
            Arc::new(Mutex::new(InstanceBufferPool::default())),
            MTLPixelFormat::BGRA8Unorm,
        );
        let full_mask = ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(512.0), ScaledPixels(160.0)),
            ),
        };
        let solid_quad = |x: f32, y: f32, w: f32, h: f32, hex: u32| Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
            content_mask: full_mask,
            background: rgb(hex).into(),
            border_color: transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        };

        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 256.0, 160.0, 0x1d4ed8));
        scene.insert_primitive(solid_quad(256.0, 0.0, 256.0, 160.0, 0xe11d48));

        let left_lens = Bounds::new(
            point(ScaledPixels(24.0), ScaledPixels(24.0)),
            size(ScaledPixels(120.0), ScaledPixels(96.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: left_lens,
            body_bounds: left_lens,
            content_mask: full_mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            tint_color: [0.1, 0.9, 0.4, 0.65],
            flags: LiquidGlass::FLAG_TEXTURED | LiquidGlass::FLAG_TINTED,
            refraction_b: [0.0, 0.0, 0.0, 6.0],
            ..Default::default()
        });
        scene.insert_primitive(solid_quad(40.0, 40.0, 60.0, 24.0, 0xfacc15));

        let right_lens = Bounds::new(
            point(ScaledPixels(368.0), ScaledPixels(24.0)),
            size(ScaledPixels(120.0), ScaledPixels(96.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: right_lens,
            body_bounds: right_lens,
            content_mask: full_mask,
            corner_radii: Corners::all(ScaledPixels(20.0)),
            field_radii: Corners::all(ScaledPixels(20.0)),
            flags: LiquidGlass::FLAG_TEXTURED,
            refraction_b: [0.0, 0.0, 0.0, 6.0],
            ..Default::default()
        });

        let nested_lens = Bounds::new(
            point(ScaledPixels(44.0), ScaledPixels(32.0)),
            size(ScaledPixels(72.0), ScaledPixels(52.0)),
        );
        scene.insert_primitive(LiquidGlass {
            bounds: nested_lens,
            body_bounds: nested_lens,
            content_mask: full_mask,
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

        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(512), DevicePixels(160)))
            .expect("grouped + overlapping Metal glass render should succeed");
        let right_px = image.get_pixel(428, 72);
        assert!(
            right_px[0] > 180 && right_px[2] < 100,
            "right lens sampled wrong backdrop on Metal: {right_px:?}"
        );
        let nested_px = image.get_pixel(70, 52);
        assert!(
            nested_px[0] > 180 && nested_px[1] > 150 && nested_px[2] < 100,
            "nested overlapping lens failed to trigger second snapshot on Metal: {nested_px:?}"
        );
    }
}
