#![allow(clippy::disallowed_methods, reason = "build scripts are exempt")]

fn main() {
    #[cfg(target_os = "macos")]
    macos_build::run();
}

#[cfg(target_os = "macos")]
mod macos_build {
    use std::{
        env,
        path::{Path, PathBuf},
    };

    use cbindgen::Config;

    pub fn run() {
        let header_path = generate_shader_bindings();
        translate_liquid_glass_shader();

        #[cfg(feature = "runtime_shaders")]
        emit_stitched_shaders(&header_path);
        #[cfg(not(feature = "runtime_shaders"))]
        compile_metal_shaders(&header_path);
    }

    fn generate_shader_bindings() -> PathBuf {
        let output_path = PathBuf::from(env::var("OUT_DIR").unwrap()).join("scene.h");

        let gpui_dir = find_gpui_crate_dir();

        let mut config = Config {
            include_guard: Some("SCENE_H".into()),
            language: cbindgen::Language::C,
            no_includes: true,
            ..Default::default()
        };
        config.export.include.extend([
            "Bounds".into(),
            "Corners".into(),
            "Edges".into(),
            "Size".into(),
            "Pixels".into(),
            "PointF".into(),
            "Hsla".into(),
            "ContentMask".into(),
            "Uniforms".into(),
            "AtlasTile".into(),
            "PathRasterizationInputIndex".into(),
            "PathVertex_ScaledPixels".into(),
            "PathRasterizationVertex".into(),
            "ShadowInputIndex".into(),
            "Shadow".into(),
            "QuadInputIndex".into(),
            "Underline".into(),
            "UnderlineInputIndex".into(),
            "Quad".into(),
            "BorderStyle".into(),
            "SpriteInputIndex".into(),
            "MonochromeSprite".into(),
            "PolychromeSprite".into(),
            "PathSprite".into(),
            "SurfaceInputIndex".into(),
            "SurfaceBounds".into(),
            "TransformationMatrix".into(),
        ]);
        config.no_includes = true;
        config.enumeration.prefix_with_name = true;

        let mut builder = cbindgen::Builder::new();

        let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

        // Source files from gpui that define types used in shaders
        let gpui_src_paths = [
            gpui_dir.join("src/scene.rs"),
            gpui_dir.join("src/geometry.rs"),
            gpui_dir.join("src/color.rs"),
            gpui_dir.join("src/window.rs"),
            gpui_dir.join("src/platform.rs"),
        ];

        // Source files from this crate
        let local_src_paths = [crate_dir.join("src/metal_renderer.rs")];

        for src_path in gpui_src_paths.iter().chain(local_src_paths.iter()) {
            println!("cargo:rerun-if-changed={}", src_path.display());
            builder = builder.with_src(src_path);
        }

        builder
            .with_config(config)
            .generate()
            .expect("Unable to generate bindings")
            .write_to_file(&output_path);

        output_path
    }

    /// Translates `gpui_wgpu`'s Liquid Glass WGSL to MSL, so both backends run one
    /// shader. Resource slots: globals `buffer(0)`, lenses `buffer(1)`, the lens
    /// buffer's byte length `buffer(2)`, backdrop `texture(0)`, sampler `sampler(0)`.
    fn translate_liquid_glass_shader() -> PathBuf {
        use naga::back::msl;
        use std::collections::BTreeMap;

        let wgsl_path = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("../gpui_wgpu/src/liquid_glass.wgsl");
        println!("cargo:rerun-if-changed={}", wgsl_path.display());
        let source = std::fs::read_to_string(&wgsl_path).expect("read liquid_glass.wgsl");
        let module = naga::front::wgsl::parse_str(&source).expect("parse liquid_glass.wgsl");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("validate liquid_glass.wgsl");

        let binding = |group, binding| naga::ResourceBinding { group, binding };
        let buffer = |slot| msl::BindTarget {
            buffer: Some(slot),
            ..Default::default()
        };
        let resources: msl::BindingMap = BTreeMap::from([
            (binding(0, 0), buffer(0)),
            (binding(1, 0), buffer(1)),
            (
                binding(2, 0),
                msl::BindTarget {
                    texture: Some(0),
                    ..Default::default()
                },
            ),
            (
                binding(2, 1),
                msl::BindTarget {
                    sampler: Some(msl::BindSamplerTarget::Resource(0)),
                    ..Default::default()
                },
            ),
        ]);
        // The lens array is runtime-sized, so naga reads its byte length from `buffer(2)`.
        let entry_point_resources = msl::EntryPointResources {
            resources,
            sizes_buffer: Some(2),
            ..Default::default()
        };
        let options = msl::Options {
            lang_version: (2, 1),
            per_entry_point_map: [
                "vs_liquid_glass",
                "fs_liquid_glass",
                "vs_glass_backdrop",
                "fs_glass_backdrop",
            ]
            .into_iter()
            .map(|name| (name.to_string(), entry_point_resources.clone()))
            .collect(),
            fake_missing_bindings: false,
            force_loop_bounding: false,
            ..Default::default()
        };
        let (msl_source, translation) =
            msl::write_string(&module, &info, &options, &msl::PipelineOptions::default())
                .expect("translate liquid_glass.wgsl to MSL");
        // naga skips an entry point it cannot translate instead of failing.
        for name in &translation.entry_point_names {
            if let Err(error) = name {
                panic!("liquid_glass.wgsl entry point did not translate to MSL: {error:?}");
            }
        }
        let out_path = PathBuf::from(env::var("OUT_DIR").unwrap()).join("liquid_glass.metal");
        std::fs::write(&out_path, msl_source).expect("write liquid_glass.metal");
        out_path
    }

    /// Locate the gpui crate directory relative to this crate.
    fn find_gpui_crate_dir() -> PathBuf {
        gpui::GPUI_MANIFEST_DIR.into()
    }

    /// To enable runtime compilation, we need to "stitch" the shaders file with the generated header
    /// so that it is self-contained.
    #[cfg(feature = "runtime_shaders")]
    fn emit_stitched_shaders(header_path: &Path) {
        fn stitch_header(header: &Path, shader_path: &Path) -> std::io::Result<PathBuf> {
            let header_contents = std::fs::read_to_string(header)?;
            let shader_contents = std::fs::read_to_string(shader_path)?;
            let stitched_contents = format!("{header_contents}\n{shader_contents}");
            let out_path =
                PathBuf::from(env::var("OUT_DIR").unwrap()).join("stitched_shaders.metal");
            std::fs::write(&out_path, stitched_contents)?;
            Ok(out_path)
        }
        let shader_source_path = "./src/shaders.metal";
        let shader_path = PathBuf::from(shader_source_path);
        stitch_header(header_path, &shader_path).unwrap();
        println!("cargo:rerun-if-changed={shader_source_path}");
    }

    #[cfg(not(feature = "runtime_shaders"))]
    fn compile_metal_shaders(header_path: &Path) {
        use std::process::{self, Command};
        let shader_path = "./src/shaders.metal";
        let air_output_path = PathBuf::from(env::var("OUT_DIR").unwrap()).join("shaders.air");
        let metallib_output_path =
            PathBuf::from(env::var("OUT_DIR").unwrap()).join("shaders.metallib");
        println!("cargo:rerun-if-changed={}", shader_path);

        let output = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-gline-tables-only",
                "-mmacosx-version-min=10.15.7",
                "-MO",
                "-c",
                shader_path,
                "-include",
                (header_path.to_str().unwrap()),
                "-o",
            ])
            .arg(&air_output_path)
            .output()
            .unwrap();

        if !output.status.success() {
            println!(
                "cargo::error=metal shader compilation failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            process::exit(1);
        }

        let glass_source_path =
            PathBuf::from(env::var("OUT_DIR").unwrap()).join("liquid_glass.metal");
        let glass_air_path = PathBuf::from(env::var("OUT_DIR").unwrap()).join("liquid_glass.air");
        let output = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-gline-tables-only",
                "-mmacosx-version-min=10.15.7",
                "-c",
            ])
            .arg(&glass_source_path)
            .arg("-o")
            .arg(&glass_air_path)
            .output()
            .unwrap();
        if !output.status.success() {
            println!(
                "cargo::error=liquid glass shader compilation failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            process::exit(1);
        }

        let output = Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(air_output_path)
            .arg(glass_air_path)
            .arg("-o")
            .arg(metallib_output_path)
            .output()
            .unwrap();

        if !output.status.success() {
            println!(
                "cargo::error=metallib compilation failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            process::exit(1);
        }
    }
}
