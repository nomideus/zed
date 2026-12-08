// Liquid Glass shader for gpui_wgpu, ported from bilalgursen/liquid-glass (MIT).
// Copyright (c) 2026 Bilal Abdullah Gürşen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Renders refracting glass lenses with chromatic dispersion, mipmapped frost blur,
// Fresnel rim highlights, surrounding mirror reflections, drop shadows, and cohesion.

struct GlobalParams {
    viewport_size: vec2<f32>,
    premultiplied_alpha: u32,
    pad: u32,
}

struct Bounds {
    origin: vec2<f32>,
    size: vec2<f32>,
}

struct Corners {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

struct LiquidGlass {
    order: u32,
    bend_mode: u32,
    flags: u32,
    near_count: u32,
    bounds: Bounds,
    content_mask: Bounds,
    body_bounds: Bounds,
    corner_radii: Corners,
    field_radii: Corners,
    surface_color: vec4<f32>,
    tint_color: vec4<f32>,
    border_color: vec4<f32>,
    outline_color: vec4<f32>,
    metrics: vec4<f32>,       // [unit, device_px, css_px, bevel]
    refraction_a: vec4<f32>,  // [band, refract, magnify, dispersion]
    refraction_b: vec4<f32>,  // [blur_center, blur_edge, frost, frost_blur]
    refraction_c: vec4<f32>,  // [frost_mix, frost_edge, saturation, bend_curve]
    refraction_d: vec4<f32>,  // [edge_band, edge_clear, strength, light_mix]
    lighting_a: vec4<f32>,    // [rim, rim_width, fresnel, inner_shading]
    lighting_b: vec4<f32>,    // [top_refl, top_base, caustic, border_width]
    shadow_params: vec4<f32>, // [shadow_opacity, shadow_softness, shadow_offset, outline_width]
    bezel_params: vec4<f32>,  // [bezel_depth, bezel_bend, bezel_zoom, bezel_shine]
    dir_radial: vec4<f32>,    // [light_dir_x, light_dir_y, radial_x, radial_y]
    mirror_params: vec4<f32>, // [mirror_line, mirror_band, mirror_depth, mirror_reach]
    glow: vec4<f32>,          // [local_x, local_y, radius, amount]
    pointer_light: vec4<f32>, // [local_x, local_y, radius, amount]
    near_box: array<vec4<f32>, 4>,
    near_shape: array<vec4<f32>, 4>,
    backdrop_rect: vec4<f32>, // [x, y, width, height] copied into t_backdrop, device px
    opacity: f32,
    backdrop_group: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;
@group(1) @binding(0) var<storage, read> b_liquid_glass: array<LiquidGlass>;
@group(2) @binding(0) var t_backdrop: texture_2d<f32>;
@group(2) @binding(1) var s_backdrop: sampler;

const FLAG_TEXTURED: u32 = 1u;
const FLAG_SHADOW_FLUSH: u32 = 2u;
const FLAG_CURSOR_LIGHT: u32 = 4u;
const FLAG_HAS_OUTLINE: u32 = 8u;
const FLAG_MIRROR_ENABLED: u32 = 16u;
const FLAG_TINTED: u32 = 32u;
const FLAG_NEAR_SIBLING_SHIFT: u32 = 6u;

const BEND_EDGE: u32 = 0u;
const BEND_RADIAL: u32 = 1u;
const BEND_BEZEL: u32 = 2u;
const BEND_GATHER: u32 = 3u;
const BEND_WAVE: u32 = 4u;

const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

struct GlassVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) glass_id: u32,
    @location(1) clip_distances: vec4<f32>,
}

struct BackdropVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) rect: vec4<f32>,
}

@vertex
fn vs_glass_backdrop(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> BackdropVarying {
    let x = f32((vertex_id << 1u) & 2u);
    let y = f32(vertex_id & 2u);
    var out: BackdropVarying;
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.rect = b_liquid_glass[instance_id].backdrop_rect;
    return out;
}

@fragment
fn fs_glass_backdrop(input: BackdropVarying) -> @location(0) vec4<f32> {
    // Extend the last row/column across the cached allocation before mip generation.
    // A smaller batch must never blur stale pixels from the preceding batch.
    let pixel = input.rect.xy + clamp(input.position.xy, vec2<f32>(0.5), max(input.rect.zw - 0.5, vec2<f32>(0.5)));
    // textureLoad does not clamp, and the MSL translation has no bounds checks. An empty
    // rect at the right or bottom edge would otherwise read one texel past the frame.
    let last = vec2<i32>(textureDimensions(t_backdrop, 0)) - vec2<i32>(1);
    return textureLoad(t_backdrop, clamp(vec2<i32>(pixel), vec2<i32>(0), last), 0);
}

fn to_device_position(px_pos: vec2<f32>) -> vec4<f32> {
    let ndc = px_pos / globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(ndc, 0.0, 1.0);
}

fn distance_from_clip_rect(px_pos: vec2<f32>, clip_bounds: Bounds) -> vec4<f32> {
    let tl = px_pos - clip_bounds.origin;
    let br = clip_bounds.origin + clip_bounds.size - px_pos;
    return vec4<f32>(tl.x, br.x, tl.y, br.y);
}

@vertex
fn vs_liquid_glass(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> GlassVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let px_pos = unit_vertex * b_liquid_glass[instance_id].bounds.size + b_liquid_glass[instance_id].bounds.origin;

    var out: GlassVarying;
    out.position = to_device_position(px_pos);
    out.glass_id = instance_id;
    out.clip_distances = distance_from_clip_rect(px_pos, b_liquid_glass[instance_id].content_mask);
    return out;
}

fn round_rect_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn body_rect_sdf(p: vec2<f32>, half_size: vec2<f32>, corners: vec4<f32>) -> f32 {
    let left_r = select(corners.w, corners.x, p.y < 0.0);
    let right_r = select(corners.z, corners.y, p.y < 0.0);
    let r = select(right_r, left_r, p.x < 0.0);
    return round_rect_sdf(p, half_size, r);
}

fn grad_round_rect_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> vec2<f32> {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    let s = vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
    if (q.x > 0.0 || q.y > 0.0) {
        let m = max(q, vec2<f32>(0.0));
        return s * (m / max(length(m), 1e-5));
    }
    let gx = select(0.0, 1.0, q.x >= q.y);
    return s * vec2<f32>(gx, 1.0 - gx);
}

fn body_rect_grad(p: vec2<f32>, half_size: vec2<f32>, corners: vec4<f32>) -> vec2<f32> {
    let left_r = select(corners.w, corners.x, p.y < 0.0);
    let right_r = select(corners.z, corners.y, p.y < 0.0);
    let r = select(right_r, left_r, p.x < 0.0);
    let grad_r = min(r * 1.5, min(half_size.x, half_size.y));
    return grad_round_rect_sdf(p, half_size, grad_r);
}

fn melt_sdf(a: f32, b: f32, k: f32) -> f32 {
    let kk = max(k, 1e-3) * 1.5;
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk * (1.0 / 6.0);
}

fn glass_shape(p: vec2<f32>, half_size: vec2<f32>, corners: vec4<f32>, glass_id: u32) -> f32 {
    var s = body_rect_sdf(p, half_size, corners);
    let count = min(b_liquid_glass[glass_id].near_count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let nb = b_liquid_glass[glass_id].near_box[i];
        let ns = b_liquid_glass[glass_id].near_shape[i];
        let nd = round_rect_sdf(p - nb.xy, nb.zw, ns.x);
        s = melt_sdf(nd, s, ns.z);
    }
    return s;
}

fn glass_field(p: vec2<f32>, half_size: vec2<f32>, field_corners: vec4<f32>, glass_id: u32) -> f32 {
    var f = body_rect_sdf(p, half_size, field_corners);
    let count = min(b_liquid_glass[glass_id].near_count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let nb = b_liquid_glass[glass_id].near_box[i];
        let ns = b_liquid_glass[glass_id].near_shape[i];
        let nd = round_rect_sdf(p - nb.xy, nb.zw, ns.y);
        f = melt_sdf(nd, f, ns.z);
    }
    return f;
}

fn sibling_owner_mask(
    p: vec2<f32>,
    half_size: vec2<f32>,
    corners: vec4<f32>,
    glass_id: u32,
    flags: u32,
    css_px: f32,
) -> f32 {
    if ((flags & (15u << FLAG_NEAR_SIBLING_SHIFT)) == 0u) {
        return 1.0;
    }
    let self_d = body_rect_sdf(p, half_size, corners);
    let count = min(b_liquid_glass[glass_id].near_count, 4u);
    let feather = max(0.75 * css_px, 1e-3);
    var owner = 1.0;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        if ((flags & (1u << (FLAG_NEAR_SIBLING_SHIFT + i))) == 0u) {
            continue;
        }
        let nb = b_liquid_glass[glass_id].near_box[i];
        let ns = b_liquid_glass[glass_id].near_shape[i];
        let nd = round_rect_sdf(p - nb.xy, nb.zw, ns.x);
        // Own this lens's half of the liquid bridge (with a small 0.75px overlap bias at the
        // midpoint so premultiplied SrcOver never dips in alpha), while never painting inside
        // a sibling's body or over its already-painted children.
        let half_mask = 1.0 - smoothstep(0.0, feather, self_d - nd);
        let outside_neighbor = smoothstep(-0.5 * css_px, 0.5 * css_px, nd);
        owner = min(owner, min(half_mask, outside_neighbor));
    }
    return owner;
}

fn safe_pow(base: f32, exp_v: f32) -> f32 {
    return select(0.0, pow(max(base, 1e-6), exp_v), base > 0.0);
}

fn safe_pow3(base: vec3<f32>, exp_v: f32) -> vec3<f32> {
    return select(
        vec3<f32>(0.0),
        pow(max(base, vec3<f32>(1e-6)), vec3<f32>(exp_v)),
        base > vec3<f32>(0.0),
    );
}

fn dim_f(k: f32) -> f32 {
    return safe_pow(clamp(k, 0.0, 1.0), 1.0 / 2.2);
}

fn dim_v3(k: vec3<f32>) -> vec3<f32> {
    return safe_pow3(clamp(k, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0 / 2.2);
}

fn bevel_height(
    p: vec2<f32>,
    bevel: f32,
    half_size: vec2<f32>,
    corners: vec4<f32>,
    glass_id: u32,
) -> f32 {
    let d = glass_shape(p, half_size, corners, glass_id);
    let t = safe_pow(clamp(-d / max(bevel, 1e-3), 0.0, 1.0), 1.0 / 1.4);
    return sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0));
}

fn to_uv_local(local_design: vec2<f32>, body_center_px: vec2<f32>, unit: f32, rect: vec4<f32>, lod: f32) -> vec2<f32> {
    let px = body_center_px + local_design * unit - rect.xy;
    // Fractional LOD samples both adjacent levels. Tiny regions collapse to their center.
    let level = min(ceil(max(lod, 0.0)), f32(textureNumLevels(t_backdrop) - 1u));
    let pad = min(vec2<f32>(0.5 * exp2(level)), rect.zw * 0.5);
    let texel = clamp(px, pad, rect.zw - pad);
    return texel / vec2<f32>(textureDimensions(t_backdrop, 0));
}

fn sample_backdrop(uv: vec2<f32>, lod: f32, surface: vec3<f32>) -> vec3<f32> {
    let c = textureSampleLevel(t_backdrop, s_backdrop, uv, max(lod, 0.0));
    return c.rgb + (1.0 - c.a) * surface;
}

fn apply_glass_face(
    rgb_in: vec3<f32>,
    tint: vec3<f32>,
    tint_alpha: f32,
    frost_cover: f32,
    tinted: bool,
    edge: f32,
    edge_clear: f32,
    saturation: f32,
) -> vec3<f32> {
    var rgb = rgb_in;
    let tint_keep = select(1.0, 1.0 - edge * edge_clear, tinted);
    let tint_luma = dot(tint, LUMA);
    let tint_chroma = max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b));
    let is_chromatic = tint_chroma > 0.15;
    let is_dark_glass = !is_chromatic && tint_luma < 0.5;

    // Vibrancy boost (extra chroma retention on smoked dark glass per iOS 27 faceChroma = 1.30).
    let eff_sat = select(saturation, saturation * 1.08, is_dark_glass);
    if (eff_sat != 1.0) {
        rgb = max(mix(vec3<f32>(dot(rgb, LUMA)), rgb, eff_sat), vec3<f32>(0.0));
    }

    let luma = clamp(dot(rgb, LUMA), 0.0, 1.0);

    if (is_chromatic) {
        // Luminance-preserving jewel tint (liquid_glass_widgets applyGlassColorBracketed):
        // bright backdrop stripes shine through vividly while dark regions stay rich.
        let dark_tint = tint * 0.42;
        let bright_tint = mix(tint, vec3<f32>(1.0), 0.36);
        let bracketed = mix(dark_tint, bright_tint, smoothstep(0.08, 0.92, luma));
        let mix_w = clamp(tint_alpha * 1.15, 0.0, 0.72) * tint_keep;
        rgb = mix(rgb, bracketed, mix_w);
    } else if (!is_dark_glass) {
        // Light glass (iOS 27 glassFace): clear glass stays crystal-clear; tinted/frosted
        // lifts deep shadows smoothly toward luminous milk-glass without turning opaque.
        let face_black = select(0.05, 0.24, tinted);
        let face_w = clamp(tint_alpha * 0.95 + frost_cover * 0.75, 0.0, 0.72) * tint_keep;
        if (face_w > 0.001) {
            let target_luma = mix(face_black, 0.97, luma);
            let lifted = clamp(rgb + vec3<f32>(target_luma - luma), vec3<f32>(0.0), vec3<f32>(1.0));
            rgb = mix(rgb, lifted, face_w * 0.55);
        }
        if (tint_alpha > 0.0) {
            let wash = select(tint_alpha * 0.75, tint_alpha * 0.90, tinted);
            rgb = mix(rgb, tint, wash * tint_keep);
        }
    } else {
        // Dark smoked glass (iOS 27 dark face): compress bright backdrop highlights softly
        // into deep obsidian glass while keeping dark/midtone areas rich without brightening them.
        let smoke_w = clamp(tint_alpha * 2.4 + frost_cover * 0.85, 0.0, 1.0);
        let max_luma = mix(0.68, 0.40, smoke_w);
        if (luma > max_luma) {
            let compressed = max_luma + (luma - max_luma) * 0.22;
            rgb = rgb * (compressed / max(luma, 1e-4));
        }
        // Gentle floor lift only for near-black backgrounds so dark pills remain distinguishable on black.
        let dark_lift = select(0.015, 0.03, tinted) * smoothstep(0.16, 0.0, luma) * tint_keep;
        rgb = rgb + vec3<f32>(dark_lift);
        if (tint_alpha > 0.0) {
            rgb = mix(rgb, tint, tint_alpha * 0.90 * tint_keep);
        }
    }

    if (frost_cover > 0.0) {
        let frost_mix_w = select(frost_cover * 0.48, frost_cover * 0.35, is_dark_glass);
        rgb = mix(rgb, tint, frost_mix_w * tint_keep);
    }
    return rgb;
}

fn sample_bent(
    local_design: vec2<f32>,
    bend: vec2<f32>,
    split: f32,
    lod: f32,
    body_center_px: vec2<f32>,
    unit: f32,
    surface: vec3<f32>,
    rect: vec4<f32>,
) -> vec3<f32> {
    if (abs(split) <= 1e-4 || dot(bend, bend) * unit * unit < 0.04) {
        return sample_backdrop(to_uv_local(local_design + bend, body_center_px, unit, rect, lod), lod, surface);
    }
    let r = sample_backdrop(to_uv_local(local_design + bend * (1.0 + split), body_center_px, unit, rect, lod), lod, surface).r;
    let g = sample_backdrop(to_uv_local(local_design + bend, body_center_px, unit, rect, lod), lod, surface).g;
    let b = sample_backdrop(to_uv_local(local_design + bend * (1.0 - split), body_center_px, unit, rect, lod), lod, surface).b;
    return vec3<f32>(r, g, b);
}

fn frost_lod(sigma: f32, unit: f32) -> f32 {
    let sigma_px = max(sigma * unit, 0.0);
    // Matches the separable Gaussian mip pyramid variance: sigma_k^2 = 1.21918 * (4^k - 1).
    return 0.5 * log2(1.0 + sigma_px * sigma_px / 1.21918);
}

fn wave_hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + vec2<f32>(45.32));
    return fract(q.x * q.y);
}

fn wave_sparkles(
    local: vec2<f32>,
    n: vec2<f32>,
    sd: f32,
    band_w: f32,
    t: f32,
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
    c3: vec3<f32>,
) -> vec4<f32> {
    let band_u = sd / max(band_w * 0.55, 1.0);
    let band_env = exp(-(band_u * band_u));
    if (band_env < 0.02) {
        return vec4<f32>(0.0);
    }
    var accum_rgb = vec3<f32>(0.0);
    var accum_a = 0.0;
    let tang = vec2<f32>(-n.y, n.x);
    for (var layer = 0u; layer < 2u; layer += 1u) {
        let scale = select(28.0, 44.0, layer == 1u);
        let drift = tang * (t * select(18.0, -24.0, layer == 1u)) - n * (t * select(12.0, 18.0, layer == 1u));
        let grid_uv = (local + drift + vec2<f32>(f32(layer) * 71.3, f32(layer) * 37.9)) / scale;
        let cell = floor(grid_uv);
        let f = fract(grid_uv) - vec2<f32>(0.5);
        let rnd = wave_hash21(cell + vec2<f32>(f32(layer) * 19.0));
        if (rnd > 0.62) {
            let jitter = vec2<f32>(
                wave_hash21(cell + vec2<f32>(3.1, 7.7)) - 0.5,
                wave_hash21(cell + vec2<f32>(9.4, 2.3)) - 0.5,
            ) * 0.52;
            let d = length(f - jitter);
            let r = mix(0.08, 0.22, wave_hash21(cell + vec2<f32>(11.0, 5.0)));
            let bokeh = smoothstep(r, r * 0.15, d);
            let pulse = 0.55 + 0.45 * sin(t * 6.5 + rnd * 28.0);
            let w = bokeh * pulse * band_env * (0.45 + 0.55 * rnd);
            let hue_t = fract(rnd * 3.7 + t * 0.25);
            let col = mix(
                mix(c0, c1, smoothstep(0.0, 0.35, hue_t)),
                mix(c2, c3, smoothstep(0.5, 1.0, hue_t)),
                smoothstep(0.35, 0.75, hue_t),
            );
            accum_rgb += mix(col, vec3<f32>(1.0), 0.35) * w;
            accum_a += w;
        }
    }
    return vec4<f32>(accum_rgb, clamp(accum_a, 0.0, 1.0));
}

fn radial_ratio(d: f32, half_size: vec2<f32>, edge_band: f32, bevel: f32, css_px: f32) -> f32 {
    let raw_depth = min(half_size.x, half_size.y) * edge_band / 0.35;
    let depth = max(min(raw_depth, max(bevel * 2.2, 36.0 * css_px)), 1e-3);
    return clamp(1.0 - abs(d) / depth, 0.0, 1.0);
}

fn radial_bend(
    q: vec2<f32>,
    d: f32,
    half_size: vec2<f32>,
    edge_band: f32,
    bevel: f32,
    bend_curve: f32,
    css_px: f32,
    radial: vec2<f32>,
) -> vec2<f32> {
    let ratio = radial_ratio(d, half_size, edge_band, bevel, css_px);
    let k = safe_pow(ratio, bend_curve) * smoothstep(1.5 * css_px, -0.5 * css_px, d);
    return -q / max(length(q), 1e-4) * k * radial;
}

@fragment
fn fs_liquid_glass(input: GlassVarying) -> @location(0) vec4<f32> {
    let gid = input.glass_id;
    let metrics = b_liquid_glass[gid].metrics;
    let unit = max(metrics.x, 1e-4);
    let css_px = metrics.z;
    let body_bounds = b_liquid_glass[gid].body_bounds;
    let body_center_px = body_bounds.origin + body_bounds.size * 0.5;
    let half_size = max(body_bounds.size * 0.5 / unit, vec2<f32>(0.5));
    let local = (input.position.xy - body_center_px) / unit;

    let raw_corners = b_liquid_glass[gid].corner_radii;
    let corners = vec4<f32>(
        raw_corners.top_left,
        raw_corners.top_right,
        raw_corners.bottom_right,
        raw_corners.bottom_left,
    ) / unit;

    let dist = glass_shape(local, half_size, corners, gid);
    // Compute derivatives in uniform control flow before any early returns.
    let aa = max(fwidth(dist), 1e-4);

    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let flags = b_liquid_glass[gid].flags;
    let owner_mask = sibling_owner_mask(local, half_size, corners, gid, flags, css_px);
    if (owner_mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let strength = b_liquid_glass[gid].refraction_d.z;
    let ny = local.y / half_size.y;
    let nx = local.x / half_size.x;

    let mask = 1.0 - smoothstep(-aa, aa, dist);

    // Drop shadow fading smoothly inside the glass bounds margin. A fully covered
    // pixel shows only the glass, so the shadow's two shape evaluations are skipped.
    var sh = 0.0;
    if (mask < 1.0) {
        let shadow_params = b_liquid_glass[gid].shadow_params;
        let shadow_amount = shadow_params.x * strength;
        if (shadow_amount > 1e-4) {
            let shadow_soft = max(shadow_params.y, 1.0);
            let shadow_offset = shadow_params.z;
            let shadow_flush = select(0.0, 1.0, (flags & FLAG_SHADOW_FLUSH) != 0u);
            let bounds = b_liquid_glass[gid].bounds;
            let v_fade = smoothstep(-0.1, 0.9, ny) * 0.92 + 0.08;
            let outside = mix(smoothstep(-4.0, 14.0, dist), 1.0, shadow_flush);
            let near_sh = 1.0 - smoothstep(-6.0, shadow_soft, glass_shape(local - vec2<f32>(0.0, shadow_offset), half_size, corners, gid));
            let far_sh = 1.0 - smoothstep(-10.0, shadow_soft * 1.5, glass_shape(local - vec2<f32>(0.0, shadow_offset * 1.6), half_size, corners, gid));
            let local_in_bounds = input.position.xy - bounds.origin;
            let edge_margin = min(
                min(local_in_bounds.x, local_in_bounds.y),
                min(bounds.size.x - local_in_bounds.x, bounds.size.y - local_in_bounds.y),
            );
            sh = clamp((near_sh + far_sh) * shadow_amount * v_fade * outside, 0.0, 0.85) * smoothstep(0.0, 14.0, edge_margin);
        }
    }
    let outside_col = vec4<f32>(0.0, 0.0, 0.0, 1.0 - dim_f(1.0 - sh));
    let effective_opacity = b_liquid_glass[gid].opacity * owner_mask;

    if (mask <= 0.0) {
        return outside_col * effective_opacity;
    }

    let rect = b_liquid_glass[gid].backdrop_rect;
    let surface = b_liquid_glass[gid].surface_color.rgb;
    let tint_color = b_liquid_glass[gid].tint_color;
    let tint = tint_color.rgb;
    let tint_alpha = tint_color.a;
    let bevel = max(metrics.w, 2.0);
    let refraction_a = b_liquid_glass[gid].refraction_a;
    let refraction_b = b_liquid_glass[gid].refraction_b;
    let refraction_c = b_liquid_glass[gid].refraction_c;
    let refraction_d = b_liquid_glass[gid].refraction_d;
    let band = refraction_a.x;
    let refract = refraction_a.y;
    let magnify = refraction_a.z;
    let disp = refraction_a.w;
    let blur_center = refraction_b.x;
    let blur_edge = refraction_b.y;
    let frost_cover = refraction_b.z;
    let frost_blur = refraction_b.w;
    let frost_mix = refraction_c.x;
    let frost_edge = refraction_c.y;
    let saturation = refraction_c.z;
    let bend_curve = max(refraction_c.w, 0.05);
    let edge_band = max(refraction_d.x, 0.01);
    let edge_clear = refraction_d.y;
    let light_mix = refraction_d.w;

    let outline_width = b_liquid_glass[gid].shadow_params.w;
    let line_width = b_liquid_glass[gid].lighting_b.w;
    let u_rim_width = max(b_liquid_glass[gid].lighting_a.y, 0.05);
    let bend_mode = b_liquid_glass[gid].bend_mode;
    let near_count = b_liquid_glass[gid].near_count;
    let bezel_params = b_liquid_glass[gid].bezel_params;
    let dir_radial = b_liquid_glass[gid].dir_radial;

    let textured = (flags & FLAG_TEXTURED) != 0u;
    let has_outline = (flags & FLAG_HAS_OUTLINE) != 0u && outline_width > 0.0;
    let tinted = (flags & FLAG_TINTED) != 0u;

    let glow = b_liquid_glass[gid].glow;
    var glow_at = 0.0;
    if (glow.w > 0.0 && bend_mode != BEND_GATHER && bend_mode != BEND_WAVE) {
        let gd = (local - glow.xy) / max(glow.z, 1.0);
        glow_at = glow.w * exp(-dot(gd, gd));
    }

    if (textured && bend_mode == BEND_GATHER) {
        let origin = glow.xy;
        let span = max(glow.z, 320.0);
        let gather_amt = clamp(bezel_params.x, 0.0, 1.5);
        let ripple_radius = max(bezel_params.y, 0.0);
        let ripple_amp = clamp(bezel_params.z, 0.0, 1.5);
        let split_px = max(bezel_params.w, 0.0);
        let wave_band = max(refraction_a.x, 8.0);
        let crest_push = refraction_a.y;
        let trough_pull = refraction_a.z;
        let haze_amt = max(refraction_a.w, 0.0);

        let d = local - origin;
        let d_len = length(d);
        let dir_o = select(vec2<f32>(1.0, 0.0), d / max(d_len, 1e-4), d_len > 1e-3);

        // Inward pull during gather + expanding crest and trailing trough ripple.
        let gather_move = dir_o * (gather_amt * 0.11 * d_len * exp(-d_len / (0.42 * span)));
        let u = (d_len - ripple_radius) / wave_band;
        let crest = exp(-0.5 * u * u);
        let u2 = u + 2.6;
        let trough = exp(-0.5 * u2 * u2);
        let wave_move = -dir_o * ((crest * crest_push - trough * trough_pull) * ripple_amp * 0.72);
        let move_px = gather_move + wave_move;

        let rgb_off = dir_o * (split_px * (crest * 0.75 + trough * 0.30) * ripple_amp);
        let wake_lod = clamp(
            (crest * 1.45 + trough * 0.95) * ripple_amp + gather_amt * 0.7 * exp(-d_len / (0.28 * span)),
            0.0,
            3.2,
        );
        let rr = sample_backdrop(to_uv_local(local + move_px + rgb_off, body_center_px, unit, rect, wake_lod), wake_lod, surface).r;
        let gg = sample_backdrop(to_uv_local(local + move_px, body_center_px, unit, rect, wake_lod), wake_lod, surface).g;
        let bb = sample_backdrop(to_uv_local(local + move_px - rgb_off, body_center_px, unit, rect, wake_lod), wake_lod, surface).b;
        var out_rgb = vec3<f32>(rr, gg, bb);

        let haze_u = d_len / max(span * 0.14, 48.0);
        let haze = haze_amt * gather_amt * exp(-(haze_u * haze_u)) * 0.22;
        out_rgb += tint * (crest * ripple_amp * 0.14 + trough * ripple_amp * 0.05) + vec3<f32>(haze);

        let alpha = clamp(
            length(move_px) / 2.2 + crest * ripple_amp * 0.88 + trough * ripple_amp * 0.45 + haze * 2.5,
            0.0,
            1.0,
        ) * effective_opacity;
        return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0) * alpha;
    }

    if (textured && bend_mode == BEND_WAVE) {
        let origin = glow.xy;
        let progress = clamp(glow.z, 0.0, 1.0);
        let t = glow.w;
        let front_pos = bezel_params.x;
        let band_w = max(bezel_params.y, 24.0);
        let wave_refract = bezel_params.z;
        let wave_disp = max(bezel_params.w, 0.0);
        let dir_code = refraction_d.x;

        var n = vec2<f32>(0.0, 1.0);
        var sd = 0.0;
        var along = 0.0;
        if (dir_code < 0.5) {
            let rel = local - origin;
            let dist_o = length(rel);
            let ang = atan2(rel.y, rel.x);
            n = select(vec2<f32>(1.0, 0.0), rel / max(dist_o, 1e-4), dist_o > 1e-3);
            let undulate = sin(ang * 5.0 + t * 2.8) * 14.0 + sin(ang * 3.0 - t * 2.1) * 9.0;
            sd = dist_o - (front_pos + undulate);
            along = ang * max(front_pos, 120.0) * 0.5;
        } else if (dir_code < 1.5) {
            // Top -> Bottom
            let perp = local.x;
            let undulate = sin(perp * 0.014 + t * 2.8) * 14.0 + sin(perp * 0.008 - t * 1.9) * 9.0;
            let axis_pos = local.y + half_size.y;
            n = vec2<f32>(0.0, 1.0);
            sd = axis_pos - (front_pos + undulate);
            along = perp;
        } else if (dir_code < 2.5) {
            // Bottom -> Top
            let perp = local.x;
            let undulate = sin(perp * 0.014 + t * 2.8) * 14.0 + sin(perp * 0.008 - t * 1.9) * 9.0;
            let axis_pos = half_size.y - local.y;
            n = vec2<f32>(0.0, -1.0);
            sd = axis_pos - (front_pos + undulate);
            along = perp;
        } else if (dir_code < 3.5) {
            // Left -> Right
            let perp = local.y;
            let undulate = sin(perp * 0.014 + t * 2.8) * 14.0 + sin(perp * 0.008 - t * 1.9) * 9.0;
            let axis_pos = local.x + half_size.x;
            n = vec2<f32>(1.0, 0.0);
            sd = axis_pos - (front_pos + undulate);
            along = perp;
        } else {
            // Right -> Left
            let perp = local.y;
            let undulate = sin(perp * 0.014 + t * 2.8) * 14.0 + sin(perp * 0.008 - t * 1.9) * 9.0;
            let axis_pos = half_size.x - local.x;
            n = vec2<f32>(-1.0, 0.0);
            sd = axis_pos - (front_pos + undulate);
            along = perp;
        }

        let env = smoothstep(0.0, 0.07, progress) * (1.0 - smoothstep(0.84, 1.0, progress));
        let u = sd / max(band_w * 0.45, 1.0);
        let crest = exp(-0.5 * u * u);
        let u2 = u + 2.15;
        let trough = exp(-0.5 * u2 * u2);

        let wave_move = -n * ((crest * wave_refract * 0.26 - trough * wave_refract * 0.10) * env);
        let split_vec = n * ((crest * 0.65 + trough * 0.25) * wave_disp * 3.6 * env);
        let wake_lod = clamp((crest * 1.15 + trough * 0.70) * env, 0.0, 2.4);

        let c0 = b_liquid_glass[gid].tint_color.rgb;
        let c1 = b_liquid_glass[gid].border_color.rgb;
        let c2 = b_liquid_glass[gid].outline_color.rgb;
        let c3 = b_liquid_glass[gid].surface_color.rgb;
        let ph = fract(along * 0.002 + t * 0.35);
        let halo_col = mix(
            mix(c0, c1, smoothstep(0.0, 0.35, ph)),
            mix(c2, c3, smoothstep(0.55, 1.0, ph)),
            smoothstep(0.3, 0.72, ph),
        );

        let rr = sample_backdrop(to_uv_local(local + wave_move + split_vec, body_center_px, unit, rect, wake_lod), wake_lod, surface).r;
        let gg = sample_backdrop(to_uv_local(local + wave_move, body_center_px, unit, rect, wake_lod), wake_lod, surface).g;
        let bb = sample_backdrop(to_uv_local(local + wave_move - split_vec, body_center_px, unit, rect, wake_lod), wake_lod, surface).b;
        var out_rgb = vec3<f32>(rr, gg, bb);

        let rim_glow = crest * env * (0.14 + 0.06 * abs(sin(along * 0.015 + t * 2.0)));
        out_rgb += halo_col * rim_glow + vec3<f32>(crest * env * 0.07);

        let sp = wave_sparkles(local, n, sd, band_w, t, c0, c1, c2, c3);
        out_rgb += sp.rgb * env * 0.52;

        let alpha = clamp(smoothstep(0.05, 0.55, crest) * 0.96 + trough * 0.34 + sp.a * 0.65, 0.0, 1.0) * env * effective_opacity;
        return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0) * alpha;
    }

    let rim_w = max(metrics.y * 1.1, 1.0) * u_rim_width;
    let blur_shift = log2(max(unit / 2.27, 1e-3));
    let lens_depth = max(bevel, 10.0 * css_px);

    var active_band_du = max(lens_depth, max(12.0 * css_px, rim_w * 4.0));
    if (bend_mode == BEND_BEZEL) {
        active_band_du = max(active_band_du, bezel_params.x);
    } else if (bend_mode == BEND_EDGE && band > 0.0) {
        active_band_du = max(active_band_du, band);
    }
    let radial_active = bend_mode == BEND_RADIAL
        && (dir_radial.z > 0.0 || dir_radial.w > 0.0)
        && radial_ratio(dist, half_size, edge_band, bevel, css_px) > 1e-3;
    let pointer_light = b_liquid_glass[gid].pointer_light;
    let is_flat_interior = textured
        && mask >= 1.0
        && near_count == 0u
        && -dist >= active_band_du
        && !radial_active
        && glow_at <= 0.0
        && pointer_light.w <= 0.0
        && (!has_outline || outline_width + aa < -dist)
        && line_width + aa < -dist;
    if (is_flat_interior) {
        var sample_pt = local;
        var sharp_lod = max(blur_center + blur_shift, 0.0);
        if (bend_mode == BEND_BEZEL && bezel_params.x > 0.0) {
            sample_pt = local / clamp(bezel_params.z, 0.25, 8.0);
            sharp_lod = 0.0;
        } else if (bend_mode == BEND_RADIAL) {
            sharp_lod = max(blur_shift, 0.0);
        } else {
            sample_pt = local / max(magnify + 1.0, 0.25);
        }
        var flat_rgb = vec3<f32>(0.0);
        if (frost_blur > 0.0) {
            let flod = frost_lod(frost_blur, unit);
            let frost = sample_backdrop(
                to_uv_local(sample_pt, body_center_px, unit, rect, flod),
                flod,
                surface,
            );
            if (frost_mix < 1.0) {
                let sharp = sample_backdrop(
                    to_uv_local(sample_pt, body_center_px, unit, rect, sharp_lod),
                    sharp_lod,
                    surface,
                );
                flat_rgb = mix(sharp, frost, frost_mix);
            } else {
                flat_rgb = frost;
            }
        } else {
            flat_rgb = sample_backdrop(
                to_uv_local(sample_pt, body_center_px, unit, rect, sharp_lod),
                sharp_lod,
                surface,
            );
        }
        flat_rgb = apply_glass_face(
            flat_rgb,
            tint,
            tint_alpha,
            frost_cover,
            tinted,
            0.0,
            edge_clear,
            saturation,
        );
        return vec4<f32>(clamp(flat_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0) * effective_opacity;
    }

    let raw_field_corners = b_liquid_glass[gid].field_radii;
    let field_corners = vec4<f32>(
        raw_field_corners.top_left,
        raw_field_corners.top_right,
        raw_field_corners.bottom_right,
        raw_field_corners.bottom_left,
    ) / unit;
    let lighting_a = b_liquid_glass[gid].lighting_a;
    let lighting_b = b_liquid_glass[gid].lighting_b;
    let u_rim = lighting_a.x;
    let u_fresnel = lighting_a.z;
    let u_caustic = lighting_b.z;

    // Surface normal from analytic rounded-rect gradient (single shape) or finite differences (cohesion).
    let eps = 1.25;
    var h = 1.0;
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var dir = vec2<f32>(0.0, 0.0);
    let edge = 1.0 - smoothstep(0.0, bevel * edge_band, -dist);
    let needs_dir = -dist < max(
        max(bevel * 1.6, bevel + eps * 1.5),
        max(rim_w * 4.0, 1.5 * css_px),
    ) || (textured && bend_mode == BEND_EDGE && band <= 0.0 && edge > 0.0);

    if (near_count == 0u) {
        if (-dist < bevel || needs_dir) {
            dir = body_rect_grad(local, half_size, corners);
        }
        if (-dist < bevel) {
            let t = safe_pow(clamp(-dist / bevel, 0.0, 1.0), 1.0 / 1.4);
            h = sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0));
            normal = normalize(vec3<f32>(-dir * (1.0 - t) / max(h, 0.08) * 1.4, 1.0));
        }
    } else {
        if (-dist < bevel + eps * 1.5) {
            h = bevel_height(local, bevel, half_size, corners, gid);
            let hx_val = bevel_height(local + vec2<f32>(eps, 0.0), bevel, half_size, corners, gid);
            let hy_val = bevel_height(local + vec2<f32>(0.0, eps), bevel, half_size, corners, gid);
            let grad = vec2<f32>(hx_val - h, hy_val - h) / eps;
            normal = normalize(vec3<f32>(-grad * 42.0, 1.0));
        }
        if (needs_dir) {
            let dx = glass_shape(local + vec2<f32>(eps, 0.0), half_size, corners, gid) - dist;
            let dy = glass_shape(local + vec2<f32>(0.0, eps), half_size, corners, gid) - dist;
            let perimeter_gradient = vec2<f32>(dx, dy);
            dir = perimeter_gradient / max(length(perimeter_gradient), 1e-4);
        }
    }
    let depth = clamp(1.0 - h, 0.0, 1.0);
    let rim_t = clamp(1.0 - max(-dist, 0.0) / lens_depth, 0.0, 1.0);
    let dome_arc = 1.0 - sqrt(max(1.0 - rim_t * rim_t, 0.0));
    let radial_dir = local / max(length(local), 1e-4);
    let tint_keep = select(1.0, 1.0 - edge * edge_clear, tinted);
    var glass_rgb = vec3<f32>(0.0);

    if (textured && bend_mode == BEND_BEZEL && bezel_params.x > 0.0) {
        var way = dir;
        if (near_count == 0u) {
            way = body_rect_grad(local, half_size, field_corners);
        } else {
            let fd = glass_field(local, half_size, field_corners, gid);
            let fdx = glass_field(local + vec2<f32>(eps, 0.0), half_size, field_corners, gid) - fd;
            let fdy = glass_field(local + vec2<f32>(0.0, eps), half_size, field_corners, gid) - fd;
            way = normalize(vec2<f32>(fdx, fdy) + vec2<f32>(1e-6));
        }
        let x = clamp(-dist / bezel_params.x, 0.0, 1.0);
        let pull = bezel_params.y * (1.0 - sqrt(max((2.0 - x) * x, 0.0)));
        let zoom = clamp(bezel_params.z, 0.25, 8.0);
        let base = local / zoom - way * pull;
        let spread = way * pull * (disp * 0.2);
        let split_active = dot(spread, spread) * unit * unit >= 0.04;
        if (frost_blur > 0.0) {
            let flod = frost_lod(frost_blur, unit);
            if (split_active) {
                glass_rgb = vec3<f32>(
                    sample_backdrop(to_uv_local(base + spread * 0.7778, body_center_px, unit, rect, flod), flod, surface).r,
                    sample_backdrop(to_uv_local(base, body_center_px, unit, rect, flod), flod, surface).g,
                    sample_backdrop(to_uv_local(base - spread * 0.7778, body_center_px, unit, rect, flod), flod, surface).b,
                );
            } else {
                glass_rgb = sample_backdrop(to_uv_local(base, body_center_px, unit, rect, flod), flod, surface);
            }
        } else if (split_active) {
            let wide = max(log2(max(length(spread) * unit / 3.0, 1.0)), 0.0);
            let a = sample_backdrop(to_uv_local(base + spread, body_center_px, unit, rect, wide), wide, surface);
            let b = sample_backdrop(to_uv_local(base + spread * 0.6667, body_center_px, unit, rect, wide), wide, surface);
            let c = sample_backdrop(to_uv_local(base + spread * 0.3333, body_center_px, unit, rect, wide), wide, surface);
            let d = sample_backdrop(to_uv_local(base, body_center_px, unit, rect, wide), wide, surface);
            let f = sample_backdrop(to_uv_local(base - spread * 0.3333, body_center_px, unit, rect, wide), wide, surface);
            let g = sample_backdrop(to_uv_local(base - spread * 0.6667, body_center_px, unit, rect, wide), wide, surface);
            let k = sample_backdrop(to_uv_local(base - spread, body_center_px, unit, rect, wide), wide, surface);
            glass_rgb = vec3<f32>(
                (a.r + b.r * 0.6667 + c.r * 0.3333) * 0.5,
                (b.g * 0.3333 + c.g * 0.6667 + d.g + f.g * 0.6667 + g.g * 0.3333) / 3.0,
                (f.b * 0.3333 + g.b * 0.6667 + k.b) * 0.5,
            );
        } else {
            glass_rgb = sample_backdrop(to_uv_local(base, body_center_px, unit, rect, 0.0), 0.0, surface);
        }
        glass_rgb = apply_glass_face(
            glass_rgb,
            tint,
            tint_alpha,
            frost_cover,
            tinted,
            edge,
            edge_clear,
            saturation,
        );
    } else if (textured && bend_mode == BEND_RADIAL && (dir_radial.z > 0.0 || dir_radial.w > 0.0)) {
        let ratio = radial_ratio(dist, half_size, edge_band, bevel, css_px);
        let sharp_lod = max(blur_shift, 0.0);
        let rad = dir_radial.zw;
        let b_raw = radial_bend(local, dist, half_size, edge_band, bevel, bend_curve, css_px, rad);
        let lens_grad = normalize(dir + 0.32 * radial_dir);
        let rim_pull = -lens_grad * min(refract * 0.65 * dome_arc, min(half_size.x, half_size.y) * 0.35);
        let b_combined = b_raw + rim_pull;
        let max_disp = min(half_size.x, half_size.y) * 0.45;
        let b_len = length(b_combined);
        let b = select(b_combined, b_combined * (max_disp / max(b_len, 1e-4)), b_len > max_disp);
        let prism_mask = clamp(abs(nx * ny) * 2.2 + 0.35, 0.0, 1.0) * smoothstep(0.08, 0.85, dome_arc);
        let split = disp * 0.90 * prism_mask;
        if (frost_blur > 0.0) {
            let sigma = frost_blur * mix(1.0, frost_edge, safe_pow(ratio, 1.3));
            let flod = frost_lod(sigma, unit);
            let rim_flod = flod * (1.0 - 0.80 * dome_arc);
            let rim_split = split * smoothstep(0.30, 0.90, dome_arc);
            let frost = sample_bent(local, b, rim_split, rim_flod, body_center_px, unit, surface, rect);
            if (frost_mix < 1.0) {
                let sharp = sample_bent(local, b, split, sharp_lod, body_center_px, unit, surface, rect);
                glass_rgb = mix(sharp, frost, frost_mix);
            } else {
                glass_rgb = frost;
            }
        } else {
            glass_rgb = sample_bent(local, b, split, sharp_lod, body_center_px, unit, surface, rect);
        }
        glass_rgb = apply_glass_face(
            glass_rgb,
            tint,
            tint_alpha,
            frost_cover,
            tinted,
            edge,
            edge_clear,
            saturation,
        );
    } else if (textured) {
        var bend_arc = dome_arc;
        var bend_dir = dir;
        if (band > 0.0) {
            var fd = dist;
            if (near_count == 0u) {
                fd = body_rect_sdf(local, half_size, field_corners);
                bend_dir = body_rect_grad(local, half_size, field_corners);
            } else {
                fd = glass_field(local, half_size, field_corners, gid);
                let fdx = glass_field(local + vec2<f32>(eps, 0.0), half_size, field_corners, gid) - fd;
                let fdy = glass_field(local + vec2<f32>(0.0, eps), half_size, field_corners, gid) - fd;
                bend_dir = normalize(vec2<f32>(fdx, fdy) + vec2<f32>(1e-6));
            }
            let bend_t = clamp(1.0 - max(-fd, 0.0) / band, 0.0, 1.0);
            bend_arc = 1.0 - sqrt(max(1.0 - bend_t * bend_t, 0.0));
        }
        let magnified = local / max(magnify * h + 1.0, 0.25);
        let lens_grad = normalize(bend_dir + 0.28 * radial_dir);
        let bend_mag = min(refract * bend_arc, min(half_size.x, half_size.y) * 0.45);
        let bend = -lens_grad * bend_mag;
        let prism_mask = clamp(abs(nx * ny) * 2.2 + 0.35, 0.0, 1.0) * smoothstep(0.06, 0.85, bend_arc);
        let split = disp * 0.95 * prism_mask;
        let lod = max(mix(blur_center, blur_edge, safe_pow(bend_arc, 1.3)) + blur_shift, 0.0);
        if (frost_blur > 0.0) {
            let sigma = frost_blur * mix(1.0, frost_edge, safe_pow(bend_arc, 1.3));
            let flod = frost_lod(sigma, unit);
            let rim_flod = flod * (1.0 - 0.82 * bend_arc);
            let rim_split = split * smoothstep(0.25, 0.90, bend_arc);
            let frost = sample_bent(magnified, bend, rim_split, rim_flod, body_center_px, unit, surface, rect);
            if (frost_mix < 1.0) {
                glass_rgb = mix(
                    sample_bent(magnified, bend, split, lod, body_center_px, unit, surface, rect),
                    frost,
                    frost_mix,
                );
            } else {
                glass_rgb = frost;
            }
        } else {
            glass_rgb = sample_bent(magnified, bend, split, lod, body_center_px, unit, surface, rect);
        }
        glass_rgb = apply_glass_face(
            glass_rgb,
            tint,
            tint_alpha,
            frost_cover,
            tinted,
            edge,
            edge_clear,
            saturation,
        );
    } else {
        glass_rgb = mix(surface, tint, tint_keep);
    }

    // Apple-calibrated razor-thin dual diagonal specular rim + 2.1px TIR meniscus ring.
    let fresnel = safe_pow(clamp(1.0 - normal.z, 0.0, 1.0), 5.0);
    let base_light = vec2<f32>(-0.70710677, -0.70710677);
    let light_axis = normalize(mix(base_light, dir_radial.xy, light_mix * 0.72));
    let d_lit = dot(dir, light_axis);
    let primary_lobe = safe_pow(max(d_lit, 0.0), 2.4);
    let echo_lobe = safe_pow(max(-d_lit, 0.0), 2.8) * 0.65;
    let dir_lobe = primary_lobe + echo_lobe;

    let tint_luma = dot(tint, LUMA);
    let tint_chroma = max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b));
    let dark_grazing = select(0.0, 0.035, tint_luma < 0.5 && tint_chroma <= 0.15);

    let inset_px = max(-dist, 0.0) / max(css_px, 1e-4);
    let spec_inset = max(inset_px - 0.55, 0.0);
    let rim_core = exp(-spec_inset / 0.95);
    let rim_tail = exp(-spec_inset / 5.5);
    let body_luma = clamp(dot(glass_rgb, LUMA), 0.0, 1.0);
    let luma_ease = safe_pow(1.0 - body_luma * 0.62, 0.35);

    // Thin 2.1px TIR meniscus depth ring just inside the lit rim.
    let meniscus_ring = exp(-pow((inset_px - 2.1) / 1.35, 2.0));
    let meniscus_darken = meniscus_ring * (1.0 - primary_lobe * 0.75) * 0.095 * u_rim * smoothstep(0.05, 0.65, dome_arc + 0.25);
    glass_rgb *= (1.0 - meniscus_darken);

    let press_boost = 1.0 + clamp(glow_at * 0.75 + pointer_light.w * 1.1, 0.0, 0.35);
    let spec_weight = (dir_lobe + dark_grazing) * luma_ease * u_rim * press_boost;
    let core_spec = spec_weight * 0.28 * rim_core
        + fresnel * (0.12 + 0.88 * primary_lobe) * u_fresnel * 3.2 * step(0.001, u_rim);
    let tail_spec = spec_weight * 0.045 * rim_tail;
    let tail_color = select(
        vec3<f32>(1.0),
        mix(vec3<f32>(1.0), mix(tint, vec3<f32>(1.0), 0.55), 0.35),
        tint_chroma > 0.15,
    );
    glass_rgb += vec3<f32>(core_spec) + tail_color * tail_spec;

    // Subtle 0.5px hairline separation on light achromatic glass's unlit cross-axis.
    let across = max(1.0 - d_lit * d_lit, 0.0);
    let hairline_mask = 1.0 - smoothstep(0.0, 0.65, inset_px);
    if (tint_luma >= 0.5 && tint_chroma <= 0.15) {
        glass_rgb = max(
            glass_rgb - vec3<f32>(0.11 * across * hairline_mask * u_rim),
            vec3<f32>(0.0),
        );
    }

    // Press glow: lifts luminance smoothly inside the pressed area.
    if (glow_at > 0.0) {
        let glass_l = max(dot(glass_rgb, LUMA), 1e-4);
        glass_rgb *= pow(glass_l, 1.0 / (1.0 + glow_at * 0.75)) / glass_l;
        glass_rgb += vec3<f32>(min(glow_at * 0.14, 0.08) * (1.0 - body_luma * 0.45));
    }

    // Silky radial touch/hover highlight bloom.
    if (pointer_light.w > 0.0) {
        let p_dist = length(local - pointer_light.xy);
        let p_rad = max(pointer_light.z, 1e-3);
        let radial = smoothstep(p_rad, p_rad * 0.22, p_dist);
        let bloom = pointer_light.w * radial * (0.65 + 0.35 * (1.0 - body_luma));
        glass_rgb += vec3<f32>(bloom);
    }

    // Subtle warm bottom caustic.
    let down = clamp(dir.y, 0.0, 1.0);
    glass_rgb += vec3<f32>(1.0, 0.94, 0.88) * smoothstep(0.72, 0.98, depth) * down * u_caustic * 0.45;

    // Inner border line and optional outer hairline: razor-thin directional glint for default 1px textured glass.
    let border_color = b_liquid_glass[gid].border_color;
    let line_alpha = step(1e-4, line_width) * border_color.a;
    if (line_alpha > 0.0) {
        if (textured && line_width <= 1.05 * css_px) {
            let dir_border_w = 0.55 * css_px;
            let dir_border_alpha = line_alpha * (0.10 + 0.90 * clamp(dir_lobe, 0.0, 1.0));
            glass_rgb = mix(
                glass_rgb,
                border_color.rgb,
                smoothstep(-dir_border_w - aa, -dir_border_w + aa, dist) * dir_border_alpha,
            );
        } else {
            glass_rgb = mix(
                glass_rgb,
                border_color.rgb,
                smoothstep(-line_width - aa, -line_width + aa, dist) * line_alpha,
            );
        }
    }
    if (has_outline) {
        let outline_color = b_liquid_glass[gid].outline_color;
        glass_rgb = mix(
            glass_rgb,
            outline_color.rgb,
            smoothstep(-outline_width - aa, -outline_width + aa, dist) * outline_color.a,
        );
    }

    // Bezel directional rim shine (additive glint, avoids opaque white ring stacking).
    let bezel_shine = bezel_params.w;
    if (bezel_shine > 0.0) {
        let to_light = abs(dir.x + dir.y);
        let along = max(-dist, 0.0) / (0.85 * css_px * sqrt(max(1.0, to_light)));
        if (along < 1.0) {
            let glint = bezel_shine * 0.34 * luma_ease * safe_pow(min(1.0, to_light), 1.8) * (1.0 - safe_pow(along, 1.5));
            glass_rgb += vec3<f32>(glint);
        }
    }

    return mix(outside_col, vec4<f32>(clamp(glass_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0), mask) * effective_opacity;
}
