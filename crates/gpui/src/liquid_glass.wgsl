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

const BEND_EDGE: u32 = 0u;
const BEND_RADIAL: u32 = 1u;
const BEND_BEZEL: u32 = 2u;

const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const GOLDEN_ANGLE: f32 = 2.39996323;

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
    let glass = b_liquid_glass[instance_id];
    let px_pos = unit_vertex * glass.bounds.size + glass.bounds.origin;

    var out: GlassVarying;
    out.position = to_device_position(px_pos);
    out.glass_id = instance_id;
    out.clip_distances = distance_from_clip_rect(px_pos, glass.content_mask);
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

fn melt_sdf(a: f32, b: f32, k: f32) -> f32 {
    let kk = max(k, 1e-3);
    let h = clamp(0.5 + 0.5 * (a - b) / kk, 0.0, 1.0);
    return mix(a, b, h) - kk * h * (1.0 - h);
}

fn glass_shape(p: vec2<f32>, half_size: vec2<f32>, corners: vec4<f32>, glass: LiquidGlass) -> f32 {
    var s = body_rect_sdf(p, half_size, corners);
    let count = min(glass.near_count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let nb = glass.near_box[i];
        let ns = glass.near_shape[i];
        let nd = round_rect_sdf(p - nb.xy, nb.zw, ns.x);
        s = melt_sdf(nd, s, ns.z);
    }
    return s;
}

fn glass_field(p: vec2<f32>, half_size: vec2<f32>, field_corners: vec4<f32>, glass: LiquidGlass) -> f32 {
    var f = body_rect_sdf(p, half_size, field_corners);
    let count = min(glass.near_count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let nb = glass.near_box[i];
        let ns = glass.near_shape[i];
        let nd = round_rect_sdf(p - nb.xy, nb.zw, ns.y);
        f = melt_sdf(nd, f, ns.z);
    }
    return f;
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
    glass: LiquidGlass,
) -> f32 {
    let d = glass_shape(p, half_size, corners, glass);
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

fn sample_around(
    local_design: vec2<f32>,
    spread: f32,
    body_center_px: vec2<f32>,
    unit: f32,
    surface: vec3<f32>,
    rect: vec4<f32>,
) -> vec3<f32> {
    let lod = log2(max(spread * unit, 1.0));
    let uv = to_uv_local(local_design, body_center_px, unit, rect, lod);
    return sample_backdrop(uv, lod, surface);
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
    let r = sample_backdrop(to_uv_local(local_design + bend * (1.0 + split), body_center_px, unit, rect, lod), lod, surface).r;
    let g = sample_backdrop(to_uv_local(local_design + bend, body_center_px, unit, rect, lod), lod, surface).g;
    let b = sample_backdrop(to_uv_local(local_design + bend * (1.0 - split), body_center_px, unit, rect, lod), lod, surface).b;
    return vec3<f32>(r, g, b);
}

fn sample_frosted(
    local_design: vec2<f32>,
    sigma: f32,
    body_center_px: vec2<f32>,
    unit: f32,
    surface: vec3<f32>,
    rect: vec4<f32>,
) -> vec3<f32> {
    let lod = max(log2(max(sigma * 0.8 * unit, 1e-4)) - 0.5, 0.0);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i: i32 = 0; i < 32; i = i + 1) {
        let f = f32(i) + 0.5;
        let r = sqrt(f / 32.0) * 2.5 * sigma;
        let a = f * GOLDEN_ANGLE;
        let w = exp(-0.5 * r * r / max(sigma * sigma, 1e-4));
        let uv = to_uv_local(local_design + r * vec2<f32>(cos(a), sin(a)), body_center_px, unit, rect, lod);
        sum += sample_backdrop(uv, lod, surface) * w;
        total += w;
    }
    return sum / max(total, 1e-4);
}

fn radial_ratio(d: f32, half_size: vec2<f32>, edge_band: f32) -> f32 {
    let depth = max(min(half_size.x, half_size.y) * edge_band / 0.35, 1e-3);
    return clamp(1.0 - abs(d) / depth, 0.0, 1.0);
}

fn radial_bend(q: vec2<f32>, d: f32, half_size: vec2<f32>, edge_band: f32, bend_curve: f32, css_px: f32, radial: vec2<f32>) -> vec2<f32> {
    let ratio = radial_ratio(d, half_size, edge_band);
    let k = safe_pow(ratio, bend_curve) * smoothstep(1.5 * css_px, -0.5 * css_px, d);
    return -q / max(length(q), 1e-4) * k * radial;
}

fn sample_frosted_radial(
    q: vec2<f32>,
    dq: f32,
    sigma: f32,
    half_size: vec2<f32>,
    corners: vec4<f32>,
    edge_band: f32,
    bend_curve: f32,
    css_px: f32,
    radial: vec2<f32>,
    body_center_px: vec2<f32>,
    unit: f32,
    surface: vec3<f32>,
    glass: LiquidGlass,
) -> vec3<f32> {
    let lod = max(log2(max(sigma * 0.8 * unit, 1e-4)) - 0.5, 0.0);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i: i32 = 0; i < 32; i = i + 1) {
        let f = f32(i) + 0.5;
        let r = sqrt(f / 32.0) * 2.5 * sigma;
        let a = f * GOLDEN_ANGLE;
        let t = q + r * vec2<f32>(cos(a), sin(a));
        let dt = glass_shape(t, half_size, corners, glass);
        let w = exp(-0.5 * r * r / max(sigma * sigma, 1e-4)) * step(dt, 0.0);
        let tap_uv = to_uv_local(t + radial_bend(t, dt, half_size, edge_band, bend_curve, css_px, radial), body_center_px, unit, glass.backdrop_rect, lod);
        sum += sample_backdrop(tap_uv, lod, surface) * w;
        total += w;
    }
    if (total > 1e-4) {
        return sum / total;
    }
    return sample_backdrop(
        to_uv_local(q + radial_bend(q, dq, half_size, edge_band, bend_curve, css_px, radial), body_center_px, unit, glass.backdrop_rect, lod),
        lod,
        surface,
    );
}

@fragment
fn fs_liquid_glass(input: GlassVarying) -> @location(0) vec4<f32> {
    let glass = b_liquid_glass[input.glass_id];
    let rect = glass.backdrop_rect;
    let unit = max(glass.metrics.x, 1e-4);
    let css_px = glass.metrics.z;
    let body_center_px = glass.body_bounds.origin + glass.body_bounds.size * 0.5;
    let half_size = max(glass.body_bounds.size * 0.5 / unit, vec2<f32>(0.5));
    let local = (input.position.xy - body_center_px) / unit;

    let corners = vec4<f32>(
        glass.corner_radii.top_left,
        glass.corner_radii.top_right,
        glass.corner_radii.bottom_right,
        glass.corner_radii.bottom_left,
    ) / unit;
    let field_corners = vec4<f32>(
        glass.field_radii.top_left,
        glass.field_radii.top_right,
        glass.field_radii.bottom_right,
        glass.field_radii.bottom_left,
    ) / unit;

    let dist = glass_shape(local, half_size, corners, glass);
    // Compute derivatives in uniform control flow before any early returns.
    let aa = max(fwidth(dist), 1e-4);

    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    let surface = glass.surface_color.rgb;
    let tint = glass.tint_color.rgb;
    let tint_alpha = glass.tint_color.a;
    let bevel = max(glass.metrics.w, 2.0);
    let band = glass.refraction_a.x;
    let refract = glass.refraction_a.y;
    let magnify = glass.refraction_a.z;
    let disp = glass.refraction_a.w;
    let blur_center = glass.refraction_b.x;
    let blur_edge = glass.refraction_b.y;
    let frost_cover = glass.refraction_b.z;
    let frost_blur = glass.refraction_b.w;
    let frost_mix = glass.refraction_c.x;
    let frost_edge = glass.refraction_c.y;
    let saturation = glass.refraction_c.z;
    let bend_curve = max(glass.refraction_c.w, 0.05);
    let edge_band = max(glass.refraction_d.x, 0.01);
    let edge_clear = glass.refraction_d.y;
    let strength = glass.refraction_d.z;
    let light_mix = glass.refraction_d.w;

    let u_rim = glass.lighting_a.x;
    let u_rim_width = max(glass.lighting_a.y, 0.05);
    let u_fresnel = glass.lighting_a.z;
    let u_inner = glass.lighting_a.w;
    let u_top_refl = glass.lighting_b.x;
    let u_top_base = glass.lighting_b.y;
    let u_caustic = glass.lighting_b.z;
    let line_width = glass.lighting_b.w;

    let shadow_amount = glass.shadow_params.x * strength;
    let shadow_soft = max(glass.shadow_params.y, 1.0);
    let shadow_offset = glass.shadow_params.z;
    let outline_width = glass.shadow_params.w;

    let textured = (glass.flags & FLAG_TEXTURED) != 0u;
    let shadow_flush = select(0.0, 1.0, (glass.flags & FLAG_SHADOW_FLUSH) != 0u);
    let has_outline = (glass.flags & FLAG_HAS_OUTLINE) != 0u && outline_width > 0.0;
    let mirror_enabled = (glass.flags & FLAG_MIRROR_ENABLED) != 0u;

    let ny = local.y / half_size.y;
    let nx = local.x / half_size.x;
    let ly = local.y;

    let mask = 1.0 - smoothstep(-aa, aa, dist);

    // Drop shadow fading smoothly inside the glass bounds margin. A fully covered
    // pixel shows only the glass, so the shadow's two shape evaluations are skipped.
    var sh = 0.0;
    if (mask < 1.0) {
        let v_fade = smoothstep(-0.1, 0.9, ny) * 0.92 + 0.08;
        let outside = mix(smoothstep(-4.0, 14.0, dist), 1.0, shadow_flush);
        let near_sh = 1.0 - smoothstep(-6.0, shadow_soft, glass_shape(local - vec2<f32>(0.0, shadow_offset), half_size, corners, glass));
        let far_sh = 1.0 - smoothstep(-10.0, shadow_soft * 1.5, glass_shape(local - vec2<f32>(0.0, shadow_offset * 1.6), half_size, corners, glass));
        let local_in_bounds = input.position.xy - glass.bounds.origin;
        let edge_margin = min(
            min(local_in_bounds.x, local_in_bounds.y),
            min(glass.bounds.size.x - local_in_bounds.x, glass.bounds.size.y - local_in_bounds.y),
        );
        sh = clamp((near_sh + far_sh) * shadow_amount * v_fade * outside, 0.0, 0.85) * smoothstep(0.0, 14.0, edge_margin);
    }
    var outside_col = vec4<f32>(0.0, 0.0, 0.0, 1.0 - dim_f(1.0 - sh));

    var glow_at = 0.0;
    if (glass.glow.w > 0.0) {
        let gd = (local - glass.glow.xy) / max(glass.glow.z, 1.0);
        glow_at = glass.glow.w * exp(-dot(gd, gd));
    }

    if (mask <= 0.0) {
        return outside_col * glass.opacity;
    }

    // Surface normal from bevel height field and outward perimeter normal.
    let eps = 1.25;
    // Past the bevel by more than one step, every height sample is exactly 1 (the
    // shape field changes by at most its distance, smooth unions included), so the
    // normal is +z and the three samples are skipped.
    var h = 1.0;
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    if (-dist < bevel + eps * 1.5) {
        h = bevel_height(local, bevel, half_size, corners, glass);
        let hx_val = bevel_height(local + vec2<f32>(eps, 0.0), bevel, half_size, corners, glass);
        let hy_val = bevel_height(local + vec2<f32>(0.0, eps), bevel, half_size, corners, glass);
        let grad = vec2<f32>(hx_val - h, hy_val - h) / eps;
        normal = normalize(vec3<f32>(-grad * 42.0, 1.0));
    }
    let depth = clamp(1.0 - h, 0.0, 1.0);
    let edge = 1.0 - smoothstep(0.0, bevel * edge_band, -dist);
    let dx = glass_shape(local + vec2<f32>(eps, 0.0), half_size, corners, glass) - dist;
    let dy = glass_shape(local + vec2<f32>(0.0, eps), half_size, corners, glass) - dist;
    let perimeter_gradient = vec2<f32>(dx, dy);
    let dir = perimeter_gradient / max(length(perimeter_gradient), 1e-4);

    // A tinted body thins its tint toward the rim, so the edge still refracts.
    let tinted = (glass.flags & FLAG_TINTED) != 0u;
    let tint_keep = select(1.0, 1.0 - edge * edge_clear, tinted);
    let blur_shift = log2(max(unit / 2.27, 1e-3));
    var glass_rgb = vec3<f32>(0.0);

    if (textured && glass.bend_mode == BEND_BEZEL && glass.bezel_params.x > 0.0) {
        let fd = glass_field(local, half_size, field_corners, glass);
        let fdx = glass_field(local + vec2<f32>(eps, 0.0), half_size, field_corners, glass) - fd;
        let fdy = glass_field(local + vec2<f32>(0.0, eps), half_size, field_corners, glass) - fd;
        let way = normalize(vec2<f32>(fdx, fdy) + vec2<f32>(1e-6));
        let x = clamp(-dist / glass.bezel_params.x, 0.0, 1.0);
        let pull = glass.bezel_params.y * (1.0 - sqrt(max((2.0 - x) * x, 0.0)));
        let zoom = clamp(glass.bezel_params.z, 0.25, 8.0);
        let base = local / zoom - way * pull;
        let spread = way * pull * (disp * 0.2);
        let split_active = dot(spread, spread) * unit * unit >= 0.04;
        if (frost_blur > 0.0) {
            if (split_active) {
                glass_rgb = vec3<f32>(
                    sample_frosted(base + spread * 0.7778, frost_blur, body_center_px, unit, surface, rect).r,
                    sample_frosted(base, frost_blur, body_center_px, unit, surface, rect).g,
                    sample_frosted(base - spread * 0.7778, frost_blur, body_center_px, unit, surface, rect).b,
                );
            } else {
                glass_rgb = sample_frosted(base, frost_blur, body_center_px, unit, surface, rect);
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
        if (saturation != 1.0) {
            glass_rgb = max(mix(vec3<f32>(dot(glass_rgb, LUMA)), glass_rgb, saturation), vec3<f32>(0.0));
        }
    } else if (textured && glass.bend_mode == BEND_RADIAL && (glass.dir_radial.z > 0.0 || glass.dir_radial.w > 0.0)) {
        let ratio = radial_ratio(dist, half_size, edge_band);
        let sharp_lod = max(blur_shift, 0.0);
        let rad = glass.dir_radial.zw;
        if (frost_blur > 0.0) {
            let sigma = frost_blur * mix(1.0, frost_edge, safe_pow(ratio, 1.3));
            let frost = sample_frosted_radial(
                local, dist, sigma, half_size, corners, edge_band, bend_curve, css_px, rad,
                body_center_px, unit, surface, glass,
            );
            if (frost_mix < 1.0) {
                let b = radial_bend(local, dist, half_size, edge_band, bend_curve, css_px, rad);
                let sharp = sample_bent(local, b, disp * 0.35, sharp_lod, body_center_px, unit, surface, rect);
                glass_rgb = mix(sharp, frost, frost_mix);
            } else {
                glass_rgb = frost;
            }
        } else {
            let b = radial_bend(local, dist, half_size, edge_band, bend_curve, css_px, rad);
            glass_rgb = sample_bent(local, b, disp * 0.35, sharp_lod, body_center_px, unit, surface, rect);
        }
        if (saturation != 1.0) {
            glass_rgb = max(mix(vec3<f32>(dot(glass_rgb, LUMA)), glass_rgb, saturation), vec3<f32>(0.0));
        }
    } else if (textured) {
        var bend_edge = edge;
        var bend_dir = dir;
        if (band > 0.0) {
            let fd = glass_field(local, half_size, field_corners, glass);
            let fdx = glass_field(local + vec2<f32>(eps, 0.0), half_size, field_corners, glass) - fd;
            let fdy = glass_field(local + vec2<f32>(0.0, eps), half_size, field_corners, glass) - fd;
            bend_dir = normalize(vec2<f32>(fdx, fdy) + vec2<f32>(1e-6));
            bend_edge = 1.0 - smoothstep(0.0, band, -fd);
        }
        let magnified = local / max(magnify * h + 1.0, 0.25);
        let bend = -bend_dir * refract * safe_pow(bend_edge, bend_curve);
        let split = disp * 0.35;
        let lod = max(mix(blur_center, blur_edge, safe_pow(bend_edge, 1.3)) + blur_shift, 0.0);
        if (frost_blur > 0.0) {
            let sigma = frost_blur * mix(1.0, frost_edge, safe_pow(bend_edge, 1.3));
            let frost = sample_frosted(magnified + bend, sigma, body_center_px, unit, surface, rect);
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
        if (saturation != 1.0) {
            glass_rgb = max(mix(vec3<f32>(dot(glass_rgb, LUMA)), glass_rgb, saturation), vec3<f32>(0.0));
        }
        if (tint_alpha > 0.0) {
            glass_rgb = mix(glass_rgb, tint, tint_alpha * tint_keep);
        }
    } else {
        glass_rgb = mix(surface, tint, 1.0 - edge * edge_clear);
    }

    // Top reflection shading.
    let top = ((1.0 - smoothstep(-0.05, 0.75, ny)) * (1.0 - nx * 0.12) * u_top_refl * 0.6 + u_top_base);
    let top_dim = dim_v3(vec3<f32>(1.0) - vec3<f32>(1.0, 1.0, 0.72) * top);
    glass_rgb *= top_dim;

    // Frosted resting state (used by Slider/Switch knobs at rest).
    if (textured && frost_cover > 0.0) {
        glass_rgb = mix(glass_rgb, tint, frost_cover * tint_keep);
    }

    // Inner shading inside the rim.
    let up = clamp(-dir.y, 0.0, 1.0);
    let right = clamp(dir.x, 0.0, 1.0);
    let left = clamp(-dir.x, 0.0, 1.0);
    let down = clamp(dir.y, 0.0, 1.0);
    let inner_band = smoothstep(bevel * -0.19, bevel * -0.024, dist);
    glass_rgb *= dim_f(1.0 - inner_band * (up + left * 0.6 + right * 0.3 + down * 0.15) * u_inner * 2.2);
    let deep_band = smoothstep(bevel * -0.73, bevel * -0.13, dist);
    glass_rgb *= dim_f(1.0 - deep_band * left * u_inner * 2.0);
    let hx = (dist + bevel * 0.45) / (bevel * 0.26);
    let ring = exp(-hx * hx);
    glass_rgb *= dim_f(1.0 - ring * (right * 0.9 + up * 0.5 + left * 0.4 + down * 0.3) * u_inner * 1.5);

    // Rim light + Fresnel leaning toward cursor direction.
    let fresnel = safe_pow(clamp(1.0 - normal.z, 0.0, 1.0), 6.0);
    let rim_w = max(glass.metrics.y * 1.1, 1.0) * u_rim_width;
    let rim_line = 1.0 - smoothstep(0.0, rim_w * 1.6, abs(dist + rim_w * 1.8));
    let fall = exp(-(ly / 30.0) * (ly / 30.0));
    let studio = right * right * fall * 0.9 + down * down * 0.2 + left * left * 0.55;
    let light_cos = dot(dir, glass.dir_radial.xy);
    let facing = clamp(light_cos, 0.0, 1.0);
    let away = clamp(-light_cos, 0.0, 1.0);
    let aimed = facing * facing * 0.9 + away * away * 0.55;
    let lean = light_mix * 0.4;
    let rim_dir = mix(studio, aimed, lean);
    let front = mix(right, facing, lean);
    let back = mix(left, away, lean);

    // Surrounding mirror reflection from the live scene framebuffer.
    var rim_col = vec3<f32>(1.0);
    // Deep inside, the mirror band is empty and the rim and Fresnel terms that scale
    // rim_col are zero, so nothing below would change the pixel.
    let mirror_silent = rim_line == 0.0 && fresnel == 0.0 &&
        -dist >= max(glass.mirror_params.z, 1e-3);
    if (mirror_enabled && (glass.mirror_params.x + glass.mirror_params.y) > 0.0 && !mirror_silent) {
        let mirror_depth = max(glass.mirror_params.z, 1e-3);
        let mirror_reach = max(glass.mirror_params.w, 1e-3);
        let into = clamp(-dist / mirror_depth, 0.0, 1.0);
        let look = mirror_reach * (1.0 - into);
        let rim_at = local - dir * dist;
        let across = vec2<f32>(-dir.y, dir.x) * mirror_reach * 0.7;
        let mirrors = into < 1.0;
        let inside = min(half_size.x, half_size.y);
        let seen_w = array<f32, 3>(0.25, 0.35, 0.40);
        var seen = vec3<f32>(0.0);
        var under = select(surface, vec3<f32>(0.0), mirrors);
        for (var i: i32 = 0; i < 3; i = i + 1) {
            let ahead = look * (0.4 + 0.3 * f32(i));
            let at = rim_at + dir * ahead;
            seen += (
                sample_around(at, mirror_reach, body_center_px, unit, surface, rect) * 0.4 +
                sample_around(at + across, mirror_reach, body_center_px, unit, surface, rect) * 0.3 +
                sample_around(at - across, mirror_reach, body_center_px, unit, surface, rect) * 0.3
            ) * seen_w[i];
            if (mirrors) {
                let below = rim_at - dir * min(ahead, inside);
                under += (
                    sample_around(below, mirror_reach, body_center_px, unit, surface, rect) * 0.4 +
                    sample_around(below + across, mirror_reach, body_center_px, unit, surface, rect) * 0.3 +
                    sample_around(below - across, mirror_reach, body_center_px, unit, surface, rect) * 0.3
                ) * seen_w[i];
            }
        }
        let lies = abs(under - surface);
        under = mix(surface, under, smoothstep(0.08, 0.24, max(max(lies.r, lies.g), lies.b)));

        let seen_max = max(max(seen.r, seen.g), seen.b);
        let bounce_tint = select(0.0, 1.0 - frost_cover, textured);
        let bounce = mix(vec3<f32>(1.0), seen / max(seen_max, 1e-3), smoothstep(0.08, 0.5, seen_max) * bounce_tint);
        rim_col = mix(vec3<f32>(1.0), bounce, down * 0.6);
        rim_col = mix(rim_col, bounce * 0.6, back * 0.85);

        let differs = (seen - under) * 1.8;
        let much_raw = max(max(abs(differs.r), abs(differs.g)), abs(differs.b));
        let hue = differs / max(much_raw, 1e-4);
        let much = min(much_raw, 1.0);
        let band_m = (1.0 - into) * glass.mirror_params.y * smoothstep(0.0, rim_w * 1.8, -dist);
        let mirror = min(max(rim_line * glass.mirror_params.x, band_m), 1.0) * much;
        glass_rgb *= vec3<f32>(1.0) - max(-hue, vec3<f32>(0.0)) * mirror * 0.65;
        glass_rgb += max(clamp(under + hue, vec3<f32>(0.0), vec3<f32>(1.0)) - glass_rgb, vec3<f32>(0.0)) * mirror;
    }

    glass_rgb += rim_col * (rim_line * rim_dir * u_rim + fresnel * front * u_fresnel * step(0.001, u_rim));

    // Press glow: lifts luminance smoothly inside the pressed area.
    if (glow_at > 0.0) {
        let glass_l = max(dot(glass_rgb, LUMA), 1e-4);
        glass_rgb *= pow(glass_l, 1.0 / (1.0 + glow_at)) / glass_l;
    }

    // Pointer highlight under press.
    if (glass.pointer_light.w > 0.0) {
        let white = glass.pointer_light.w * max(1.0 - length(local - glass.pointer_light.xy) / max(glass.pointer_light.z, 1e-3), 0.0);
        if (white > 0.0) {
            glass_rgb = mix(glass_rgb, vec3<f32>(1.0), min(white, 1.0));
        }
    }

    // Warm bottom caustic.
    glass_rgb += vec3<f32>(1.0, 0.92, 0.86) * smoothstep(0.72, 0.98, depth) * down * u_caustic;

    // Inner border line and optional outer hairline.
    let line_alpha = step(1e-4, line_width) * glass.border_color.a;
    if (line_alpha > 0.0) {
        glass_rgb = mix(glass_rgb, glass.border_color.rgb, smoothstep(-line_width - aa, -line_width + aa, dist) * line_alpha);
    }
    if (has_outline) {
        glass_rgb = mix(
            glass_rgb,
            glass.outline_color.rgb,
            smoothstep(-outline_width - aa, -outline_width + aa, dist) * glass.outline_color.a,
        );
    }

    // Bezel directional rim shine.
    let bezel_shine = glass.bezel_params.w;
    if (bezel_shine > 0.0) {
        let to_light = abs(dir.x + dir.y);
        let along = max(-dist, 0.0) / (1.22 * css_px * sqrt(max(1.0, to_light)));
        if (along < 1.0) {
            glass_rgb = mix(
                glass_rgb,
                vec3<f32>(1.0),
                bezel_shine * safe_pow(min(1.0, to_light), 1.5) * (1.0 - safe_pow(along, 1.5)),
            );
        }
    }

    return mix(outside_col, vec4<f32>(clamp(glass_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0), mask) * glass.opacity;
}
