// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, Edges, Hsla, Pixels,
    Point, Radians, ScaledPixels, Size, bounds_tree::BoundsTree, point,
};
use std::{
    fmt::Debug,
    iter::Peekable,
    ops::{Add, Range, Sub},
    slice,
};

#[allow(non_camel_case_types, unused)]
#[expect(missing_docs)]
pub type PathVertex_ScaledPixels = PathVertex<ScaledPixels>;

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree<ScaledPixels>,
    layer_stack: Vec<DrawOrder>,
    next_liquid_glass_group_id: u32,
    liquid_glass_group_stack: Vec<(u32, bool)>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<Path<ScaledPixels>>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub liquid_glass: Vec<LiquidGlass>,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.next_liquid_glass_group_id = 0;
        self.liquid_glass_group_stack.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.liquid_glass.clear();
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self, bounds: Bounds<ScaledPixels>) {
        let order = self.primitive_bounds.insert(bounds);
        self.layer_stack.push(order);
        self.paint_operations
            .push(PaintOperation::StartLayer(bounds));
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    /// Starts an explicit Liquid Glass backdrop snapshot group covering `bounds`.
    ///
    /// Inserts an order barrier so primitives painted before this call sort strictly ahead
    /// of glass lenses inside the group, letting descendant lenses share one snapshot.
    pub fn push_liquid_glass_group(&mut self, bounds: Bounds<ScaledPixels>) -> u32 {
        if !bounds.is_empty() {
            self.primitive_bounds.insert(bounds);
        }
        self.next_liquid_glass_group_id = self.next_liquid_glass_group_id.wrapping_add(1).max(1);
        let group_id = self.next_liquid_glass_group_id;
        self.liquid_glass_group_stack.push((group_id, false));
        self.paint_operations
            .push(PaintOperation::StartLiquidGlassGroup(bounds));
        group_id
    }

    /// Ends the innermost explicit Liquid Glass backdrop snapshot group.
    pub fn pop_liquid_glass_group(&mut self, bounds: Bounds<ScaledPixels>) {
        let popped = self.liquid_glass_group_stack.pop();
        if popped.is_some_and(|(_, had_glass)| had_glass) && !bounds.is_empty() {
            self.primitive_bounds.insert(bounds);
        }
        self.paint_operations
            .push(PaintOperation::EndLiquidGlassGroup(bounds));
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        let mut primitive = primitive.into();
        let clipped_bounds = primitive
            .bounds()
            .intersect(&primitive.content_mask().bounds);

        if clipped_bounds.is_empty() {
            return;
        }

        let order = self
            .layer_stack
            .last()
            .copied()
            .unwrap_or_else(|| self.primitive_bounds.insert(clipped_bounds));
        match &mut primitive {
            Primitive::Shadow(shadow) => {
                shadow.order = order;
                self.shadows.push(*shadow);
            }
            Primitive::Quad(quad) => {
                quad.order = order;
                self.quads.push(*quad);
            }
            Primitive::Path(path) => {
                path.order = order;
                path.id = PathId(self.paths.len());
                self.paths.push(path.clone());
            }
            Primitive::Underline(underline) => {
                underline.order = order;
                self.underlines.push(*underline);
            }
            Primitive::MonochromeSprite(sprite) => {
                sprite.order = order;
                self.monochrome_sprites.push(*sprite);
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.order = order;
                self.subpixel_sprites.push(*sprite);
            }
            Primitive::PolychromeSprite(sprite) => {
                sprite.order = order;
                self.polychrome_sprites.push(*sprite);
            }
            Primitive::Surface(surface) => {
                surface.order = order;
                self.surfaces.push(surface.clone());
            }
            Primitive::LiquidGlass(glass) => {
                glass.order = order;
                let mut pushed = *glass;
                if pushed.backdrop_group == 0
                    && let Some((group_id, had_glass)) = self.liquid_glass_group_stack.last_mut()
                {
                    pushed.backdrop_group = *group_id;
                    *had_glass = true;
                }
                self.liquid_glass.push(pushed);
            }
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        for operation in &prev_scene.paint_operations[range] {
            match operation {
                PaintOperation::Primitive(primitive) => self.insert_primitive(primitive.clone()),
                PaintOperation::StartLayer(bounds) => self.push_layer(*bounds),
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::StartLiquidGlassGroup(bounds) => {
                    self.push_liquid_glass_group(*bounds);
                }
                PaintOperation::EndLiquidGlassGroup(bounds) => {
                    self.pop_liquid_glass_group(*bounds);
                }
            }
        }
    }

    pub fn finish(&mut self) {
        self.shadows.sort_by_key(|shadow| shadow.order);
        self.quads.sort_by_key(|quad| quad.order);
        self.paths.sort_by_key(|path| path.order);
        self.underlines.sort_by_key(|underline| underline.order);
        self.monochrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.tile_id));
        self.subpixel_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.tile_id));
        self.polychrome_sprites
            .sort_by_key(|sprite| (sprite.order, sprite.tile.tile_id));
        self.surfaces.sort_by_key(|surface| surface.order);
        self.liquid_glass
            .sort_by_key(|glass| (glass.order, glass.backdrop_group));
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            liquid_glass_start: 0,
            liquid_glass_iter: self.liquid_glass.iter().peekable(),
        }
    }

    /// Replaces `instances` with [`Scene::liquid_glass`], `backdrop_rect` filled in for
    /// every batch. Renderers pass the same buffer every frame, so it is not reallocated.
    ///
    /// A renderer copies only that rect of the frame into its backdrop texture before a
    /// [`PrimitiveBatch::LiquidGlass`], instead of the whole frame. All lenses in one batch
    /// share the union of their sample bounds, clamped to the viewport.
    pub fn fill_liquid_glass_instances(
        &self,
        viewport_width: u32,
        viewport_height: u32,
        instances: &mut Vec<LiquidGlass>,
    ) {
        let mut groups = Vec::new();
        self.plan_liquid_glass_batches(viewport_width, viewport_height, instances, &mut groups);
    }

    /// Groups consecutive/non-overlapping [`PrimitiveBatch::LiquidGlass`] batches into shared
    /// backdrop snapshots and computes each group's minimal mip chain depth.
    ///
    /// Any glass batch whose `backdrop_sample_bounds` does not intersect primitives painted
    /// after the current snapshot reuses that snapshot without breaking the main render pass.
    pub fn plan_liquid_glass_batches(
        &self,
        viewport_width: u32,
        viewport_height: u32,
        instances: &mut Vec<LiquidGlass>,
        groups: &mut Vec<LiquidGlassBackdropGroup>,
    ) {
        instances.clear();
        groups.clear();
        instances.extend_from_slice(&self.liquid_glass);
        if instances.is_empty() {
            return;
        }
        let viewport = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            Size::new(
                ScaledPixels(viewport_width as f32),
                ScaledPixels(viewport_height as f32),
            ),
        );

        let mut glass_dirty_rects: Vec<Bounds<ScaledPixels>> = Vec::new();
        // Same draws as `glass_dirty_rects` + `non_glass_occluders`, but a lens contributes
        // only its body. An explicit group ignores what its siblings' samples could reach; it
        // splits only where something already drawn after the snapshot sits under a lens body,
        // such as a control nested on a card. Shadow margins of adjacent siblings never split it.
        let mut glass_covered_rects: Vec<Bounds<ScaledPixels>> = Vec::new();
        let mut non_glass_occluders: Vec<(Bounds<ScaledPixels>, PrimitiveBatch)> = Vec::new();
        let mut active_explicit_group: u32 = 0;
        let mut group_regions: Vec<Bounds<ScaledPixels>> = Vec::new();
        let mut assignments: Vec<(Range<usize>, usize)> = Vec::new();

        for batch in self.batches() {
            match batch {
                PrimitiveBatch::LiquidGlass(range) => {
                    let batch_backdrop_group = instances[range.start].backdrop_group;
                    let batch_sample_bounds = instances[range.clone()]
                        .iter()
                        .map(LiquidGlass::backdrop_sample_bounds)
                        .reduce(|a, b| a.union(&b))
                        .unwrap_or_default()
                        .intersect(&viewport);
                    let batch_mips = instances[range.clone()]
                        .iter()
                        .map(LiquidGlass::max_needed_mip_levels)
                        .max()
                        .unwrap_or(1);

                    let reuse_idx = if batch_backdrop_group != 0 {
                        let batch_bodies = instances[range.clone()]
                            .iter()
                            .map(|glass| glass.body_bounds.intersect(&glass.content_mask.bounds))
                            .filter(|body| !body.is_empty())
                            .collect::<Vec<_>>();
                        groups.len().checked_sub(1).filter(|_| {
                            active_explicit_group == batch_backdrop_group
                                && !glass_covered_rects.iter().any(|covered| {
                                    batch_bodies.iter().any(|body| covered.intersects(body))
                                })
                                && !non_glass_occluders.iter().any(|(union, occluder)| {
                                    batch_bodies.iter().any(|body| {
                                        union.intersects(body)
                                            && self.batch_intersects_rect(occluder, body)
                                    })
                                })
                        })
                    } else {
                        groups.len().checked_sub(1).filter(|_| {
                            !glass_dirty_rects
                                .iter()
                                .any(|dirty| dirty.intersects(&batch_sample_bounds))
                                && !non_glass_occluders.iter().any(|(union, occluder)| {
                                    union.intersects(&batch_sample_bounds)
                                        && self.batch_intersects_rect(occluder, &batch_sample_bounds)
                                })
                        })
                    };

                    let group_idx = if let Some(idx) = reuse_idx {
                        if batch_backdrop_group == 0 {
                            active_explicit_group = 0;
                        }
                        group_regions[idx] = group_regions[idx].union(&batch_sample_bounds);
                        groups[idx].mip_count = groups[idx].mip_count.max(batch_mips);
                        idx
                    } else {
                        let idx = groups.len();
                        groups.push(LiquidGlassBackdropGroup {
                            first_instance: range.start as u32,
                            rect: [0.0; 4],
                            mip_count: batch_mips,
                        });
                        group_regions.push(batch_sample_bounds);
                        glass_dirty_rects.clear();
                        glass_covered_rects.clear();
                        non_glass_occluders.clear();
                        active_explicit_group = batch_backdrop_group;
                        idx
                    };

                    assignments.push((range.clone(), group_idx));
                    for glass in &instances[range] {
                        let clipped = glass.bounds.intersect(&glass.content_mask.bounds);
                        if !clipped.is_empty() {
                            glass_dirty_rects.push(clipped);
                        }
                        let body = glass.body_bounds.intersect(&glass.content_mask.bounds);
                        if !body.is_empty() {
                            glass_covered_rects.push(body);
                        }
                    }
                }
                other if !groups.is_empty() => {
                    if let Some(union) = self.batch_clipped_union(&other).filter(|b| !b.is_empty()) {
                        non_glass_occluders.push((union, other));
                    }
                }
                _ => {}
            }
        }

        for (group, region) in groups.iter_mut().zip(group_regions.iter()) {
            if region.is_empty() {
                group.rect = [0.0; 4];
                continue;
            }
            let align = (1u32 << (group.mip_count.clamp(1, 7) - 1)) as f32;
            let x0 = ((region.origin.x.0.floor().max(0.0) / align).floor() * align).max(0.0);
            let y0 = ((region.origin.y.0.floor().max(0.0) / align).floor() * align).max(0.0);
            // Rounding in origin + size can land just past the viewport edge.
            let x1 = (region.origin.x.0 + region.size.width.0)
                .ceil()
                .min(viewport_width as f32);
            let y1 = (region.origin.y.0 + region.size.height.0)
                .ceil()
                .min(viewport_height as f32);
            group.rect = [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)];
        }

        for (range, group_idx) in assignments {
            let rect = groups[group_idx].rect;
            for glass in &mut instances[range] {
                glass.backdrop_rect = rect;
            }
        }
    }

    fn batch_clipped_union(&self, batch: &PrimitiveBatch) -> Option<Bounds<ScaledPixels>> {
        let union_of = |iter: &mut dyn Iterator<Item = Bounds<ScaledPixels>>| {
            iter.filter(|b| !b.is_empty()).reduce(|a, b| a.union(&b))
        };
        match batch {
            PrimitiveBatch::Shadows(r) => union_of(
                &mut self.shadows[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Quads(r) => union_of(
                &mut self.quads[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Paths(r) => union_of(
                &mut self.paths[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Underlines(r) => union_of(
                &mut self.underlines[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::MonochromeSprites { range: r, .. } => union_of(
                &mut self.monochrome_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::SubpixelSprites { range: r, .. } => union_of(
                &mut self.subpixel_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::PolychromeSprites { range: r, .. } => union_of(
                &mut self.polychrome_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Surfaces(r) => union_of(
                &mut self.surfaces[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::LiquidGlass(_) => None,
        }
    }

    fn batch_intersects_rect(
        &self,
        batch: &PrimitiveBatch,
        target: &Bounds<ScaledPixels>,
    ) -> bool {
        let any_hits = |iter: &mut dyn Iterator<Item = Bounds<ScaledPixels>>| {
            for clipped in iter {
                if !clipped.is_empty() && clipped.intersects(target) {
                    return true;
                }
            }
            false
        };
        match batch {
            PrimitiveBatch::Shadows(r) => any_hits(
                &mut self.shadows[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Quads(r) => any_hits(
                &mut self.quads[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Paths(r) => any_hits(
                &mut self.paths[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Underlines(r) => any_hits(
                &mut self.underlines[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::MonochromeSprites { range: r, .. } => any_hits(
                &mut self.monochrome_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::SubpixelSprites { range: r, .. } => any_hits(
                &mut self.subpixel_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::PolychromeSprites { range: r, .. } => any_hits(
                &mut self.polychrome_sprites[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::Surfaces(r) => any_hits(
                &mut self.surfaces[r.clone()]
                    .iter()
                    .map(|p| p.bounds.intersect(&p.content_mask.bounds)),
            ),
            PrimitiveBatch::LiquidGlass(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    LiquidGlass,
}

pub(crate) enum PaintOperation {
    Primitive(Primitive),
    StartLayer(Bounds<ScaledPixels>),
    EndLayer,
    StartLiquidGlassGroup(Bounds<ScaledPixels>),
    EndLiquidGlassGroup(Bounds<ScaledPixels>),
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(Path<ScaledPixels>),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    LiquidGlass(LiquidGlass),
}

#[expect(missing_docs)]
impl Primitive {
    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::LiquidGlass(glass) => &glass.bounds,
        }
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::LiquidGlass(glass) => &glass.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, Path<ScaledPixels>>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    liquid_glass_start: usize,
    liquid_glass_iter: Peekable<slice::Iter<'a, LiquidGlass>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (self.paths_iter.peek().map(|q| q.order), PrimitiveKind::Path),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.liquid_glass_iter.peek().map(|g| g.order),
                PrimitiveKind::LiquidGlass,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::LiquidGlass => {
                let first = self.liquid_glass_iter.peek().unwrap();
                let batch_order = first.order;
                let batch_group = first.backdrop_group;
                let glass_start = self.liquid_glass_start;
                let mut glass_end = glass_start + 1;
                self.liquid_glass_iter.next();
                while self
                    .liquid_glass_iter
                    .next_if(|glass| {
                        glass.order == batch_order
                            && glass.backdrop_group == batch_group
                            && (glass.order, batch_kind) < max_order_and_kind
                    })
                    .is_some()
                {
                    glass_end += 1;
                }
                self.liquid_glass_start = glass_end;
                Some(PrimitiveBatch::LiquidGlass(glass_start..glass_end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    LiquidGlass(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::LiquidGlass(range) => format!("liquid glass ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: Corners<ScaledPixels>,
    /// 0 = drop shadow (rendered outside the element), 1 = inset shadow (rendered inside).
    pub inset: u32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(mut self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub tile: AtlasTile,
    pub transformation: TransformationMatrix,
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub tile: AtlasTile,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub nearest_neighbor: PaddedBool32,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub tile: AtlasTile,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(target_os = "macos")]
    pub image_buffer: core_video::pixel_buffer::CVPixelBuffer,
    /// Type-erased GPU texture (`Arc<wgpu::Texture>`). Ported from gpui-ce
    /// ([#39](https://github.com/gpui-ce/gpui-ce/commit/6d043b22e477)).
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub texture: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub texture_size: Size<crate::DevicePixels>,
}

impl std::fmt::Debug for PaintSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("PaintSurface");
        debug
            .field("order", &self.order)
            .field("bounds", &self.bounds)
            .field("content_mask", &self.content_mask);
        #[cfg(target_os = "macos")]
        debug.field("image_buffer", &self.image_buffer);
        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        debug.field("texture_size", &self.texture_size);
        debug.finish_non_exhaustive()
    }
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs)]
pub struct PathId(pub usize);

/// A line made up of a series of vertices and control points.
#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct Path<P: Clone + Debug + Default + PartialEq> {
    pub id: PathId,
    pub order: DrawOrder,
    pub bounds: Bounds<P>,
    pub content_mask: ContentMask<P>,
    pub vertices: Vec<PathVertex<P>>,
    pub color: Background,
    start: Point<P>,
    current: Point<P>,
    contour_count: usize,
}

impl Path<Pixels> {
    /// Create a new path with the given starting point.
    pub fn new(start: Point<Pixels>) -> Self {
        Self {
            id: PathId(0),
            order: DrawOrder::default(),
            vertices: Vec::new(),
            start,
            current: start,
            bounds: Bounds {
                origin: start,
                size: Default::default(),
            },
            content_mask: Default::default(),
            color: Default::default(),
            contour_count: 0,
        }
    }

    /// Scale this path by the given factor.
    pub fn scale(&self, factor: f32) -> Path<ScaledPixels> {
        Path {
            id: self.id,
            order: self.order,
            bounds: self.bounds.scale(factor),
            content_mask: self.content_mask.scale(factor),
            vertices: self
                .vertices
                .iter()
                .map(|vertex| vertex.scale(factor))
                .collect(),
            start: self.start.map(|start| start.scale(factor)),
            current: self.current.scale(factor),
            contour_count: self.contour_count,
            color: self.color,
        }
    }

    /// Move the start, current point to the given point.
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        self.start = to;
        self.current = to;
    }

    /// Draw a straight line from the current point to the given point.
    pub fn line_to(&mut self, to: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }
        self.current = to;
    }

    /// Draw a curve from the current point to the given point, using the given control point.
    pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) {
        self.contour_count += 1;
        if self.contour_count > 1 {
            self.push_triangle(
                (self.start, self.current, to),
                (point(0., 1.), point(0., 1.), point(0., 1.)),
            );
        }

        self.push_triangle(
            (self.current, ctrl, to),
            (point(0., 0.), point(0.5, 0.), point(1., 1.)),
        );
        self.current = to;
    }

    /// Push a triangle to the Path.
    pub fn push_triangle(
        &mut self,
        xy: (Point<Pixels>, Point<Pixels>, Point<Pixels>),
        st: (Point<f32>, Point<f32>, Point<f32>),
    ) {
        self.bounds = self
            .bounds
            .union(&Bounds {
                origin: xy.0,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.1,
                size: Default::default(),
            })
            .union(&Bounds {
                origin: xy.2,
                size: Default::default(),
            });

        self.vertices.push(PathVertex {
            xy_position: xy.0,
            st_position: st.0,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.1,
            st_position: st.1,
            content_mask: Default::default(),
        });
        self.vertices.push(PathVertex {
            xy_position: xy.2,
            st_position: st.2,
            content_mask: Default::default(),
        });
    }
}

impl<T> Path<T>
where
    T: Clone + Debug + Default + PartialEq + PartialOrd + Add<T, Output = T> + Sub<Output = T>,
{
    #[allow(unused)]
    #[expect(missing_docs)]
    pub fn clipped_bounds(&self) -> Bounds<T> {
        self.bounds.intersect(&self.content_mask.bounds)
    }
}

impl From<Path<ScaledPixels>> for Primitive {
    fn from(path: Path<ScaledPixels>) -> Self {
        Primitive::Path(path)
    }
}

#[derive(Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathVertex<P: Clone + Debug + Default + PartialEq> {
    pub xy_position: Point<P>,
    pub st_position: Point<f32>,
    pub content_mask: ContentMask<P>,
}

#[expect(missing_docs)]
impl PathVertex<Pixels> {
    pub fn scale(&self, factor: f32) -> PathVertex<ScaledPixels> {
        PathVertex {
            xy_position: self.xy_position.scale(factor),
            st_position: self.st_position,
            content_mask: self.content_mask.scale(factor),
        }
    }
}

/// Refraction profile used by a [`LiquidGlass`] lens.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum LiquidGlassBendMode {
    /// Refraction concentrated along the beveled rim.
    #[default]
    Edge = 0,
    /// Radial lens pull toward the center (used by frosted cards and dialogs).
    Radial = 1,
    /// Rounded bezel refraction profile.
    Bezel = 2,
    /// Full-field inward gather & expanding crest/trough arrival ripple.
    Gather = 3,
    /// Full-field organic undulating wave crest with chromatic halo & shimmer particles.
    Wave = 4,
}

/// Bitmask flags controlling optical behavior on [`LiquidGlass`].
pub struct LiquidGlassFlags;

impl LiquidGlassFlags {
    /// Sample and refract the backdrop texture. When clear, the body is an opaque
    /// `surface_color` to `tint_color` gradient.
    pub const TEXTURED: u32 = 1 << 0;
    /// Start the drop shadow flush at the glass perimeter rather than offset outward.
    pub const SHADOW_FLUSH: u32 = 1 << 1;
    /// Lean the rim highlight toward the pointer light direction.
    pub const CURSOR_LIGHT: u32 = 1 << 2;
    /// Render an outer flat hairline stroke around the glass body.
    pub const HAS_OUTLINE: u32 = 1 << 3;
    /// Sample surrounding backdrop pixels for colored rim reflections.
    pub const MIRROR_ENABLED: u32 = 1 << 4;
    /// Thin the tint and frost toward the rim by `edge_clear`, so a tinted body
    /// keeps a clear refracting edge.
    pub const TINTED: u32 = 1 << 5;
    /// Bit offset for the 4 per-slot flags (`bits 6..=9`) marking `near_box[slot]`
    /// as a separate sibling lens (rather than an owned droplet).
    pub const NEAR_SIBLING_SHIFT: u32 = 6;

    /// Returns the per-slot flag bit marking `near_box[slot]` as a sibling lens.
    pub const fn near_sibling(slot: u32) -> u32 {
        1 << (Self::NEAR_SIBLING_SHIFT + slot)
    }
}

/// WGSL source for [`LiquidGlass`], shared by every renderer. `gpui_wgpu` runs it
/// as is and `gpui_apple` translates it to MSL at build time.
pub const LIQUID_GLASS_WGSL: &str = include_str!("liquid_glass.wgsl");

/// GPU-accelerated Liquid Glass primitive with SDF bevel refraction, chromatic dispersion,
/// mipmapped frost blur, Fresnel rim lighting, and neighbor cohesion.
///
/// All scalar groups use explicit 16-byte `#[repr(C, align(16))]` layout so the slice can be
/// uploaded directly to a WGSL storage buffer without padding discrepancies.
#[derive(Debug, Copy, Clone, PartialEq)]
#[repr(C, align(16))]
pub struct LiquidGlass {
    /// Draw order assigned by `Scene::insert_primitive`.
    pub order: DrawOrder,
    /// Refraction mode (`0` = Edge, `1` = Radial, `2` = Bezel).
    pub bend_mode: u32,
    /// Optical feature flags from [`LiquidGlassFlags`].
    pub flags: u32,
    /// Number of valid neighbor entries in `near_box` and `near_shape` (`0..=4`).
    pub near_count: u32,
    /// Full paint bounds in scaled device pixels (expanded for drop shadow and swell).
    pub bounds: Bounds<ScaledPixels>,
    /// Active scissor clip rect in scaled device pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Glass body bounds in scaled device pixels.
    pub body_bounds: Bounds<ScaledPixels>,
    /// Body corner radii (top_left, top_right, bottom_right, bottom_left) in scaled device pixels.
    pub corner_radii: Corners<ScaledPixels>,
    /// Smoothed field corner radii used for continuous edge normals.
    pub field_radii: Corners<ScaledPixels>,
    /// Underlying page surface sRGB RGBA color.
    pub surface_color: [f32; 4],
    /// Glass tint sRGB RGB color plus tint strength in alpha.
    pub tint_color: [f32; 4],
    /// Inner rim line sRGB RGB color plus alpha.
    pub border_color: [f32; 4],
    /// Outer hairline sRGB RGB color plus alpha.
    pub outline_color: [f32; 4],
    /// `[unit, device_px, css_px, bevel]` in design units (`120.0` nominal height).
    pub metrics: [f32; 4],
    /// `[band, refract, magnify, dispersion]`.
    pub refraction_a: [f32; 4],
    /// `[blur_center, blur_edge, frost, frost_blur]`.
    pub refraction_b: [f32; 4],
    /// `[frost_mix, frost_edge, saturation, bend_curve]`.
    pub refraction_c: [f32; 4],
    /// `[edge_band, edge_clear, strength, light_mix]`.
    pub refraction_d: [f32; 4],
    /// `[rim, rim_width, fresnel, inner_shading]`.
    pub lighting_a: [f32; 4],
    /// `[top_refl, top_base, caustic, border_width]`.
    pub lighting_b: [f32; 4],
    /// `[shadow_opacity, shadow_softness, shadow_offset, outline_width]`.
    pub shadow_params: [f32; 4],
    /// `[bezel_depth, bezel_bend, bezel_zoom, bezel_shine]`.
    pub bezel_params: [f32; 4],
    /// `[light_dir_x, light_dir_y, radial_x, radial_y]`.
    pub dir_radial: [f32; 4],
    /// `[mirror_line, mirror_band, mirror_depth, mirror_reach]` in design units (`0` disables).
    pub mirror_params: [f32; 4],
    /// Press glow `[local_x, local_y, radius, amount]` in design units.
    pub glow: [f32; 4],
    /// Pointer highlight `[local_x, local_y, radius, amount]` in design units.
    pub pointer_light: [f32; 4],
    /// Up to 4 neighbor boxes `[rel_cx, rel_cy, hx, hy]` in design units relative to body center.
    pub near_box: [[f32; 4]; 4],
    /// Up to 4 neighbor shapes `[radius, field_radius, bridge_softness, bevel]` in design units.
    pub near_shape: [[f32; 4]; 4],
    /// `[x, y, width, height]` of the frame region the renderer copied into the backdrop
    /// texture, in device pixels. Written by [`Scene::fill_liquid_glass_instances`].
    pub backdrop_rect: [f32; 4],
    /// Opacity applied to the whole lens, including its shadow.
    pub opacity: f32,
    /// Explicit backdrop snapshot group ID (`0` = automatic dependency detection; non-zero =
    /// lenses with the same ID share one backdrop snapshot and do not see each other,
    /// unless a lens body covers something drawn after that snapshot).
    pub backdrop_group: u32,
    /// Keeps the struct a multiple of 16 bytes without implicit padding.
    pub _padding: [u32; 2],
}

impl LiquidGlass {
    /// Edge-concentrated refraction mode (`0`).
    pub const BEND_EDGE: u32 = LiquidGlassBendMode::Edge as u32;
    /// Radial lens refraction mode (`1`).
    pub const BEND_RADIAL: u32 = LiquidGlassBendMode::Radial as u32;
    /// Rounded bezel refraction mode (`2`).
    pub const BEND_BEZEL: u32 = LiquidGlassBendMode::Bezel as u32;
    /// Gather-inward pull + expanding crest/trough ripple (`3`).
    pub const BEND_GATHER: u32 = LiquidGlassBendMode::Gather as u32;
    /// Organic undulating sweep wave crest + particle halo (`4`).
    pub const BEND_WAVE: u32 = LiquidGlassBendMode::Wave as u32;

    /// Sample and refract the backdrop texture (`clear` material).
    pub const FLAG_TEXTURED: u32 = LiquidGlassFlags::TEXTURED;
    /// Start the drop shadow flush with the glass edge.
    pub const FLAG_SHADOW_FLUSH: u32 = LiquidGlassFlags::SHADOW_FLUSH;
    /// Aim rim lighting toward the pointer light direction.
    pub const FLAG_CURSOR_LIGHT: u32 = LiquidGlassFlags::CURSOR_LIGHT;
    /// Draw an outer hairline stroke around the glass body.
    pub const FLAG_HAS_OUTLINE: u32 = LiquidGlassFlags::HAS_OUTLINE;
    /// Sample surrounding pixels for colored rim reflections.
    pub const FLAG_MIRROR_ENABLED: u32 = LiquidGlassFlags::MIRROR_ENABLED;
    /// See [`LiquidGlassFlags::TINTED`].
    pub const FLAG_TINTED: u32 = LiquidGlassFlags::TINTED;
    /// See [`LiquidGlassFlags::NEAR_SIBLING_SHIFT`].
    pub const FLAG_NEAR_SIBLING_SHIFT: u32 = LiquidGlassFlags::NEAR_SIBLING_SHIFT;

    /// See [`LiquidGlassFlags::near_sibling`].
    pub const fn flag_near_sibling(slot: u32) -> u32 {
        LiquidGlassFlags::near_sibling(slot)
    }
}

impl Default for LiquidGlass {
    fn default() -> Self {
        Self {
            order: 0,
            bend_mode: Self::BEND_EDGE,
            flags: Self::FLAG_TEXTURED | Self::FLAG_CURSOR_LIGHT | Self::FLAG_MIRROR_ENABLED,
            near_count: 0,
            bounds: Bounds::default(),
            content_mask: ContentMask::default(),
            body_bounds: Bounds::default(),
            corner_radii: Corners::default(),
            field_radii: Corners::default(),
            surface_color: [1.0, 1.0, 1.0, 1.0],
            tint_color: [1.0, 1.0, 1.0, 0.0],
            border_color: [1.0, 1.0, 1.0, 0.35],
            outline_color: [0.0, 0.0, 0.0, 0.0],
            metrics: [1.0, 1.0, 1.0, 62.0],
            refraction_a: [21.7, 37.0, 0.0, 0.12],
            refraction_b: [0.35, 2.2, 0.0, 0.0],
            refraction_c: [1.0, 1.0, 1.0, 1.6],
            refraction_d: [0.35, 0.65, 1.0, 1.0],
            lighting_a: [0.55, 1.0, 0.02, 0.1],
            lighting_b: [0.3, 0.02, 0.08, 1.0],
            shadow_params: [0.12, 34.0, 22.0, 0.0],
            bezel_params: [0.0, 0.0, 1.0, 0.0],
            dir_radial: [0.70710677, -0.70710677, 0.0, 0.0],
            mirror_params: [1.0, 0.7, 18.0, 66.0],
            glow: [0.0, 0.0, 0.0, 0.0],
            pointer_light: [0.0, 0.0, 0.0, 0.0],
            near_box: [[0.0; 4]; 4],
            near_shape: [[0.0; 4]; 4],
            backdrop_rect: [0.0; 4],
            opacity: 1.0,
            backdrop_group: 0,
            _padding: [0; 2],
        }
    }
}

/// Snapshot group planned by [`Scene::plan_liquid_glass_batches`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidGlassBackdropGroup {
    /// Instance index of the first `LiquidGlass` batch that triggers this snapshot.
    pub first_instance: u32,
    /// `[x, y, width, height]` in device pixels copied into `t_backdrop`.
    pub rect: [f32; 4],
    /// Minimum mip levels needed by any instance in this group (`>= 1`).
    pub mip_count: u32,
}

impl LiquidGlass {
    /// Minimum mip levels required by the backdrop sampling in `liquid_glass.wgsl`.
    pub fn max_needed_mip_levels(&self) -> u32 {
        let unit = self.metrics[0].max(1e-4);
        let blur_shift = (unit / 2.27).max(1e-3).log2();
        let mut max_lod = 0.0_f32;
        if (self.flags & Self::FLAG_TEXTURED) != 0 {
            let frost_blur = self.refraction_b[3];
            if frost_blur > 0.0 {
                let sigma_px = frost_blur * 1.0_f32.max(self.refraction_c[1]) * unit;
                max_lod = max_lod.max(0.5 * (1.0 + sigma_px * sigma_px / 1.21918).log2());
            }
            let edge_blur = self.refraction_b[0].max(self.refraction_b[1]);
            if edge_blur > 0.0 {
                max_lod = max_lod.max(edge_blur + blur_shift);
            }
            if self.bend_mode == Self::BEND_BEZEL && self.bezel_params[0] > 0.0 && frost_blur <= 0.0
            {
                let spread = (self.bezel_params[1].abs() * self.refraction_a[3].abs() * 0.2 * unit
                    / 3.0)
                    .max(1.0)
                    .log2();
                max_lod = max_lod.max(spread);
            }
            if self.bend_mode == Self::BEND_GATHER {
                max_lod = max_lod.max(3.5);
            } else if self.bend_mode == Self::BEND_WAVE {
                max_lod = max_lod.max(4.0);
            }
        }
        if !max_lod.is_finite() {
            return u32::MAX;
        }
        (max_lod.max(0.0).ceil() as u32).saturating_add(1).max(1)
    }

    /// Device-pixel bounds of every backdrop texel the shader can sample for this lens.
    ///
    /// Every offset the shader applies is bounded by a parameter: refraction and bezel
    /// pull, the frost kernel (2.5 sigma), and the radial pull. The
    /// sum is conservative, plus 64 px for the widest mip footprint.
    pub fn backdrop_sample_bounds(&self) -> Bounds<ScaledPixels> {
        let unit = self.metrics[0].max(1e-4);
        let dispersion = 1.0 + self.refraction_a[3].abs();
        let refract = self.refraction_a[1].abs() * dispersion;
        let bezel = self.bezel_params[1].abs() * dispersion;
        let frost = 2.5 * self.refraction_b[3].max(0.0) * self.refraction_c[1].max(1.0);
        let radial = self.dir_radial[2].abs().max(self.dir_radial[3].abs()) * dispersion;
        let half = self
            .body_bounds
            .size
            .width
            .0
            .max(self.body_bounds.size.height.0)
            * 0.5;
        let zoom = self.bezel_params[2].clamp(0.25, 8.0);
        let zoom_out = half * (1.0 / zoom - 1.0).max(0.0);
        // Match the shader's denominator floor; negative magnify expands samples.
        let magnify_zoom = (1.0 + self.refraction_a[2]).clamp(0.25, 1.0);
        let magnify_out = half * (1.0 / magnify_zoom - 1.0);
        let reach = (refract + bezel + frost + radial) * unit + zoom_out.max(magnify_out) + 64.0;
        // A NaN or infinite parameter would make the bounds NaN, and the min/max in
        // union and intersect would silently drop the reach. Copy the whole viewport.
        let reach = if reach.is_finite() { reach } else { f32::MAX };
        self.body_bounds
            .dilate(ScaledPixels(reach))
            .union(&self.bounds)
    }
}

impl From<LiquidGlass> for Primitive {
    fn from(glass: LiquidGlass) -> Self {
        Primitive::LiquidGlass(glass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Background, point, px, size};

    #[test]
    fn liquid_glass_layout_matches_wgsl_std430() {
        assert_eq!(std::mem::size_of::<LiquidGlass>(), 528);
        assert_eq!(std::mem::align_of::<LiquidGlass>(), 16);
        assert_eq!(std::mem::offset_of!(LiquidGlass, order), 0);
        assert_eq!(std::mem::offset_of!(LiquidGlass, bounds), 16);
        assert_eq!(std::mem::offset_of!(LiquidGlass, content_mask), 32);
        assert_eq!(std::mem::offset_of!(LiquidGlass, body_bounds), 48);
        assert_eq!(std::mem::offset_of!(LiquidGlass, corner_radii), 64);
        assert_eq!(std::mem::offset_of!(LiquidGlass, field_radii), 80);
        assert_eq!(std::mem::offset_of!(LiquidGlass, surface_color), 96);
        assert_eq!(std::mem::offset_of!(LiquidGlass, metrics), 160);
        assert_eq!(std::mem::offset_of!(LiquidGlass, mirror_params), 320);
        assert_eq!(std::mem::offset_of!(LiquidGlass, glow), 336);
        assert_eq!(std::mem::offset_of!(LiquidGlass, pointer_light), 352);
        assert_eq!(std::mem::offset_of!(LiquidGlass, near_box), 368);
        assert_eq!(std::mem::offset_of!(LiquidGlass, near_shape), 432);
        assert_eq!(std::mem::offset_of!(LiquidGlass, backdrop_rect), 496);
        assert_eq!(std::mem::offset_of!(LiquidGlass, opacity), 512);
        assert_eq!(std::mem::offset_of!(LiquidGlass, backdrop_group), 516);
    }

    fn make_glass(x: f32, y: f32, w: f32, h: f32) -> LiquidGlass {
        let bounds = Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(w), ScaledPixels(h)),
        );
        LiquidGlass {
            bounds,
            body_bounds: bounds,
            content_mask: ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(0.0), ScaledPixels(0.0)),
                    size(ScaledPixels(1000.0), ScaledPixels(1000.0)),
                ),
            },
            ..Default::default()
        }
    }

    #[test]
    fn scene_batches_group_non_overlapping_glass_and_split_overlapping_glass() {
        let mut scene = Scene::default();
        // Backdrop quad covering the full area.
        scene.insert_primitive(Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(800.0), ScaledPixels(600.0)),
            ),
            content_mask: ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(0.0), ScaledPixels(0.0)),
                    size(ScaledPixels(800.0), ScaledPixels(600.0)),
                ),
            },
            background: Background::from(crate::rgb(0x112233)),
            border_color: crate::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        });

        // Two non-overlapping glass lenses on the same backdrop share one batch.
        scene.insert_primitive(make_glass(20.0, 20.0, 120.0, 48.0));
        scene.insert_primitive(make_glass(220.0, 20.0, 120.0, 48.0));

        // A third glass lens overlapping the first gets a higher draw order and its own batch.
        scene.insert_primitive(make_glass(60.0, 30.0, 200.0, 80.0));

        scene.finish();
        let batches: Vec<_> = scene.batches().collect();
        assert_eq!(batches.len(), 3);
        assert!(matches!(batches[0], PrimitiveBatch::Quads(ref r) if *r == (0..1)));
        assert!(matches!(batches[1], PrimitiveBatch::LiquidGlass(ref r) if *r == (0..2)));
        assert!(matches!(batches[2], PrimitiveBatch::LiquidGlass(ref r) if *r == (2..3)));

        // Each batch copies only the union of its lenses' sample bounds, clamped to the
        // viewport, and both lenses of the first batch share that rect.
        let mut instances = Vec::new();
        scene.fill_liquid_glass_instances(800, 600, &mut instances);
        let first = instances[0].backdrop_rect;
        assert_eq!(first, instances[1].backdrop_rect);
        let first_union = instances[0]
            .backdrop_sample_bounds()
            .union(&instances[1].backdrop_sample_bounds());
        assert_eq!(first[0], 0.0, "clamped to the viewport's left edge");
        assert_eq!(
            first[2],
            (first_union.origin.x.0 + first_union.size.width.0).ceil()
        );
        assert!(first[2] < 800.0, "a batch must not copy the whole frame");
        assert_ne!(instances[2].backdrop_rect, first);

        // A non-finite optical parameter must widen the copy, not shrink it to the lens.
        let mut scene = Scene::default();
        let mut broken = make_glass(60.0, 30.0, 200.0, 80.0);
        broken.refraction_a[1] = f32::NAN;
        scene.insert_primitive(broken);
        scene.finish();
        scene.fill_liquid_glass_instances(800, 600, &mut instances);
        assert_eq!(
            instances.len(),
            1,
            "the buffer is replaced, not appended to"
        );
        assert_eq!(instances[0].backdrop_rect, [0.0, 0.0, 800.0, 600.0]);

        let _ = px(1.0);
    }

    #[test]
    fn plan_liquid_glass_batches_merges_independent_groups_and_computes_mips() {
        let mut scene = Scene::default();
        let mask = ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(1200.0), ScaledPixels(800.0)),
            ),
        };
        let quad = |x: f32, y: f32, w: f32, h: f32| Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
            content_mask: mask,
            background: Background::from(crate::rgb(0x112233)),
            border_color: crate::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        };

        // Background across the viewport.
        scene.insert_primitive(quad(0.0, 0.0, 1200.0, 800.0));
        // Lens 0 on the far left, followed by its label quad (which forces a separate batch
        // for any subsequent glass).
        scene.insert_primitive(make_glass(20.0, 20.0, 100.0, 40.0));
        scene.insert_primitive(quad(30.0, 28.0, 80.0, 20.0));
        // Lens 1 far to the right: does not intersect Lens 0 or its label, so it reuses group 0.
        scene.insert_primitive(make_glass(900.0, 20.0, 100.0, 40.0));
        // Lens 2 overlapping Lens 0: must split into a second snapshot group.
        scene.insert_primitive(make_glass(40.0, 25.0, 140.0, 60.0));
        scene.finish();

        let mut instances = Vec::new();
        let mut groups = Vec::new();
        scene.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].first_instance, 0);
        assert_eq!(groups[1].first_instance, 2);
        assert_eq!(instances[0].backdrop_rect, groups[0].rect);
        assert_eq!(instances[1].backdrop_rect, groups[0].rect);
        assert_eq!(instances[2].backdrop_rect, groups[1].rect);

        // Minimal mip calculation scales with blur/mirror and drops to 1 when disabled.
        let mut minimal = make_glass(0.0, 0.0, 100.0, 40.0);
        minimal.flags = 0;
        assert_eq!(minimal.max_needed_mip_levels(), 1);

        let mut frosted = make_glass(0.0, 0.0, 100.0, 40.0);
        frosted.refraction_b[3] = 24.0;
        assert!(frosted.max_needed_mip_levels() >= 5);
    }

    #[test]
    fn explicit_backdrop_group_shares_snapshot_isolates_siblings_and_replays() {
        let mask = ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(1200.0), ScaledPixels(800.0)),
            ),
        };
        let quad = |x: f32, y: f32, w: f32, h: f32| Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
            content_mask: mask,
            background: Background::from(crate::rgb(0x112233)),
            border_color: crate::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        };
        let viewport_barrier = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(1200.0), ScaledPixels(800.0)),
        );

        let mut scene = Scene::default();
        // Two overlapping background quads before the container (second gets order 2).
        scene.insert_primitive(quad(0.0, 0.0, 1200.0, 800.0));
        scene.insert_primitive(quad(500.0, 40.0, 200.0, 120.0));

        let op_start = scene.len();
        let group_a = scene.push_liquid_glass_group(viewport_barrier);
        assert_ne!(group_a, 0);
        // Card 0, a label on it, a control nested on card 0 and the label, and a sibling
        // card 12px away whose shadow margin overlaps card 0's bounds.
        scene.insert_primitive(make_glass(20.0, 20.0, 240.0, 140.0));
        scene.insert_primitive(quad(36.0, 36.0, 120.0, 24.0));
        scene.insert_primitive(make_glass(40.0, 44.0, 80.0, 32.0));
        let mut sibling = make_glass(272.0, 20.0, 240.0, 140.0);
        sibling.bounds = sibling.body_bounds.dilate(ScaledPixels(24.0));
        scene.insert_primitive(sibling);
        scene.pop_liquid_glass_group(viewport_barrier);
        let op_end = scene.len();

        // Background quads must all sort strictly before the container's first glass batch.
        let mut saw_glass = false;
        let mut bg_quads_before_first_glass = 0;
        let mut instances = Vec::new();
        let mut groups = Vec::new();
        scene.finish();
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::LiquidGlass(_) => saw_glass = true,
                PrimitiveBatch::Quads(r) if !saw_glass => {
                    bg_quads_before_first_glass += r.len();
                }
                _ => {}
            }
        }
        assert_eq!(bg_quads_before_first_glass, 2);

        scene.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        // The sibling shares card 0's snapshot even though its sample reach and shadow
        // overlap card 0. The nested control must see card 0 and its label, so it splits.
        assert_eq!(instances.len(), 3);
        assert!(instances.iter().all(|g| g.backdrop_group == group_a));
        assert_eq!(instances[1].body_bounds, sibling.body_bounds);
        assert_eq!(groups.len(), 2, "only the nested control takes a new snapshot");
        assert_eq!(groups[0].first_instance, 0);
        assert_eq!(groups[1].first_instance, 2);
        assert_eq!(instances[0].backdrop_rect, instances[1].backdrop_rect);

        // Ungrouped overlay painted after pop overlapping the container splits into group 2.
        let mut with_overlay = Scene::default();
        with_overlay.insert_primitive(quad(0.0, 0.0, 1200.0, 800.0));
        with_overlay.replay(op_start..op_end, &scene);
        with_overlay.insert_primitive(make_glass(50.0, 40.0, 200.0, 120.0));
        with_overlay.finish();
        with_overlay.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        assert_eq!(groups.len(), 3, "overlay after pop must take its own snapshot");
        assert_eq!(groups[2].first_instance, 3);
        assert_eq!(instances[3].backdrop_group, 0);

        // Two separate explicit containers produce two separate snapshot groups, and replay
        // assigns fresh IDs cleanly.
        let mut two_containers = Scene::default();
        two_containers.insert_primitive(quad(0.0, 0.0, 1200.0, 800.0));
        two_containers.replay(op_start..op_end, &scene);
        let group_b = two_containers.push_liquid_glass_group(viewport_barrier);
        two_containers.insert_primitive(make_glass(600.0, 20.0, 120.0, 60.0));
        two_containers.pop_liquid_glass_group(viewport_barrier);
        two_containers.finish();
        two_containers.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[2].first_instance, 3);
        assert_ne!(instances[0].backdrop_group, instances[3].backdrop_group);
        assert_eq!(instances[3].backdrop_group, group_b);
    }

    #[test]
    fn non_glass_union_spanning_sibling_lens_does_not_force_snapshot_split() {
        let mask = ContentMask {
            bounds: Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(0.0)),
                size(ScaledPixels(1200.0), ScaledPixels(800.0)),
            ),
        };
        let quad = |order: u32, x: f32, y: f32, w: f32, h: f32| Quad {
            order,
            border_style: BorderStyle::Solid,
            bounds: Bounds::new(
                point(ScaledPixels(x), ScaledPixels(y)),
                size(ScaledPixels(w), ScaledPixels(h)),
            ),
            content_mask: mask,
            background: Background::from(crate::rgb(0x112233)),
            border_color: crate::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        };
        let viewport_barrier = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(1200.0), ScaledPixels(800.0)),
        );

        let mut scene = Scene::default();
        scene.insert_primitive(quad(0, 0.0, 0.0, 1200.0, 800.0));
        scene.push_liquid_glass_group(viewport_barrier);
        // Left sibling lens and right sibling lens.
        scene.insert_primitive(make_glass(20.0, 40.0, 140.0, 60.0));
        // Two distant non-overlapping quads placed into one shared Quads batch via push_layer
        // so their bounding-box union spans across the middle sibling lens (x=420..560).
        scene.push_layer(viewport_barrier);
        scene.insert_primitive(quad(0, 30.0, 50.0, 40.0, 20.0));
        scene.insert_primitive(quad(0, 900.0, 50.0, 40.0, 20.0));
        scene.pop_layer();
        // Middle sibling lens does not touch either quad individually even though it sits inside
        // their union bounding box.
        scene.insert_primitive(make_glass(420.0, 40.0, 140.0, 60.0));
        scene.pop_liquid_glass_group(viewport_barrier);
        scene.finish();

        let mut instances = Vec::new();
        let mut groups = Vec::new();
        scene.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        assert_eq!(
            groups.len(),
            1,
            "disjoint primitives in one batch must not split siblings outside their individual bounds"
        );

        // Now add a sprite/quad inside the same layer that actually overlaps the right sibling lens.
        let mut split_scene = Scene::default();
        split_scene.insert_primitive(quad(0, 0.0, 0.0, 1200.0, 800.0));
        split_scene.push_liquid_glass_group(viewport_barrier);
        split_scene.insert_primitive(make_glass(20.0, 40.0, 140.0, 60.0));
        split_scene.push_layer(viewport_barrier);
        split_scene.insert_primitive(quad(0, 30.0, 50.0, 40.0, 20.0));
        split_scene.insert_primitive(quad(0, 440.0, 50.0, 40.0, 20.0));
        split_scene.pop_layer();
        split_scene.insert_primitive(make_glass(420.0, 40.0, 140.0, 60.0));
        split_scene.pop_liquid_glass_group(viewport_barrier);
        split_scene.finish();

        split_scene.plan_liquid_glass_batches(1200, 800, &mut instances, &mut groups);
        assert_eq!(
            groups.len(),
            2,
            "an individual primitive intersecting the lens body must still split into a new snapshot"
        );
    }
}
