// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

//! Class labels limited to a radius around each detected object.
//!
//! Each detection of a class with a radius selects candidate points in the
//! image. The nearest of them locate the object, and the points within the
//! radius of its centre take the detection's class, instance and track.

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use edgefirst_schemas::geometry_msgs::Transform;
use log::{info, warn};
use nalgebra::{Isometry3, Point3};

use crate::{check_in_bounds, pcd::FusionFrame, transform::isometry_from_transform};
use crate::{PreparedBoxMask, MASK_EDGE_TOLERANCE, UNCLASSIFIED};

/// Heights above the floor, in metres, of the points an object can have.
const HEIGHT_BAND: (f32, f32) = (0.10, 2.2);
/// Quantile of the candidates' range that the core is measured from.
const NEAR_QUANTILE: f32 = 0.15;
/// Fewest core points for which missed points are filled in.
const MIN_FILL_POINTS: usize = 10;
/// Side of the floor cells used to fill in missed points, in metres.
const CELL_SIZE: f32 = 0.1;
/// Largest distance from the centre, in metres, of the core points that filling
/// in starts from.
const FILL_START_RADIUS: f32 = 0.3;
/// Number of cells that filling in reaches from the cells it starts in.
const FILL_REACH: usize = 1;
/// How long a floor transform is usable after it is received.
const FLOOR_LIFETIME: Duration = Duration::from_secs(2);

/// The latest floor transform received, if any.
pub type SharedFloor = Arc<Mutex<Option<Floor>>>;

/// The level floor frame, and when it was received.
#[derive(Debug, Clone, Copy)]
pub struct Floor {
    from_base: Isometry3<f32>,
    received: Instant,
}

impl Floor {
    /// Floor given by the pose of `base_footprint` in `base_link`. Returns
    /// `None` when the pose is not finite or its rotation has no length.
    pub fn new(footprint_in_base: &Transform, received: Instant) -> Option<Self> {
        let from_base = isometry_from_transform(footprint_in_base).inverse();
        let finite = from_base
            .to_homogeneous()
            .iter()
            .all(|value| value.is_finite());
        finite.then_some(Self {
            from_base,
            received,
        })
    }

    /// True for 2 s after the transform was received.
    pub fn is_usable(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.received) <= FLOOR_LIFETIME
    }
}

/// Radius in metres of each class index.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiusTable([Option<f32>; 256]);

impl RadiusTable {
    /// No class has a radius.
    pub const NONE: Self = Self([None; 256]);

    pub fn get(&self, class: u8) -> Option<f32> {
        self.0[class as usize]
    }

    pub fn contains(&self, class: u8) -> bool {
        self.get(class).is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }
}

/// The configured radii, resolved against the model's labels.
#[derive(Debug)]
pub struct ClassRadii {
    /// Lower-case label and radius in metres.
    radii: Vec<(String, f32)>,
    labels: Vec<String>,
    table: RadiusTable,
    /// Whether the model's labels were known at the last update.
    labels_known: Option<bool>,
}

impl ClassRadii {
    pub fn new(radii: Vec<(String, f32)>) -> Self {
        Self {
            radii: radii
                .into_iter()
                .map(|(label, radius)| (label.to_lowercase(), radius))
                .collect(),
            labels: Vec::new(),
            table: RadiusTable::NONE,
            labels_known: None,
        }
    }

    /// Radii by class index in `labels`, matched ignoring letter case. No
    /// class has a radius while `labels` is `None` or empty, which is logged
    /// each time it changes. Logs the configured labels that are not in the
    /// first 255 of `labels` each time `labels` changes to a list that is not
    /// empty.
    pub fn update(&mut self, labels: Option<&[String]>) -> &RadiusTable {
        if self.radii.is_empty() {
            return &RadiusTable::NONE;
        }
        let labels = labels.unwrap_or_default();
        if self.note_labels(!labels.is_empty()) {
            if labels.is_empty() {
                warn!(
                    "No labels from the model info topic; CLASS_RADIUS is not applied and every \
                     point a detection covers is labelled"
                );
            } else {
                info!("Received the model's labels; CLASS_RADIUS is applied");
            }
        }
        let unknown = self.resolve(labels);
        if !unknown.is_empty() {
            warn!(
                "CLASS_RADIUS has labels that are not among the model's first {UNCLASSIFIED}, which \
                 are ignored: {}",
                unknown.join(", ")
            );
        }
        &self.table
    }

    /// Record whether the model's labels are known. Returns true when that is
    /// new.
    fn note_labels(&mut self, known: bool) -> bool {
        self.labels_known.replace(known) != Some(known)
    }

    /// Rebuild the table if `labels` changed, and return the configured labels
    /// that are missing from the first 255 of the new `labels`, or none when it
    /// is empty.
    fn resolve(&mut self, labels: &[String]) -> Vec<String> {
        if self.labels == labels {
            return Vec::new();
        }
        self.labels = labels.to_vec();
        self.table = RadiusTable::NONE;
        let lower: Vec<String> = labels.iter().map(|l| l.to_lowercase()).collect();
        let mut unknown = Vec::new();
        for (label, radius) in &self.radii {
            let mut known = false;
            let classes = lower.iter().take(UNCLASSIFIED as usize).enumerate();
            for (i, _) in classes.filter(|(_, l)| *l == label) {
                known = true;
                self.table.0[i] = Some(*radius);
            }
            if !known && !labels.is_empty() {
                unknown.push(label.clone());
            }
        }
        unknown
    }
}

/// Where a detection is in the image.
pub enum Region {
    /// Centre and half size in normalized image coordinates.
    Box {
        center: (f32, f32),
        half_size: (f32, f32),
    },
    Mask(Arc<PreparedBoxMask>),
}

/// A detected object of a class with a radius.
pub struct Instance {
    pub class: u8,
    pub instance_id: u16,
    pub track_id: u32,
    /// Metres.
    pub radius: f32,
    pub region: Region,
}

impl Instance {
    /// Smallest and largest `u` and `v` that can be a candidate.
    fn bounds(&self) -> [(f32, f32); 2] {
        const MARGIN: f32 = 1e-3;
        let (u, v) = match &self.region {
            Region::Box { center, half_size } => (
                (center.0 - half_size.0, center.0 + half_size.0),
                (center.1 - half_size.1, center.1 + half_size.1),
            ),
            Region::Mask(mask) => {
                let t = MASK_EDGE_TOLERANCE;
                ((mask.x0 - t, mask.x1 + t), (mask.y0 - t, mask.y1 + t))
            }
        };
        [u, v].map(|(low, high)| (low - MARGIN, high + MARGIN))
    }

    fn is_candidate(&self, u: f32, v: f32) -> bool {
        match &self.region {
            Region::Box { center, half_size } => {
                (u - center.0).abs() <= half_size.0
                    && (v - center.1).abs() <= half_size.1
                    && check_in_bounds(&u, &v)
            }
            Region::Mask(mask) => mask.holds_near(u, v, self.class),
        }
    }
}

/// Labels the points of detected objects. Keeps its buffers between clouds.
#[derive(Default)]
pub struct RadiusPainter {
    /// Every point in the level frame, or in `base_link` without a floor.
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    /// Squared distance from each point to the centre it was labelled from.
    nearest: Vec<f32>,
    /// Whether each point had no class before any instance was painted.
    unclassified: Vec<bool>,
    /// Points selected in the image that are within the height band.
    candidates: Vec<usize>,
    /// Range from the sensor of each candidate.
    ranges: Vec<f32>,
    core: Vec<usize>,
    scratch: Vec<f32>,
    fill: Fill,
}

impl RadiusPainter {
    /// Give the points of each instance its class, instance and track. The
    /// points a detection selected in the image take them over the labels they
    /// have, and the others only when `frame` gives them no class. A point
    /// taken by several instances goes to the one whose centre is nearest along
    /// the floor. Other points keep their labels, and nothing else in `frame`
    /// changes.
    ///
    /// `sensor_in_base` is the pose of the point cloud's frame in `base_link`.
    /// Without `floor`, points at any height can be labelled and only the
    /// points a detection selected in the image are.
    pub fn paint(
        &mut self,
        frame: &mut FusionFrame,
        instances: &[Instance],
        sensor_in_base: &Isometry3<f32>,
        floor: Option<&Floor>,
    ) {
        let level = floor.map_or(*sensor_in_base, |f| f.from_base * sensor_in_base);
        self.transform_points(frame, &level);
        self.nearest.clear();
        self.nearest.resize(frame.len, f32::INFINITY);
        self.unclassified.clear();
        self.unclassified
            .extend(frame.vision_class.iter().map(|&c| c == UNCLASSIFIED));
        let band = if floor.is_some() {
            HEIGHT_BAND
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        };
        for instance in instances {
            self.paint_instance(frame, instance, band, floor.is_some());
        }
    }

    fn transform_points(&mut self, frame: &FusionFrame, level: &Isometry3<f32>) {
        let n = frame.len;
        let (fx, fy, fz) = (&frame.x[..n], &frame.y[..n], &frame.z[..n]);
        let m = level.to_homogeneous();
        for (row, out) in [&mut self.x, &mut self.y, &mut self.z]
            .into_iter()
            .enumerate()
        {
            let (a, b, c, d) = (m[(row, 0)], m[(row, 1)], m[(row, 2)], m[(row, 3)]);
            out.clear();
            out.extend(
                fx.iter()
                    .zip(fy)
                    .zip(fz)
                    .map(|((x, y), z)| a * x + b * y + c * z + d),
            );
        }
    }

    fn paint_instance(
        &mut self,
        frame: &mut FusionFrame,
        instance: &Instance,
        band: (f32, f32),
        fill: bool,
    ) {
        self.find_candidates(frame, instance, band);
        let Some(center) = self.find_center(instance.radius) else {
            return;
        };

        let radius2 = instance.radius * instance.radius;
        for k in 0..self.candidates.len() {
            let i = self.candidates[k];
            let dist2 = distance2(self.x[i], self.y[i], center);
            if dist2 <= radius2 {
                take_point(frame, &mut self.nearest, i, dist2, instance);
            }
        }

        if fill && self.core.len() >= MIN_FILL_POINTS {
            let points = (&self.x[..], &self.y[..], &self.z[..]);
            self.fill
                .connect(points, &self.core, center, instance.radius, band);
            let connected = self.fill.connected();
            for (i, dist2) in connected.filter(|&(i, _)| self.unclassified[i]) {
                take_point(frame, &mut self.nearest, i, dist2, instance);
            }
        }
    }

    fn find_candidates(&mut self, frame: &FusionFrame, instance: &Instance, band: (f32, f32)) {
        self.candidates.clear();
        self.ranges.clear();
        let [(u0, u1), (v0, v1)] = instance.bounds();
        let in_bounds = |u: f32, v: f32| (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1);
        for_each_match(&frame.proj_u, &frame.proj_v, in_bounds, |i, u, v| {
            if !instance.is_candidate(u, v) || !(band.0..=band.1).contains(&self.z[i]) {
                return;
            }
            let range = Point3::new(frame.x[i], frame.y[i], frame.z[i])
                .coords
                .norm();
            self.candidates.push(i);
            self.ranges.push(range);
        });
    }

    /// Select the core and return its centre, or `None` when it is empty.
    fn find_center(&mut self, radius: f32) -> Option<(f32, f32)> {
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.ranges);
        let limit = quantile(&mut self.scratch, NEAR_QUANTILE)? + radius;

        self.core.clear();
        self.core.extend(
            self.candidates
                .iter()
                .zip(&self.ranges)
                .filter(|(_, &range)| range < limit)
                .map(|(&i, _)| i),
        );
        let mut median = |values: &[f32]| {
            self.scratch.clear();
            self.scratch.extend(self.core.iter().map(|&i| values[i]));
            quantile(&mut self.scratch, 0.5)
        };
        Some((median(&self.x)?, median(&self.y)?))
    }
}

/// Call `found` with the index and values of every pair for which `matches` is
/// true, in order. Pairs are tested in blocks, and a block without a match is
/// passed over.
fn for_each_match(
    a: &[f32],
    b: &[f32],
    matches: impl Fn(f32, f32) -> bool,
    mut found: impl FnMut(usize, f32, f32),
) {
    const BLOCK: usize = 16;
    let (a_blocks, a_rest) = a.as_chunks::<BLOCK>();
    let (b_blocks, b_rest) = b.as_chunks::<BLOCK>();
    let mut test = |start: usize, a: &[f32], b: &[f32]| {
        for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
            if matches(a, b) {
                found(start + k, a, b);
            }
        }
    };
    for (block, (a, b)) in a_blocks.iter().zip(b_blocks).enumerate() {
        let hits = a
            .iter()
            .zip(b)
            .fold(false, |hit, (&a, &b)| hit | matches(a, b));
        if hits {
            test(block * BLOCK, a, b);
        }
    }
    test(a_blocks.len() * BLOCK, a_rest, b_rest);
}

fn distance2(x: f32, y: f32, center: (f32, f32)) -> f32 {
    let (dx, dy) = (x - center.0, y - center.1);
    dx * dx + dy * dy
}

/// Label point `i` for `instance` unless a nearer centre already has it.
fn take_point(
    frame: &mut FusionFrame,
    nearest: &mut [f32],
    i: usize,
    dist2: f32,
    instance: &Instance,
) {
    if dist2 < nearest[i] {
        nearest[i] = dist2;
        frame.vision_class[i] = instance.class;
        frame.instance_id[i] = instance.instance_id;
        frame.track_id[i] = instance.track_id;
    }
}

/// Value at quantile `q` of `values`, interpolated between the two nearest
/// ranks. Reorders `values`. Returns `None` when it is empty.
fn quantile(values: &mut [f32], q: f32) -> Option<f32> {
    let rank = q * values.len().checked_sub(1)? as f32;
    let (_, &mut low, above) = values.select_nth_unstable_by(rank as usize, f32::total_cmp);
    let high = above.iter().copied().min_by(f32::total_cmp).unwrap_or(low);
    Some(low + (high - low) * rank.fract())
}

/// Finds the points within a circle that are in the floor cells of the core
/// points near its centre, or in cells up to [`FILL_REACH`] away through
/// occupied cells sharing an edge or a corner.
#[derive(Default)]
struct Fill {
    /// Points in the circle and the height band, with their cell and squared
    /// distance from the centre.
    members: Vec<(usize, usize, f32)>,
    cells: Vec<Cell>,
    /// Cells marked as connected, in the order they were reached.
    reached: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Empty,
    Occupied,
    Connected,
}

impl Fill {
    fn connect(
        &mut self,
        (x, y, z): (&[f32], &[f32], &[f32]),
        core: &[usize],
        center: (f32, f32),
        radius: f32,
        band: (f32, f32),
    ) {
        // One empty cell on every side, so each occupied cell has 8 neighbours.
        let side = (2.0 * radius / CELL_SIZE) as usize + 4;
        let (x0, y0) = (center.0 - radius - CELL_SIZE, center.1 - radius - CELL_SIZE);
        let cell_of = |x: f32, y: f32| {
            let column = ((x - x0) / CELL_SIZE) as usize;
            let row = ((y - y0) / CELL_SIZE) as usize;
            row.clamp(1, side - 2) * side + column.clamp(1, side - 2)
        };
        let radius2 = radius * radius;

        self.cells.clear();
        self.cells.resize(side * side, Cell::Empty);
        self.members.clear();
        let in_circle = |x: f32, y: f32| distance2(x, y, center) <= radius2;
        for_each_match(x, y, in_circle, |i, x, y| {
            if (band.0..=band.1).contains(&z[i]) {
                let cell = cell_of(x, y);
                self.cells[cell] = Cell::Occupied;
                self.members.push((i, cell, distance2(x, y, center)));
            }
        });

        let start = radius.min(FILL_START_RADIUS);
        self.reached.clear();
        for &i in core {
            if distance2(x[i], y[i], center) <= start * start {
                self.reach(cell_of(x[i], y[i]));
            }
        }
        let mut from = 0;
        for _ in 0..FILL_REACH {
            let to = self.reached.len();
            for k in from..to {
                let cell = self.reached[k];
                for row in [cell - side, cell, cell + side] {
                    for neighbour in row - 1..=row + 1 {
                        self.reach(neighbour);
                    }
                }
            }
            from = to;
        }
    }

    fn reach(&mut self, cell: usize) {
        if self.cells[cell] == Cell::Occupied {
            self.cells[cell] = Cell::Connected;
            self.reached.push(cell);
        }
    }

    /// Index and squared distance from the centre of each connected point.
    fn connected(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.members
            .iter()
            .filter(|(_, cell, _)| self.cells[*cell] == Cell::Connected)
            .map(|&(i, _, dist2)| (i, dist2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};
    use std::f32::consts::PI;

    const PERSON: u8 = 0;
    const SENSOR_HEIGHT: f32 = 0.5;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Part {
        Floor,
        Wall,
        Chair,
        Person(u16),
    }

    /// Points on the level floor frame, seen by a sensor `SENSOR_HEIGHT` above
    /// its origin that also stands for the camera.
    struct Scene {
        points: Vec<[f32; 3]>,
        parts: Vec<Part>,
        sensor: Isometry3<f32>,
    }

    impl Scene {
        fn new() -> Self {
            Self {
                points: Vec::new(),
                parts: Vec::new(),
                sensor: Translation3::new(0.0, 0.0, SENSOR_HEIGHT).into(),
            }
        }

        fn add(&mut self, part: Part, points: impl IntoIterator<Item = [f32; 3]>) {
            self.points.extend(points);
            self.parts.resize(self.points.len(), part);
        }

        /// The side of a standing person that faces the sensor.
        fn person(&mut self, id: u16, x: f32, y: f32) {
            let points = steps(0.0, 1.7, 0.05).flat_map(move |z| {
                (-6..=6).map(move |k| {
                    let angle = y.atan2(x) + PI + k as f32 * PI / 12.0;
                    [x + 0.15 * angle.cos(), y + 0.15 * angle.sin(), z]
                })
            });
            self.add(Part::Person(id), points);
        }

        fn floor(&mut self) {
            let points = steps(0.5, 8.0, 0.07)
                .flat_map(|x| steps(-3.0, 3.0, 0.07).map(move |y| [x, y, 0.02]));
            self.add(Part::Floor, points);
        }

        /// A wall across the view at `x`.
        fn wall_behind(&mut self, x: f32) {
            let points =
                steps(-3.0, 3.0, 0.05).flat_map(|y| steps(0.0, 2.5, 0.05).map(move |z| [x, y, z]));
            self.add(Part::Wall, points);
        }

        /// A frame with the scene in the sensor frame, projected to the image.
        fn frame(&self) -> FusionFrame {
            let n = self.points.len();
            let mut frame = FusionFrame::new(n);
            for p in &self.points {
                let p = self.sensor.inverse_transform_point(&Point3::from_slice(p));
                frame.x.push(p.x);
                frame.y.push(p.y);
                frame.z.push(p.z);
                frame.proj_u.push(0.5 - 0.6 * p.y / p.x);
                frame.proj_v.push(0.5 - p.z / p.x);
            }
            frame.reflect = (0..n).map(|i| i as u8).collect();
            frame.len = n;
            frame
        }

        /// The box around the points of `part` that are in the image and at
        /// least `min_height` above the floor.
        fn instance(&self, part: Part, min_height: f32) -> Instance {
            let frame = self.frame();
            let (mut low, mut high) = ([1.0f32; 2], [0.0f32; 2]);
            for i in (0..frame.len).filter(|&i| self.parts[i] == part) {
                let uv = [frame.proj_u[i], frame.proj_v[i]];
                if self.points[i][2] < min_height || !check_in_bounds(&uv[0], &uv[1]) {
                    continue;
                }
                for k in 0..2 {
                    low[k] = low[k].min(uv[k]);
                    high[k] = high[k].max(uv[k]);
                }
            }
            let Part::Person(id) = part else {
                panic!("{part:?} is not a person")
            };
            Instance {
                class: PERSON,
                instance_id: id,
                track_id: 100 + id as u32,
                radius: 0.5,
                region: Region::Box {
                    center: ((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0),
                    half_size: (
                        (high[0] - low[0]) / 2.0 + 1e-4,
                        (high[1] - low[1]) / 2.0 + 1e-4,
                    ),
                },
            }
        }

        fn paint(&self, instances: &[Instance], floor_known: bool) -> FusionFrame {
            let mut frame = self.frame();
            let floor = Floor {
                from_base: self.sensor,
                received: Instant::now(),
            };
            RadiusPainter::default().paint(
                &mut frame,
                instances,
                &Isometry3::identity(),
                floor_known.then_some(&floor),
            );
            frame
        }

        /// Number of points of `part` between `low` and `high` above the
        /// floor, and how many of them `frame` labels as instance `id`.
        fn count(
            &self,
            frame: &FusionFrame,
            part: Part,
            id: u16,
            low: f32,
            high: f32,
        ) -> [usize; 2] {
            let points: Vec<usize> = (0..frame.len)
                .filter(|&i| self.parts[i] == part)
                .filter(|&i| (low..=high).contains(&self.points[i][2]))
                .collect();
            let labelled = points
                .iter()
                .filter(|&&i| frame.vision_class[i] == PERSON && frame.instance_id[i] == id);
            [points.len(), labelled.count()]
        }

        fn assert_all(&self, frame: &FusionFrame, part: Part, id: u16) {
            let [points, labelled] = self.count(frame, part, id, 0.12, 2.0);
            assert!(points > 0);
            assert_eq!(labelled, points, "{part:?} labelled {id}");
        }

        fn assert_none(&self, frame: &FusionFrame, part: Part) {
            let labelled = (0..frame.len)
                .filter(|&i| self.parts[i] == part && frame.vision_class[i] != UNCLASSIFIED)
                .count();
            assert_eq!(labelled, 0, "{part:?}");
        }

        /// Points of `part` in the height band within `radius` of (x, y).
        fn near(&self, part: Part, x: f32, y: f32, radius: f32) -> usize {
            (0..self.points.len())
                .filter(|&i| self.parts[i] == part && self.points[i][2] > 0.12)
                .filter(|&i| {
                    distance2(self.points[i][0], self.points[i][1], (x, y)) < radius * radius
                })
                .count()
        }
    }

    fn steps(from: f32, to: f32, step: f32) -> impl Iterator<Item = f32> + Clone {
        (0..=((to - from) / step).round() as usize).map(move |i| from + i as f32 * step)
    }

    #[test]
    fn person_in_front_of_a_wall_is_labelled_whole_and_alone() {
        let mut scene = Scene::new();
        scene.floor();
        scene.wall_behind(4.0);
        scene.person(1, 2.5, 0.2);
        let instance = scene.instance(Part::Person(1), 0.6);
        let frame = scene.paint(&[instance], true);
        scene.assert_all(&frame, Part::Person(1), 1);
        scene.assert_none(&frame, Part::Floor);
        scene.assert_none(&frame, Part::Wall);
        for i in (0..frame.len).filter(|&i| frame.vision_class[i] == PERSON) {
            assert_eq!((frame.instance_id[i], frame.track_id[i]), (1, 101));
        }
    }

    #[test]
    fn person_cut_off_by_the_image_edge_is_filled_in_beside_the_visible_part() {
        let mut scene = Scene::new();
        scene.floor();
        scene.wall_behind(4.0);
        scene.person(1, 2.0, 2.0 * 0.5 / 0.6);
        let outside = scene
            .frame()
            .proj_u
            .iter()
            .zip(&scene.parts)
            .any(|(&u, &p)| p == Part::Person(1) && u < 0.0);
        assert!(outside);
        let frame = scene.paint(&[scene.instance(Part::Person(1), 0.0)], true);
        let body: Vec<usize> = (0..frame.len)
            .filter(|&i| scene.parts[i] == Part::Person(1) && scene.points[i][2] > 0.12)
            .collect();
        let (seen, unseen): (Vec<usize>, Vec<usize>) = body
            .into_iter()
            .partition(|&i| check_in_bounds(&frame.proj_u[i], &frame.proj_v[i]));
        let is_near = |&&i: &&usize| {
            let [x, y, _] = scene.points[i];
            seen.iter().any(|&s| {
                let [sx, sy, _] = scene.points[s];
                (x - sx).abs() < 0.1 && (y - sy).abs() < 0.1
            })
        };
        let near: Vec<usize> = unseen.iter().filter(is_near).copied().collect();
        assert!(!near.is_empty());
        for i in seen.into_iter().chain(near) {
            assert_eq!((frame.vision_class[i], frame.instance_id[i]), (PERSON, 1));
        }
        scene.assert_none(&frame, Part::Wall);
    }

    #[test]
    fn two_people_keep_their_own_labels() {
        let mut scene = Scene::new();
        scene.floor();
        scene.person(1, 2.5, 0.3);
        scene.person(2, 2.5, -0.3);
        let mut wide = scene.instance(Part::Person(1), 0.0);
        if let Region::Box { half_size, .. } = &mut wide.region {
            half_size.0 += 0.05;
        }
        let narrow = scene.instance(Part::Person(2), 0.0);
        let frame = scene.paint(&[wide, narrow], true);
        scene.assert_all(&frame, Part::Person(1), 1);
        scene.assert_all(&frame, Part::Person(2), 2);
    }

    #[test]
    fn a_point_taken_twice_goes_to_the_nearer_centre_in_either_order() {
        let mut scene = Scene::new();
        // Most points of each detection are on a column at 0.3 m to one side,
        // which puts the centres on the columns. Both cover the ones between.
        for (id, side) in [(1, 0.3), (2, -0.3)] {
            let column = steps(0.2, 1.4, 0.04).map(move |z| [2.5, side, z]);
            scene.add(Part::Person(id), column);
        }
        let between = [0.12, 0.06, 0.02, -0.02, -0.06, -0.12];
        scene.add(Part::Chair, between.map(|y| [2.5, y, 0.8]));
        let mut instances = [(1, 0.3), (2, -0.3)].map(|(id, side)| {
            let mut instance = scene.instance(Part::Person(id), 0.0);
            let edge = |y: f32| 0.5 - 0.6 * y / 2.5;
            let (near, far) = (edge(-side / 2.0), edge(side * 1.1));
            if let Region::Box { center, half_size } = &mut instance.region {
                center.0 = (near + far) / 2.0;
                half_size.0 = (near - far).abs() / 2.0;
            }
            instance
        });
        for instance in &instances {
            let alone = scene.paint(std::slice::from_ref(instance), true);
            let taken = scene.count(&alone, Part::Chair, instance.instance_id, 0.0, 2.0);
            assert_eq!(taken, [6, 6]);
        }
        for _ in 0..2 {
            let frame = scene.paint(&instances, true);
            for (i, [_, y, _]) in scene.points.iter().enumerate() {
                assert_eq!(frame.instance_id[i], if *y > 0.0 { 1 } else { 2 }, "{y}");
            }
            instances.swap(0, 1);
        }
    }

    #[test]
    fn a_chair_and_a_wall_beside_a_person_are_not_filled() {
        let mut scene = Scene::new();
        scene.floor();
        let (x, y) = (2.5, 0.0);
        scene.person(1, x, y);
        // 0.3 m from the person's side, on the left and on the right.
        let chair = steps(2.3, 2.7, 0.04)
            .flat_map(|x| steps(0.45, 0.85, 0.04).map(move |y| [x, y, 0.45]))
            .chain(
                steps(0.45, 0.85, 0.04)
                    .flat_map(|y| steps(0.45, 0.9, 0.05).map(move |z| [2.7, y, z])),
            );
        scene.add(Part::Chair, chair);
        let wall =
            steps(1.0, 4.0, 0.05).flat_map(|x| steps(0.0, 2.2, 0.05).map(move |z| [x, -0.45, z]));
        scene.add(Part::Wall, wall);
        assert!(scene.near(Part::Chair, x - 0.1, y, 0.49) > 0);
        assert!(scene.near(Part::Wall, x - 0.1, y, 0.49) > 0);

        let frame = scene.paint(&[scene.instance(Part::Person(1), 0.8)], true);
        scene.assert_all(&frame, Part::Person(1), 1);
        scene.assert_none(&frame, Part::Chair);
        scene.assert_none(&frame, Part::Wall);
    }

    #[test]
    fn filling_in_reaches_one_cell_from_the_core() {
        let mut scene = Scene::new();
        // Four columns 0.05 m from the centre in x and y, in four cells.
        for (x, y) in [(2.45, 0.05), (2.45, -0.05), (2.55, 0.05), (2.55, -0.05)] {
            scene.add(
                Part::Person(1),
                steps(0.3, 1.2, 0.05).map(move |z| [x, y, z]),
            );
        }
        let instance = scene.instance(Part::Person(1), 0.0);
        // One point in the middle of each of the next four cells.
        let beside = [0.15, 0.25, 0.35, 0.45];
        scene.add(Part::Chair, beside.map(|y| [2.55, y, 0.5]));
        let frame = scene.paint(&[instance], true);
        scene.assert_all(&frame, Part::Person(1), 1);
        let labels: Vec<bool> = (0..frame.len)
            .filter(|&i| scene.parts[i] == Part::Chair)
            .map(|i| frame.vision_class[i] == PERSON)
            .collect();
        assert_eq!(labels, [true, false, false, false]);
    }

    #[test]
    fn few_points_are_trimmed_but_not_filled() {
        for (seen, filled) in [(MIN_FILL_POINTS - 1, false), (MIN_FILL_POINTS, true)] {
            let mut scene = Scene::new();
            let body = (0..seen + 4).map(|k| [9.0, 0.0, 0.3 + 0.1 * k as f32]);
            scene.add(Part::Person(1), body);
            scene.add(Part::Wall, [[11.0, 0.0, 0.8], [11.0, 0.0, 0.9]]);
            let instance = scene.instance(Part::Person(1), 0.65);
            let frame = scene.paint(&[instance], true);
            let labelled = frame.vision_class.iter().filter(|&&c| c == PERSON).count();
            assert_eq!(labelled, if filled { seen + 4 } else { seen });
            scene.assert_none(&frame, Part::Wall);
        }
    }

    #[test]
    fn a_tilted_module_keeps_the_feet_and_leaves_the_floor() {
        for pitch in [-5.0f32, 5.0] {
            let mut scene = Scene::new();
            scene.sensor.rotation =
                UnitQuaternion::from_euler_angles(0.05, pitch.to_radians(), 0.0);
            scene.floor();
            scene.wall_behind(4.0);
            scene.person(1, 2.5, 0.2);
            let frame = scene.paint(&[scene.instance(Part::Person(1), 0.0)], true);
            scene.assert_all(&frame, Part::Person(1), 1);
            scene.assert_none(&frame, Part::Floor);
            scene.assert_none(&frame, Part::Wall);
        }
    }

    #[test]
    fn heights_outside_the_band_are_left_out() {
        let mut scene = Scene::new();
        scene.add(
            Part::Person(1),
            steps(0.0, 2.6, 0.04).flat_map(|z| [[5.0, 0.0, z], [5.0, 0.05, z]]),
        );
        let frame = scene.paint(&[scene.instance(Part::Person(1), 0.0)], true);
        for (i, p) in scene.points.iter().enumerate() {
            let labelled = frame.vision_class[i] == PERSON;
            assert_eq!(labelled, (0.10..=2.2).contains(&p[2]), "{p:?}");
        }
    }

    #[test]
    fn without_the_floor_labels_are_trimmed_and_not_filled() {
        let mut scene = Scene::new();
        scene.floor();
        scene.wall_behind(4.0);
        scene.person(1, 2.5, 0.2);
        let instance = scene.instance(Part::Person(1), 0.6);
        let frame = scene.paint(&[instance], false);
        let part = Part::Person(1);
        let [above, labelled_above] = scene.count(&frame, part, 1, 0.6, 1.6);
        assert_eq!(labelled_above, above);
        assert_eq!(scene.count(&frame, part, 1, 0.0, 0.5)[1], 0);
        scene.assert_none(&frame, Part::Wall);
    }

    #[test]
    fn a_detection_without_candidates_labels_nothing() {
        let mut scene = Scene::new();
        scene.floor();
        scene.person(1, 2.5, 0.0);
        let mut instance = scene.instance(Part::Person(1), 0.0);
        instance.region = Region::Box {
            center: (0.05, 0.05),
            half_size: (0.01, 0.01),
        };
        let frame = scene.paint(&[instance], true);
        assert!(frame.vision_class.iter().all(|&c| c == UNCLASSIFIED));
    }

    #[test]
    fn only_labels_change_and_other_labels_are_kept() {
        let mut scene = Scene::new();
        scene.floor();
        scene.wall_behind(3.5);
        scene.person(1, 2.5, 0.0);
        let before = scene.frame();
        let mut frame = scene.frame();
        frame.vision_class.fill(7);
        frame.instance_id.fill(9);
        frame.track_id.fill(11);
        let floor = Floor {
            from_base: scene.sensor,
            received: Instant::now(),
        };
        let instances = [scene.instance(Part::Person(1), 0.0)];
        let mut painter = RadiusPainter::default();
        painter.paint(&mut frame, &instances, &Isometry3::identity(), Some(&floor));

        assert_eq!(frame.len, before.len);
        assert_eq!(
            (&frame.x, &frame.y, &frame.z),
            (&before.x, &before.y, &before.z)
        );
        assert_eq!(frame.reflect, before.reflect);
        assert_eq!(frame.vision_class.len(), before.len);
        for i in 0..frame.len {
            let labels = (
                frame.vision_class[i],
                frame.instance_id[i],
                frame.track_id[i],
            );
            let person = matches!(scene.parts[i], Part::Person(_)) && scene.points[i][2] > 0.12;
            let in_image = check_in_bounds(&frame.proj_u[i], &frame.proj_v[i]);
            assert_eq!(
                labels,
                if person && in_image {
                    (PERSON, 1, 101)
                } else {
                    (7, 9, 11)
                },
            );
        }

        // The same painter gives the same labels to a second, smaller cloud.
        let mut small = Scene::new();
        small.person(1, 2.0, 0.3);
        let instances = [small.instance(Part::Person(1), 0.6)];
        let mut reused = small.frame();
        painter.paint(
            &mut reused,
            &instances,
            &Isometry3::identity(),
            Some(&floor),
        );
        let fresh = small.paint(&instances, true);
        assert_eq!(reused.vision_class, fresh.vision_class);
    }

    #[test]
    fn mask_candidates_have_edge_tolerance() {
        // Left half of a box from 0.2 to 0.6 is set.
        let mask = |argmaxed, values: [u8; 2]| Instance {
            class: 3,
            instance_id: 1,
            track_id: 0,
            radius: 0.5,
            region: Region::Mask(Arc::new(PreparedBoxMask {
                mask: values.to_vec(),
                width: 2,
                height: 1,
                class_idx: 3,
                instance_id: 1,
                track_id: 0,
                argmaxed,
                x0: 0.2,
                y0: 0.2,
                x1: 0.6,
                y1: 0.6,
            })),
        };
        for instance in [mask(false, [128, 127]), mask(true, [3, 4])] {
            for (u, v, expected) in [
                (0.3, 0.4, true),
                (0.415, 0.4, true),
                (0.43, 0.4, false),
                (0.185, 0.4, true),
                (0.175, 0.4, false),
                (0.3, 0.615, true),
                (0.3, 0.63, false),
                (f32::NAN, 0.4, false),
            ] {
                assert_eq!(instance.is_candidate(u, v), expected, "{u} {v}");
            }
        }
    }

    #[test]
    fn quantiles_interpolate_between_ranks() {
        assert_eq!(quantile(&mut [], 0.5), None);
        assert_eq!(quantile(&mut [4.0], 0.15), Some(4.0));
        assert_eq!(quantile(&mut [3.0, 1.0], 0.5), Some(2.0));
        assert_eq!(quantile(&mut [5.0, 1.0, 3.0], 0.5), Some(3.0));
        let mut values: Vec<f32> = (0..11).rev().map(|v| v as f32).collect();
        assert!((quantile(&mut values, 0.15).unwrap() - 1.5).abs() < 1e-6);
    }

    #[test]
    fn matches_are_found_in_order_across_blocks() {
        let a: Vec<f32> = (0..50).map(|v| v as f32).collect();
        let wanted = [0.0, 15.0, 16.0, 47.0, 48.0, 49.0];
        let mut found = Vec::new();
        for_each_match(
            &a,
            &a,
            |a, b| a == b && wanted.contains(&a),
            |i, a, b| {
                assert_eq!((a, b), (i as f32, i as f32));
                found.push(a);
            },
        );
        assert_eq!(found, wanted);
    }

    fn names(labels: &[&str]) -> Vec<String> {
        labels.iter().map(|l| l.to_string()).collect()
    }

    #[test]
    fn labels_match_in_any_case_and_unknown_ones_are_reported_once_per_change() {
        let mut classes = ClassRadii::new(vec![("Person".into(), 0.4), ("Dog".into(), 1.0)]);
        assert!(classes.update(None).is_empty());

        let first = names(&["chair", "PERSON"]);
        assert_eq!(classes.resolve(&first), ["dog"]);
        assert!(classes.resolve(&first).is_empty());
        let table = classes.update(Some(&first));
        assert_eq!(table.get(1), Some(0.4));
        assert!(!table.contains(0) && !table.contains(UNCLASSIFIED));

        let second = names(&["dog", "car"]);
        assert_eq!(classes.resolve(&second), ["person"]);
        let table = classes.update(Some(&second));
        assert_eq!((table.get(0), table.get(1)), (Some(1.0), None));
    }

    #[test]
    fn missing_model_labels_are_reported_when_that_changes() {
        let mut classes = ClassRadii::new(vec![("person".into(), 0.5)]);
        assert_eq!(classes.labels_known, None);
        let labels = names(&["person"]);
        for (labels, known) in [
            (None, false),
            (Some(&labels[..]), true),
            (Some(&[][..]), false),
        ] {
            assert_eq!(classes.update(labels).is_empty(), !known);
            assert_eq!(classes.labels_known, Some(known));
        }
        let states = [false, true, true, false, false];
        let reported = states.map(|known| classes.note_labels(known));
        assert_eq!(reported, [false, true, false, true, false]);
    }

    #[test]
    fn a_label_without_a_class_index_has_no_radius() {
        let mut labels: Vec<String> = (0..300).map(|i| format!("class{i}")).collect();
        for (i, found) in [(254, true), (255, false), (299, false)] {
            labels[i] = "person".into();
            let mut classes = ClassRadii::new(vec![("person".into(), 0.5)]);
            assert_eq!(classes.resolve(&labels).is_empty(), found, "{i}");
            assert_eq!(classes.table.contains(254), found, "{i}");
            assert_eq!(classes.table.is_empty(), !found, "{i}");
            labels[i] = format!("class{i}");
        }
    }

    #[test]
    fn no_configured_label_is_reported_unknown_without_model_labels() {
        let mut classes = ClassRadii::new(vec![("person".into(), 0.5)]);
        assert!(classes.resolve(&names(&["person"])).is_empty());
        assert!(classes.resolve(&[]).is_empty());
        assert!(classes.table.is_empty());
    }

    #[test]
    fn no_configured_radius_gives_an_empty_table() {
        let mut classes = ClassRadii::new(Vec::new());
        assert!(classes.update(Some(&names(&["person"]))).is_empty());
    }

    #[test]
    fn a_floor_is_usable_for_two_seconds() {
        let mut pose = Transform {
            translation: edgefirst_schemas::geometry_msgs::Vector3 {
                x: 0.0,
                y: 0.0,
                z: -0.5,
            },
            rotation: edgefirst_schemas::geometry_msgs::Quaternion {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            },
        };
        let received = Instant::now();
        let floor = Floor::new(&pose, received).unwrap();
        assert!(((floor.from_base * Point3::origin()).z - 0.5).abs() < 1e-6);
        assert!(floor.is_usable(received + Duration::from_secs(2)));
        assert!(!floor.is_usable(received + Duration::from_millis(2001)));
        pose.rotation.w = 0.0;
        assert!(Floor::new(&pose, received).is_none());
        pose.rotation.w = 1.0;
        pose.translation.x = f64::NAN;
        assert!(Floor::new(&pose, received).is_none());
    }
}
