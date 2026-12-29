// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

//! Ray-cast scenes of a detected person beside other objects, and how many
//! points of each object take the person's label.
//!
//! A 64-beam sensor 0.5 m above a flat floor, which is also the camera, sees
//! solid cylinders and boxes with 1 cm of range noise. A person is a cylinder
//! 0.34 m wide and 1.7 m tall, and its detection box is 5% larger on each
//! side than its visible points.

use std::time::Instant;

use edgefirst_schemas::geometry_msgs::{Quaternion, Transform, Vector3};
use nalgebra::{Isometry3, Translation3, UnitQuaternion};

use crate::mask::UNCLASSIFIED;
use crate::pcd::FusionFrame;
use crate::radius::{Floor, Instance, RadiusPainter, Region};

pub const PERSON: u8 = 0;
pub const CHAIR: u8 = 1;
const SENSOR_HEIGHT: f32 = 0.5;
const PERSON_RADIUS: f32 = 0.17;
/// Size of a detection box relative to the visible points of its object.
const BOX_SCALE: f32 = 1.1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Floor,
    Person,
    Other,
}

#[derive(Clone, Copy)]
enum Shape {
    /// Centre along the floor, and radius. 1.7 m tall.
    Cylinder([f32; 2], f32),
    /// Lowest and highest corner.
    Block([f32; 3], [f32; 3]),
}

impl Shape {
    /// Distance along a ray from the sensor to where it enters the shape.
    fn hit(&self, d: [f32; 3]) -> Option<f32> {
        let slab = |low: f32, high: f32, from: f32, d: f32| {
            let (a, b) = ((low - from) / d, (high - from) / d);
            (a.min(b), a.max(b))
        };
        let (enter, leave) = match *self {
            Self::Cylinder([x, y], radius) => {
                let a = d[0] * d[0] + d[1] * d[1];
                let b = d[0] * x + d[1] * y;
                let root = (b * b - a * (x * x + y * y - radius * radius)).sqrt();
                let side = ((b - root) / a, (b + root) / a);
                let height = slab(0.0, 1.7, SENSOR_HEIGHT, d[2]);
                (side.0.max(height.0), side.1.min(height.1))
            }
            Self::Block(low, high) => {
                let from = [0.0, 0.0, SENSOR_HEIGHT];
                (0..3)
                    .map(|k| slab(low[k], high[k], from[k], d[k]))
                    .fold((0.0f32, f32::INFINITY), |(enter, leave), (a, b)| {
                        (enter.max(a), leave.min(b))
                    })
            }
        };
        (enter > 0.0 && enter <= leave).then_some(enter)
    }
}

/// Repeatable random numbers.
pub struct Random(u64);

impl Random {
    /// Uniform from `low` to `high`.
    fn within(&mut self, low: f32, high: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Normal with a standard deviation of 1 cm.
    fn noise(&mut self) -> f32 {
        0.01 * ((0..12).map(|_| self.within(0.0, 1.0)).sum::<f32>() - 6.0)
    }
}

/// The floor transform given to the rule.
#[derive(Clone, Copy)]
pub enum FloorPose {
    Unknown,
    /// Metres that every height is too large by.
    TooHigh(f32),
    /// Degrees that the floor appears to rise away from the sensor.
    Rising(f32),
}

pub const EXACT: FloorPose = FloorPose::TooHigh(0.0);

impl FloorPose {
    fn floor(self) -> Option<Floor> {
        let (error, degrees) = match self {
            Self::Unknown => return None,
            Self::TooHigh(error) => (error, 0.0),
            Self::Rising(degrees) => (0.0, degrees),
        };
        let level = UnitQuaternion::from_euler_angles(0.0, -degrees.to_radians(), 0.0);
        let from_base = level * Translation3::new(0.0, 0.0, SENSOR_HEIGHT + error);
        let pose = from_base.inverse();
        let (t, q) = (pose.translation.vector, pose.rotation.coords);
        let pose = Transform {
            translation: Vector3 {
                x: t.x.into(),
                y: t.y.into(),
                z: t.z.into(),
            },
            rotation: Quaternion {
                x: q.x.into(),
                y: q.y.into(),
                z: q.z.into(),
                w: q.w.into(),
            },
        };
        Floor::new(&pose, Instant::now())
    }
}

pub struct Scene {
    shapes: Vec<(Part, Shape)>,
    pub floor: FloorPose,
    /// The other objects are detected as chairs.
    detected: bool,
    seed: u64,
    /// Every n-th beam and column is cast.
    stride: usize,
}

/// A cast scene: its points on the floor frame, and what each one is on.
pub struct Cloud {
    pub points: Vec<[f32; 3]>,
    pub parts: Vec<Part>,
    pub floor: FloorPose,
    pub frame: FusionFrame,
    pub instances: Vec<Instance>,
}

impl Scene {
    fn person_at(x: f32, y: f32) -> Self {
        Self {
            shapes: vec![(Part::Person, Shape::Cylinder([x, y], PERSON_RADIUS))],
            floor: EXACT,
            detected: false,
            seed: 0x9E37_79B9_7F4A_7C15,
            stride: 1,
        }
    }

    fn other(mut self, shape: Shape) -> Self {
        self.shapes.push((Part::Other, shape));
        self
    }

    /// A chair 0.5 m square and 0.9 m tall, `gap` metres from the side of a
    /// person at 2.5 m.
    pub fn chair_beside(gap: f32) -> Self {
        let y = PERSON_RADIUS + gap;
        Self::person_at(2.5, 0.0).other(Shape::Block([2.25, y, 0.0], [2.75, y + 0.5, 0.9]))
    }

    pub fn detected_chair_beside(gap: f32) -> Self {
        Self {
            detected: true,
            ..Self::chair_beside(gap)
        }
    }

    /// A wall `gap` metres behind the back of a person at 2.5 m.
    pub fn wall_behind(gap: f32) -> Self {
        let x = 2.5 + PERSON_RADIUS + gap;
        Self::person_at(2.5, 0.0).other(Shape::Block([x, -3.0, 0.0], [x + 0.1, 3.0, 2.5]))
    }

    /// A person at 2.5 m between two posts 0.1 m square and 0.6 m apart.
    pub fn doorway() -> Self {
        Self::person_at(2.5, 0.0)
            .other(Shape::Block([2.45, 0.3, 0.0], [2.55, 0.4, 2.2]))
            .other(Shape::Block([2.45, -0.4, 0.0], [2.55, -0.3, 2.2]))
    }

    /// An undetected person 0.4 m to the side of the detected one, centre to
    /// centre.
    pub fn second_person() -> Self {
        Self::person_at(2.5, 0.0).other(Shape::Cylinder([2.5, 0.4], PERSON_RADIUS))
    }

    /// A post 0.16 m square and 1.2 m tall whose front is `gap` metres in
    /// front of the front of a person at 4 m.
    pub fn post_before(gap: f32) -> Self {
        let x = 4.0 - PERSON_RADIUS - gap;
        Self::person_at(4.0, 0.0).other(Shape::Block([x, -0.08, 0.0], [x + 0.16, 0.08, 1.2]))
    }

    pub fn with_floor(self, floor: FloorPose) -> Self {
        Self { floor, ..self }
    }

    pub fn cast(&self) -> Cloud {
        let mut random = Random(self.seed);
        let mut frame = FusionFrame::new(0);
        let (mut points, mut parts) = (Vec::new(), Vec::new());
        for beam in (0..64).step_by(self.stride) {
            let elevation = (-22.5 + beam as f32 * 45.0 / 63.0).to_radians();
            for column in (-171..=171).step_by(self.stride) {
                let azimuth = (column as f32 * 0.35).to_radians();
                let d = [
                    elevation.cos() * azimuth.cos(),
                    elevation.cos() * azimuth.sin(),
                    elevation.sin(),
                ];
                let floor = (d[2] < 0.0).then(|| (Part::Floor, SENSOR_HEIGHT / -d[2]));
                let solids = self
                    .shapes
                    .iter()
                    .filter_map(|(part, shape)| Some((*part, shape.hit(d)?)));
                let nearest = solids.chain(floor).min_by(|a, b| a.1.total_cmp(&b.1));
                let Some((part, range)) = nearest else {
                    continue;
                };
                let range = range + random.noise();
                let [x, y, z] = d.map(|v| v * range);
                frame.x.push(x);
                frame.y.push(y);
                frame.z.push(z);
                frame.proj_u.push(0.5 - 0.6 * y / x);
                frame.proj_v.push(0.5 - z / x);
                points.push([x, y, z + SENSOR_HEIGHT]);
                parts.push(part);
            }
        }
        frame.len = points.len();
        frame.vision_class = vec![UNCLASSIFIED; frame.len];
        frame.instance_id = vec![0; frame.len];
        frame.track_id = vec![0; frame.len];
        let mut cloud = Cloud {
            points,
            parts,
            floor: self.floor,
            frame,
            instances: Vec::new(),
        };
        if self.detected {
            let chair = cloud.instance(Part::Other, BOX_SCALE);
            for i in (0..cloud.frame.len)
                .filter(|&i| cloud.is_in(&chair, i))
                .collect::<Vec<_>>()
            {
                cloud.frame.vision_class[i] = CHAIR;
                cloud.frame.instance_id[i] = 2;
            }
        }
        cloud.instances = vec![cloud.instance(Part::Person, BOX_SCALE)];
        cloud
    }
}

impl Cloud {
    /// A person's detection whose box is `scale` times the size of the visible
    /// points of `part`.
    fn instance(&self, part: Part, scale: f32) -> Instance {
        let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for i in (0..self.points.len()).filter(|&i| self.parts[i] == part) {
            for (k, value) in [self.frame.proj_u[i], self.frame.proj_v[i]]
                .into_iter()
                .enumerate()
            {
                low[k] = low[k].min(value);
                high[k] = high[k].max(value);
            }
        }
        Instance {
            class: PERSON,
            instance_id: 1,
            track_id: 0,
            radius: 0.5,
            region: Region::Box {
                center: ((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0),
                half_size: (
                    scale * (high[0] - low[0]) / 2.0,
                    scale * (high[1] - low[1]) / 2.0,
                ),
            },
        }
    }

    /// True when point `i` is in the image and in the box of `instance`.
    fn is_in(&self, instance: &Instance, i: usize) -> bool {
        let Region::Box { center, half_size } = &instance.region else {
            panic!("not a box")
        };
        let (u, v) = (self.frame.proj_u[i], self.frame.proj_v[i]);
        (0.0..=1.0).contains(&u)
            && (0.0..=1.0).contains(&v)
            && (u - center.0).abs() <= half_size.0
            && (v - center.1).abs() <= half_size.1
    }

    /// Label the points with the rule.
    pub fn paint(&mut self) {
        let floor = self.floor.floor();
        RadiusPainter::default().paint(
            &mut self.frame,
            &self.instances,
            &Isometry3::identity(),
            floor.as_ref(),
        );
    }

    /// Number of points on `part` labelled as a person.
    pub fn people(&self, part: Part) -> usize {
        (0..self.points.len())
            .filter(|&i| self.parts[i] == part && self.frame.vision_class[i] == PERSON)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Paint `scene` and check the points labelled as a person on the person,
    /// on the other objects and on the floor, each within 5% of the number
    /// expected.
    fn check(name: &str, scene: Scene, expected: [usize; 3]) {
        let mut cloud = scene.cast();
        cloud.paint();
        for (part, expected) in [Part::Person, Part::Other, Part::Floor]
            .into_iter()
            .zip(expected)
        {
            let labelled = cloud.people(part);
            assert!(
                labelled.abs_diff(expected) * 20 <= expected,
                "{name}: {labelled} points of {part:?} labelled, expected {expected}"
            );
        }
    }

    // The expected numbers count the visible points of each object that are
    // 0.10 to 2.2 m above the floor transform's floor and within 0.5 m of a
    // centre 0.147 m in front of the person's axis: the median of the visible
    // half of a cylinder of radius 0.17 m.

    #[test]
    fn objects_a_step_away_from_a_person_are_not_labelled() {
        check("chair", Scene::chair_beside(0.30), [1046, 0, 0]);
        check("wall", Scene::wall_behind(0.30), [1046, 0, 0]);
    }

    #[test]
    fn unlabelled_objects_that_touch_a_person_are_labelled_out_to_the_radius() {
        check("chair", Scene::chair_beside(0.08), [1046, 578, 0]);
        check("wall", Scene::wall_behind(0.10), [1046, 430, 0]);
        check("doorway", Scene::doorway(), [1046, 630, 0]);
        check("second person", Scene::second_person(), [1046, 900, 0]);
    }

    #[test]
    fn a_detected_chair_that_touches_a_person_keeps_its_label() {
        let mut cloud = Scene::detected_chair_beside(0.03).cast();
        let before = cloud.frame.vision_class.clone();
        cloud.paint();
        let chair = (0..cloud.points.len())
            .filter(|&i| cloud.parts[i] == Part::Other && before[i] == CHAIR);
        let (inside, outside): (Vec<_>, Vec<_>) =
            chair.partition(|&i| cloud.is_in(&cloud.instances[0], i));
        let in_reach = |&&i: &&usize| {
            let [x, y, z] = cloud.points[i];
            z > 0.12 && (x - 2.353).hypot(y) < 0.48
        };
        assert!(outside.iter().filter(in_reach).count() > 500);
        for i in outside {
            assert_eq!(
                (cloud.frame.vision_class[i], cloud.frame.instance_id[i]),
                (CHAIR, 2)
            );
        }
        assert!(cloud.people(Part::Other) <= inside.len() && inside.len() < 30);
    }

    #[test]
    fn a_floor_that_is_too_high_labels_the_floor_and_a_chair_a_step_away() {
        for error in [0.12, 0.475] {
            let scene = Scene::chair_beside(0.30).with_floor(FloorPose::TooHigh(error));
            check("too high", scene, [1123, 151, 330]);
        }
        let scene = Scene::chair_beside(0.30).with_floor(FloorPose::TooHigh(0.05));
        check("a little too high", scene, [1123, 0, 0]);
    }

    #[test]
    fn a_floor_that_rises_labels_the_floor_and_a_chair_a_step_away() {
        let scene = Scene::chair_beside(0.30).with_floor(FloorPose::Rising(2.5));
        check("rising", scene, [1123, 151, 104]);
    }

    #[test]
    fn a_post_in_front_of_a_person_takes_the_label_beyond_the_radius() {
        check("0.3 m", Scene::post_before(0.3), [248, 175, 0]);
        check("0.6 m", Scene::post_before(0.6), [0, 243, 0]);
        check("1.0 m", Scene::post_before(1.0), [0, 270, 0]);
    }

    fn quantile(mut values: Vec<f32>, q: f32) -> f32 {
        values.sort_by(f32::total_cmp);
        let rank = q * (values.len() - 1) as f32;
        let (low, high) = (values[rank as usize], values[rank.ceil() as usize]);
        low + (high - low) * rank.fract()
    }

    /// Centre along the floor of the object in the box of `instance`.
    fn centre(cloud: &Cloud, instance: &Instance) -> Option<[f32; 2]> {
        let range = |i: usize| {
            let [x, y, z] = cloud.points[i];
            x.hypot(y).hypot(z - SENSOR_HEIGHT)
        };
        let candidates: Vec<usize> = (0..cloud.points.len())
            .filter(|&i| cloud.is_in(instance, i) && (0.10..=2.2).contains(&cloud.points[i][2]))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let limit = quantile(candidates.iter().map(|&i| range(i)).collect(), 0.15) + 0.5;
        let core = candidates.into_iter().filter(|&i| range(i) < limit);
        let core: Vec<[f32; 3]> = core.map(|i| cloud.points[i]).collect();
        Some([0, 1].map(|k| quantile(core.iter().map(|p| p[k]).collect(), 0.5)))
    }

    /// A person among random objects, with two detections of random boxes.
    fn random_cloud(random: &mut Random, floor: FloorPose) -> Cloud {
        let (x, y) = (random.within(1.5, 5.0), random.within(-1.0, 1.0));
        let mut scene = Scene::person_at(x, y).with_floor(floor);
        for _ in 0..4 {
            let (cx, cy) = (x + random.within(-0.6, 0.9), y + random.within(-0.8, 0.8));
            let (w, d) = (random.within(0.03, 0.4), random.within(0.03, 0.4));
            let shape = Shape::Block(
                [cx.max(0.6 + w) - w, cy - d, 0.0],
                [cx.max(0.6 + w) + w, cy + d, random.within(0.3, 2.4)],
            );
            scene = scene.other(shape);
        }
        scene.detected = random.within(0.0, 1.0) < 0.7;
        scene.seed = random.0;
        scene.stride = 2;
        let mut cloud = scene.cast();
        let shifted = [1, 3].map(|id| {
            let mut instance = cloud.instance(Part::Person, random.within(0.6, 1.5));
            if let Region::Box { center, .. } = &mut instance.region {
                center.0 += random.within(-0.05, 0.05);
                center.1 += random.within(-0.1, 0.1);
            }
            instance.instance_id = id;
            instance
        });
        cloud.instances = shifted.into();
        cloud
    }

    #[test]
    fn without_a_floor_only_points_in_a_box_change_and_no_label_is_added() {
        let mut random = Random(7);
        let (mut trimmed, mut labelled) = (0, 0);
        for _ in 0..100 {
            let mut cloud = random_cloud(&mut random, FloorPose::Unknown);
            let before = cloud.frame.vision_class.clone();
            cloud.paint();
            for (i, &old) in before.iter().enumerate() {
                let in_a_box = cloud.instances.iter().any(|b| cloud.is_in(b, i));
                let new = cloud.frame.vision_class[i];
                if new == PERSON {
                    assert!(in_a_box);
                    labelled += 1;
                } else {
                    assert_eq!(new, old);
                    trimmed += in_a_box as usize;
                }
            }
        }
        assert!(trimmed > 1000 && labelled > 1000, "{trimmed} {labelled}");
    }

    #[test]
    fn filled_points_had_no_class_and_every_label_is_within_the_radius() {
        let mut random = Random(11);
        let (mut filled, mut kept) = (0, 0);
        for _ in 0..100 {
            let mut cloud = random_cloud(&mut random, EXACT);
            let before = cloud.frame.vision_class.clone();
            cloud.paint();
            let centres: Vec<_> = cloud.instances.iter().map(|b| centre(&cloud, b)).collect();
            let within = |i: usize, k: usize| {
                let [x, y, z] = cloud.points[i];
                (0.0999..=2.2001).contains(&z)
                    && centres[k].is_some_and(|[cx, cy]| (x - cx).hypot(y - cy) <= 0.501)
            };
            for (i, &old) in before.iter().enumerate() {
                if cloud.frame.vision_class[i] != PERSON {
                    assert_eq!(cloud.frame.vision_class[i], old);
                    kept += (old != UNCLASSIFIED && (within(i, 0) || within(i, 1))) as usize;
                    continue;
                }
                let k = (cloud.frame.instance_id[i] == 3) as usize;
                assert!(within(i, k), "{:?} from {:?}", cloud.points[i], centres[k]);
                if !cloud.instances.iter().any(|b| cloud.is_in(b, i)) {
                    assert_eq!(old, UNCLASSIFIED);
                    filled += 1;
                }
            }
        }
        assert!(filled > 1000 && kept > 1000, "{filled} {kept}");
    }
}
