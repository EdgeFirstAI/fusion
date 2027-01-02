// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

use edgefirst_schemas::builtin_interfaces::Time;
use edgefirst_schemas::sensor_msgs::{point_field, PointCloud2, PointFieldView};
use log::warn;
use tracing::instrument;

use crate::args::PCDSource;
use crate::mask::UNCLASSIFIED;
use crate::{FUSION_CLASS, INSTANCE_ID, REFLECT, TRACK_ID, VISION_CLASS};

/// Owned timestamp and frame_id extracted from a buffer-backed PCD header.
#[derive(Debug, Clone)]
pub struct CloudHeader {
    pub stamp: Time,
    pub frame_id: String,
}

/// Structure-of-Arrays representation of a point cloud frame with fusion
/// annotations. All vectors are parallel and indexed by point index.
pub struct FusionFrame {
    pub len: usize,
    // Core geometry (from input PCD)
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    // Reflectivity from input (0 if it has no UINT8 reflect field)
    pub reflect: Vec<u8>,
    // Cluster IDs from input (empty if no clustering)
    pub cluster_id: Vec<u32>,
    // Projection results (filled by transform_and_project_points)
    pub proj_u: Vec<f32>,
    pub proj_v: Vec<f32>,
    // Fusion results (filled by fusion algorithms)
    pub vision_class: Vec<u8>,
    pub fusion_class: Vec<u8>,
    pub instance_id: Vec<u16>,
    pub track_id: Vec<u32>,
    // Labels for the outputs built from whole objects, when they differ from
    // vision_class and instance_id
    object_labels: Option<LabelBuffers>,
    // Buffers that set_aside_object_labels uses
    spare_labels: LabelBuffers,
}

/// Class and instance of every point.
pub type LabelBuffers = (Vec<u8>, Vec<u16>);

impl FusionFrame {
    /// Create a new frame with pre-allocated capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            len: 0,
            x: Vec::with_capacity(capacity),
            y: Vec::with_capacity(capacity),
            z: Vec::with_capacity(capacity),
            reflect: vec![0; capacity],
            cluster_id: Vec::new(),
            proj_u: Vec::new(),
            proj_v: Vec::new(),
            vision_class: vec![UNCLASSIFIED; capacity],
            fusion_class: vec![UNCLASSIFIED; capacity],
            instance_id: vec![0; capacity],
            track_id: vec![0; capacity],
            object_labels: None,
            spare_labels: LabelBuffers::default(),
        }
    }

    /// Move the class and instance of every point to `object_labels`, leaving
    /// every point with no class, instance or track.
    pub fn set_aside_object_labels(&mut self) {
        let (mut classes, mut instances) = std::mem::take(&mut self.spare_labels);
        classes.clear();
        classes.resize(self.vision_class.len(), UNCLASSIFIED);
        instances.clear();
        instances.resize(self.instance_id.len(), 0);
        self.object_labels = Some((
            std::mem::replace(&mut self.vision_class, classes),
            std::mem::replace(&mut self.instance_id, instances),
        ));
        self.track_id.fill(0);
    }

    /// Give the frame buffers for [`Self::set_aside_object_labels`] to use.
    pub fn lend_label_buffers(&mut self, buffers: LabelBuffers) {
        self.spare_labels = buffers;
    }

    /// Take buffers to lend to the next frame: the labels set aside, or else
    /// the buffers lent to this one.
    pub fn take_label_buffers(&mut self) -> LabelBuffers {
        self.object_labels
            .take()
            .unwrap_or_else(|| std::mem::take(&mut self.spare_labels))
    }

    /// Class and instance of every point for the 3D boxes and the occupancy
    /// grid: the labels last set aside, or else the point's own.
    pub fn object_labels(&self) -> (&[u8], &[u16]) {
        match &self.object_labels {
            Some((classes, instances)) => (classes, instances),
            None => (&self.vision_class, &self.instance_id),
        }
    }

    /// Returns true if the input PCD had cluster_id fields.
    pub fn has_clusters(&self) -> bool {
        !self.cluster_id.is_empty()
    }
}

/// Resolved byte offsets for fields within a single point record.
struct FieldOffsets {
    x: usize,
    y: usize,
    z: usize,
    cluster_id: Option<usize>,
    reflect: Option<usize>,
}

/// Scan `PointCloud2.fields` once to find byte offsets for known fields.
fn resolve_offsets(fields: &[PointFieldView<'_>]) -> FieldOffsets {
    let mut offsets = FieldOffsets {
        x: 0,
        y: 4,
        z: 8,
        cluster_id: None,
        reflect: None,
    };
    for f in fields {
        match f.name {
            "x" => offsets.x = f.offset as usize,
            "y" => offsets.y = f.offset as usize,
            "z" => offsets.z = f.offset as usize,
            "cluster_id" => offsets.cluster_id = Some(f.offset as usize),
            REFLECT if f.datatype == point_field::UINT8 && f.count == 1 => {
                offsets.reflect = Some(f.offset as usize)
            }
            _ => {}
        }
    }
    offsets
}

/// Read an f32 from a byte slice at the given offset using the appropriate
/// endianness.
#[inline(always)]
fn read_f32(data: &[u8], offset: usize, big_endian: bool) -> f32 {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
    if big_endian {
        f32::from_be_bytes(bytes)
    } else {
        f32::from_le_bytes(bytes)
    }
}

/// Read a u32 from a byte slice at the given offset using the appropriate
/// endianness.
#[inline(always)]
fn read_u32(data: &[u8], offset: usize, big_endian: bool) -> u32 {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
    if big_endian {
        u32::from_be_bytes(bytes)
    } else {
        u32::from_le_bytes(bytes)
    }
}

/// Parse a PointCloud2 message into a FusionFrame using branchless
/// offset-based gather. Field offsets are resolved once, then each point
/// is read with a stride loop — no per-field string matching.
///
/// Points are read in row-major order, so frame point `i` is source point
/// `row * width + col`. Rows start every `row_step` bytes; a `row_step`
/// smaller than `width * point_step` is treated as `width * point_step`.
///
/// `reflect` is read from a `UINT8` field of that name with a count of 1 and
/// an offset inside `point_step`, and is 0 for every point when the cloud has
/// no such field.
///
/// # Errors
///
/// Returns an error when `point_step` is too small for x, y, z or cluster_id,
/// or when `data` is shorter than `height` rows of `width` points.
#[instrument(skip_all)]
pub fn parse_pcd<B: AsRef<[u8]>>(pcd: &PointCloud2<B>) -> Result<FusionFrame, String> {
    let fields = pcd.fields();
    let mut offsets = resolve_offsets(&fields);
    let stride = pcd.point_step() as usize;
    offsets.reflect = offsets.reflect.filter(|&offset| offset < stride);
    let width = pcd.width() as usize;
    let height = pcd.height() as usize;
    let data = pcd.data();
    let be = pcd.is_bigendian();
    let has_cid = offsets.cluster_id.is_some();

    let field_end = [offsets.x, offsets.y, offsets.z]
        .into_iter()
        .chain(offsets.cluster_id)
        .max()
        .unwrap_or(0)
        + 4;
    let n = width
        .checked_mul(height)
        .ok_or("point cloud width x height overflows")?;
    if n > 0 && stride < field_end {
        return Err(format!(
            "point cloud point_step {stride} is smaller than its fields ({field_end} bytes)"
        ));
    }
    let row_len = width
        .checked_mul(stride)
        .ok_or("point cloud row length overflows")?;
    let row_step = (pcd.row_step() as usize).max(row_len);
    let needed = match height.checked_sub(1) {
        Some(rows) if n > 0 => rows
            .checked_mul(row_step)
            .and_then(|v| v.checked_add(row_len))
            .ok_or("point cloud size overflows")?,
        _ => 0,
    };
    if needed > data.len() {
        return Err(format!(
            "point cloud {height}x{width} needs {needed} bytes, data has {}",
            data.len()
        ));
    }

    let mut frame = FusionFrame::new(n);
    if has_cid {
        frame.cluster_id.reserve(n);
    }

    for i in 0..n {
        let base = (i / width) * row_step + (i % width) * stride;
        frame.x.push(read_f32(data, base + offsets.x, be));
        frame.y.push(read_f32(data, base + offsets.y, be));
        frame.z.push(read_f32(data, base + offsets.z, be));
        if let Some(cid_off) = offsets.cluster_id {
            frame.cluster_id.push(read_u32(data, base + cid_off, be));
        }
        if let Some(reflect_off) = offsets.reflect {
            frame.reflect[i] = data[base + reflect_off];
        }
    }
    frame.len = n;
    Ok(frame)
}

fn pf(name: &'static str, offset: u32, datatype: u8) -> PointFieldView<'static> {
    PointFieldView {
        name,
        offset,
        datatype,
        count: 1,
    }
}

fn build_pcd(
    header: &CloudHeader,
    width: u32,
    fields: &[PointFieldView<'_>],
    point_step: u32,
    data: &[u8],
) -> PointCloud2<Vec<u8>> {
    PointCloud2::builder()
        .stamp(header.stamp)
        .frame_id(header.frame_id.as_str())
        .height(1)
        .width(width)
        .fields(fields)
        .is_bigendian(false)
        .point_step(point_step)
        .row_step(data.len() as u32)
        .data(data)
        .is_dense(true)
        .build()
        .expect("valid PointCloud2")
}

/// Classes point layout: x(f32) y(f32) z(f32) fusion_class(u8)
/// vision_class(u8) instance_id(u16) = 16 bytes/point, then reflect(u8) =
/// 17 bytes/point for LiDAR.
const CLASSES_POINT_STEP: usize = 16;

/// Build the PointField descriptors for the classes layout.
fn classes_fields() -> [PointFieldView<'static>; 7] {
    [
        pf("x", 0, point_field::FLOAT32),
        pf("y", 4, point_field::FLOAT32),
        pf("z", 8, point_field::FLOAT32),
        pf(FUSION_CLASS, 12, point_field::UINT8),
        pf(VISION_CLASS, 13, point_field::UINT8),
        pf(INSTANCE_ID, 14, point_field::UINT16),
        pf(REFLECT, 16, point_field::UINT8),
    ]
}

/// Late-fusion point layout: x(f32) y(f32) z(f32) vision_class(u16)
/// instance_id(u16) track_id(u32) = 20 bytes/point, then reflect(u8) =
/// 21 bytes/point for LiDAR.
const LATE_FUSION_POINT_STEP: usize = 20;

/// Build the PointField descriptors for the late-fusion layout.
fn late_fusion_fields() -> [PointFieldView<'static>; 7] {
    [
        pf("x", 0, point_field::FLOAT32),
        pf("y", 4, point_field::FLOAT32),
        pf("z", 8, point_field::FLOAT32),
        pf(VISION_CLASS, 12, point_field::UINT16),
        pf(INSTANCE_ID, 14, point_field::UINT16),
        pf(TRACK_ID, 16, point_field::UINT32),
        pf(REFLECT, 20, point_field::UINT8),
    ]
}

/// Serialize points whose last field is `reflect` at offset `reflect_offset`.
/// Sources other than LiDAR omit that field and have a point step of
/// `reflect_offset`. `write_point` fills the bytes before `reflect` of the
/// point at the given index.
fn serialize_points(
    frame: &FusionFrame,
    header: &CloudHeader,
    source: PCDSource,
    fields: &[PointFieldView<'_>],
    reflect_offset: usize,
    write_point: impl Fn(usize, &mut [u8]),
) -> PointCloud2<Vec<u8>> {
    let has_reflect = source == PCDSource::Lidar;
    let (fields, step) = if has_reflect {
        (fields, reflect_offset + 1)
    } else {
        (&fields[..fields.len() - 1], reflect_offset)
    };
    let mut data = vec![0u8; frame.len * step];

    for (i, point) in data.chunks_exact_mut(step).enumerate() {
        write_point(i, point);
        if has_reflect {
            point[reflect_offset] = frame.reflect[i];
        }
    }

    build_pcd(header, frame.len as u32, fields, step as u32, &data)
}

/// Serialize late-fusion output: x y z vision_class(u16) instance_id(u16)
/// track_id(u32), 20 bytes/point, and for `PCDSource::Lidar` reflect(u8),
/// 21 bytes/point. `track_id` is 0 for untracked points.
/// Used when no fusion model is active (no fusion_class field).
#[instrument(skip_all)]
pub fn serialize_late_fusion(
    frame: &FusionFrame,
    header: &CloudHeader,
    source: PCDSource,
) -> PointCloud2<Vec<u8>> {
    serialize_points(
        frame,
        header,
        source,
        &late_fusion_fields(),
        LATE_FUSION_POINT_STEP,
        |i, point| {
            point[0..4].copy_from_slice(&frame.x[i].to_le_bytes());
            point[4..8].copy_from_slice(&frame.y[i].to_le_bytes());
            point[8..12].copy_from_slice(&frame.z[i].to_le_bytes());
            point[12..14].copy_from_slice(&(frame.vision_class[i] as u16).to_le_bytes());
            point[14..16].copy_from_slice(&frame.instance_id[i].to_le_bytes());
            point[16..20].copy_from_slice(&frame.track_id[i].to_le_bytes());
        },
    )
}

/// Serialize the output used when a fusion model is active.
///
/// Layout per point: x(f32) y(f32) z(f32) fusion_class(u8) vision_class(u8)
/// instance_id(u16), 16 bytes/point, and for `PCDSource::Lidar` reflect(u8),
/// 17 bytes/point.
#[instrument(skip_all)]
pub fn serialize_classes(
    frame: &FusionFrame,
    header: &CloudHeader,
    source: PCDSource,
) -> PointCloud2<Vec<u8>> {
    serialize_points(
        frame,
        header,
        source,
        &classes_fields(),
        CLASSES_POINT_STEP,
        |i, point| {
            point[0..4].copy_from_slice(&frame.x[i].to_le_bytes());
            point[4..8].copy_from_slice(&frame.y[i].to_le_bytes());
            point[8..12].copy_from_slice(&frame.z[i].to_le_bytes());
            point[12] = frame.fusion_class[i];
            point[13] = frame.vision_class[i];
            point[14..16].copy_from_slice(&frame.instance_id[i].to_le_bytes());
        },
    )
}

/// Serialize a FusionFrame for the occupancy grid topic. Uses the same
/// field layout as the legacy format for backward compatibility with grid
/// consumers: x y z cluster_id fusion_class vision_class instance_id track_id
/// (24 bytes/point).
#[instrument(skip_all)]
pub fn serialize_grid(frame: &FusionFrame, header: &CloudHeader) -> PointCloud2<Vec<u8>> {
    let n = frame.len;
    let step = 24usize;
    let mut data = vec![0u8; n * step];

    for i in 0..n {
        let base = i * step;
        data[base..base + 4].copy_from_slice(&frame.x[i].to_le_bytes());
        data[base + 4..base + 8].copy_from_slice(&frame.y[i].to_le_bytes());
        data[base + 8..base + 12].copy_from_slice(&frame.z[i].to_le_bytes());
        let cid = if i < frame.cluster_id.len() {
            frame.cluster_id[i]
        } else {
            0
        };
        data[base + 12..base + 16].copy_from_slice(&cid.to_le_bytes());
        data[base + 16] = frame.fusion_class[i];
        data[base + 17] = frame.vision_class[i];
        data[base + 18..base + 20].copy_from_slice(&frame.instance_id[i].to_le_bytes());
        data[base + 20..base + 24].copy_from_slice(&frame.track_id[i].to_le_bytes());
    }

    build_pcd(header, n as u32, &grid_fields(), 24, &data)
}

/// Build the PointField descriptors for the grid/legacy format.
fn grid_fields() -> [PointFieldView<'static>; 8] {
    [
        pf("x", 0, point_field::FLOAT32),
        pf("y", 4, point_field::FLOAT32),
        pf("z", 8, point_field::FLOAT32),
        pf("cluster_id", 12, point_field::UINT32),
        pf(FUSION_CLASS, 16, point_field::UINT8),
        pf(VISION_CLASS, 17, point_field::UINT8),
        pf(INSTANCE_ID, 18, point_field::UINT16),
        pf(TRACK_ID, 20, point_field::UINT32),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_header() -> CloudHeader {
        CloudHeader {
            stamp: Time { sec: 0, nanosec: 0 },
            frame_id: "test".to_string(),
        }
    }

    /// Build a PointCloud2 with xyz + optional cluster_id fields, little-endian.
    fn make_input_pcd(
        points: &[(f32, f32, f32)],
        cluster_ids: Option<&[u32]>,
    ) -> PointCloud2<Vec<u8>> {
        let has_cid = cluster_ids.is_some();
        let point_step: u32 = if has_cid { 16 } else { 12 };
        let n = points.len();
        let mut data = vec![0u8; n * point_step as usize];

        for (i, (x, y, z)) in points.iter().enumerate() {
            let base = i * point_step as usize;
            data[base..base + 4].copy_from_slice(&x.to_le_bytes());
            data[base + 4..base + 8].copy_from_slice(&y.to_le_bytes());
            data[base + 8..base + 12].copy_from_slice(&z.to_le_bytes());
            if let Some(cids) = cluster_ids {
                data[base + 12..base + 16].copy_from_slice(&cids[i].to_le_bytes());
            }
        }

        let xyz = [
            pf("x", 0, point_field::FLOAT32),
            pf("y", 4, point_field::FLOAT32),
            pf("z", 8, point_field::FLOAT32),
        ];
        let with_cid = [
            pf("x", 0, point_field::FLOAT32),
            pf("y", 4, point_field::FLOAT32),
            pf("z", 8, point_field::FLOAT32),
            pf("cluster_id", 12, point_field::UINT32),
        ];
        let fields: &[PointFieldView] = if has_cid { &with_cid } else { &xyz };
        let header = test_header();
        let built = build_pcd(&header, n as u32, fields, point_step, &data);
        PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip")
    }

    #[test]
    fn parse_pcd_skips_row_padding() {
        let (width, height, point_step, row_step) = (2usize, 2usize, 12usize, 36usize);
        let mut data = vec![0xFFu8; height * row_step];
        for row in 0..height {
            for col in 0..width {
                let base = row * row_step + col * point_step;
                let v = (row * width + col) as f32;
                data[base..base + 4].copy_from_slice(&v.to_le_bytes());
                data[base + 4..base + 8].copy_from_slice(&(v + 0.5).to_le_bytes());
                data[base + 8..base + 12].copy_from_slice(&(-v).to_le_bytes());
            }
        }
        let header = test_header();
        let built = PointCloud2::builder()
            .stamp(header.stamp)
            .frame_id(header.frame_id.as_str())
            .height(height as u32)
            .width(width as u32)
            .fields(&[
                pf("x", 0, point_field::FLOAT32),
                pf("y", 4, point_field::FLOAT32),
                pf("z", 8, point_field::FLOAT32),
            ])
            .is_bigendian(false)
            .point_step(point_step as u32)
            .row_step(row_step as u32)
            .data(&data)
            .is_dense(true)
            .build()
            .expect("valid PointCloud2");
        let pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");

        let frame = parse_pcd(&pcd).expect("valid point cloud");

        assert_eq!(frame.len, 4);
        assert_eq!(frame.x, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(frame.y, vec![0.5, 1.5, 2.5, 3.5]);
        assert_eq!(frame.z, vec![0.0, -1.0, -2.0, -3.0]);
    }

    #[test]
    fn parse_pcd_rejects_short_data() {
        let mut pcd = make_input_pcd(&[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], None);
        let header = test_header();
        let short = pcd.data()[..20].to_vec();
        let built = build_pcd(
            &header,
            2,
            &[
                pf("x", 0, point_field::FLOAT32),
                pf("y", 4, point_field::FLOAT32),
                pf("z", 8, point_field::FLOAT32),
            ],
            12,
            &short,
        );
        pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");
        assert!(parse_pcd(&pcd).is_err());
    }

    #[test]
    fn parse_pcd_rejects_oversized_row_step() {
        let header = test_header();
        let data = vec![0u8; 48];
        let built = PointCloud2::builder()
            .stamp(header.stamp)
            .frame_id(header.frame_id.as_str())
            .height(2)
            .width(2)
            .fields(&[
                pf("x", 0, point_field::FLOAT32),
                pf("y", 4, point_field::FLOAT32),
                pf("z", 8, point_field::FLOAT32),
            ])
            .is_bigendian(false)
            .point_step(12)
            .row_step(u32::MAX)
            .data(&data)
            .is_dense(true)
            .build()
            .expect("valid PointCloud2");
        let pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");
        assert!(parse_pcd(&pcd).is_err());
    }

    #[test]
    fn parse_pcd_rejects_point_step_smaller_than_fields() {
        let header = test_header();
        let built = build_pcd(
            &header,
            2,
            &[
                pf("x", 0, point_field::FLOAT32),
                pf("y", 4, point_field::FLOAT32),
                pf("z", 8, point_field::FLOAT32),
            ],
            8,
            &[0u8; 64],
        );
        let pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");
        assert!(parse_pcd(&pcd).is_err());
    }

    #[test]
    fn parse_pcd_xyz_only() {
        let pcd = make_input_pcd(&[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], None);
        let frame = parse_pcd(&pcd).expect("valid point cloud");
        assert_eq!(frame.len, 2);
        assert_eq!(frame.x, vec![1.0, 4.0]);
        assert_eq!(frame.y, vec![2.0, 5.0]);
        assert_eq!(frame.z, vec![3.0, 6.0]);
        assert!(!frame.has_clusters());
    }

    #[test]
    fn parse_pcd_with_cluster_ids() {
        let pcd = make_input_pcd(&[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], Some(&[10, 20]));
        let frame = parse_pcd(&pcd).expect("valid point cloud");
        assert_eq!(frame.len, 2);
        assert!(frame.has_clusters());
        assert_eq!(frame.cluster_id, vec![10, 20]);
    }

    #[test]
    fn serialize_classes_roundtrip() {
        let mut frame = FusionFrame::new(2);
        frame.x = vec![1.5, 4.0];
        frame.y = vec![2.5, 5.0];
        frame.z = vec![3.5, 6.0];
        frame.fusion_class = vec![9, 4];
        frame.vision_class = vec![5, 2];
        frame.instance_id = vec![100, 99];
        frame.track_id = vec![5555, 2000];
        frame.len = 2;

        let header = test_header();
        let pcd = serialize_classes(&frame, &header, PCDSource::Radar);
        let data = pcd.data();

        assert_eq!(pcd.point_step(), 16);
        assert_eq!(pcd.width(), 2);
        assert_eq!(data.len(), 32);

        // Point 0
        let val = f32::from_le_bytes(data[0..4].try_into().unwrap());
        assert_eq!(val, 1.5);
        let val = f32::from_le_bytes(data[4..8].try_into().unwrap());
        assert_eq!(val, 2.5);
        let val = f32::from_le_bytes(data[8..12].try_into().unwrap());
        assert_eq!(val, 3.5);
        assert_eq!(data[12], 9); // fusion_class
        assert_eq!(data[13], 5); // vision_class
        let val = u16::from_le_bytes(data[14..16].try_into().unwrap());
        assert_eq!(val, 100); // instance_id

        // Point 1
        let val = f32::from_le_bytes(data[16..20].try_into().unwrap());
        assert_eq!(val, 4.0);
        assert_eq!(data[28], 4); // fusion_class
        assert_eq!(data[29], 2); // vision_class
    }

    #[test]
    fn serialize_late_fusion_roundtrip() {
        let mut frame = FusionFrame::new(2);
        frame.x = vec![1.5, 4.0];
        frame.y = vec![2.5, 5.0];
        frame.z = vec![3.5, 6.0];
        frame.vision_class = vec![5, 200];
        frame.instance_id = vec![100, 99];
        frame.track_id = vec![0xDEAD_BEEF, 42];
        frame.len = 2;

        let header = test_header();
        let pcd = serialize_late_fusion(&frame, &header, PCDSource::Radar);
        let data = pcd.data();
        let fields = pcd.fields();

        assert_eq!(pcd.point_step(), 20);
        assert_eq!(pcd.width(), 2);
        assert_eq!(data.len(), 40);
        assert_eq!(fields.len(), 6);
        assert_eq!(fields[3].name, "vision_class");
        assert_eq!(fields[3].datatype, point_field::UINT16);
        assert_eq!(fields[5].name, "track_id");
        assert_eq!(fields[5].datatype, point_field::UINT32);
        assert_eq!(fields[5].offset, 16);

        // Point 0
        assert_eq!(f32::from_le_bytes(data[0..4].try_into().unwrap()), 1.5);
        assert_eq!(u16::from_le_bytes(data[12..14].try_into().unwrap()), 5);
        assert_eq!(u16::from_le_bytes(data[14..16].try_into().unwrap()), 100);
        assert_eq!(
            u32::from_le_bytes(data[16..20].try_into().unwrap()),
            0xDEAD_BEEF
        );

        // Point 1
        assert_eq!(f32::from_le_bytes(data[20..24].try_into().unwrap()), 4.0);
        assert_eq!(u16::from_le_bytes(data[32..34].try_into().unwrap()), 200);
        assert_eq!(u16::from_le_bytes(data[34..36].try_into().unwrap()), 99);
        assert_eq!(u32::from_le_bytes(data[36..40].try_into().unwrap()), 42);
    }

    #[test]
    fn serialize_late_fusion_layout_is_independent_of_tracks() {
        let header = test_header();
        let mut untracked = FusionFrame::new(3);
        untracked.x = vec![1.0, 2.0, 3.0];
        untracked.y = vec![0.0; 3];
        untracked.z = vec![0.0; 3];
        untracked.len = 3;
        let mut tracked = FusionFrame::new(3);
        tracked.x = untracked.x.clone();
        tracked.y = untracked.y.clone();
        tracked.z = untracked.z.clone();
        tracked.track_id = vec![0, 7, 0];
        tracked.len = 3;

        let a = serialize_late_fusion(&untracked, &header, PCDSource::Radar);
        let b = serialize_late_fusion(&tracked, &header, PCDSource::Radar);

        assert_eq!(a.point_step(), b.point_step());
        assert_eq!(layout(&a), layout(&b));
        let data = a.data();
        for i in 0..3 {
            let off = i * 20 + 16;
            assert_eq!(
                u32::from_le_bytes(data[off..off + 4].try_into().unwrap()),
                0
            );
        }
    }

    #[test]
    fn serialize_grid_preserves_all_fields() {
        let mut frame = FusionFrame::new(1);
        frame.x = vec![1.5];
        frame.y = vec![2.5];
        frame.z = vec![3.5];
        frame.cluster_id = vec![7];
        frame.fusion_class = vec![9];
        frame.vision_class = vec![5];
        frame.instance_id = vec![100];
        frame.track_id = vec![5555];
        frame.len = 1;

        let header = test_header();
        let pcd = serialize_grid(&frame, &header);
        let buf = pcd.data();

        assert_eq!(pcd.point_step(), 24);
        assert_eq!(buf.len(), 24);

        assert_eq!(f32::from_le_bytes(buf[0..4].try_into().unwrap()), 1.5);
        assert_eq!(f32::from_le_bytes(buf[4..8].try_into().unwrap()), 2.5);
        assert_eq!(f32::from_le_bytes(buf[8..12].try_into().unwrap()), 3.5);
        assert_eq!(u32::from_le_bytes(buf[12..16].try_into().unwrap()), 7);
        assert_eq!(buf[16], 9); // fusion_class
        assert_eq!(buf[17], 5); // vision_class
        assert_eq!(u16::from_le_bytes(buf[18..20].try_into().unwrap()), 100);
        assert_eq!(u32::from_le_bytes(buf[20..24].try_into().unwrap()), 5555);
    }

    const POINTS: [(f32, f32, f32); 3] = [(1.0, -0.5, 0.25), (4.0, 5.0, 6.0), (-7.0, 8.5, -9.0)];

    fn stamped_header() -> CloudHeader {
        CloudHeader {
            stamp: Time {
                sec: 1_700_000_000,
                nanosec: 123_456_789,
            },
            frame_id: "lidar".to_string(),
        }
    }

    /// Build a PointCloud2 of `POINTS` with x, y, z, an optional cluster_id and
    /// then `extra`, whose value for point `i` is the bytes `extra_data[i]`.
    fn make_input_with_extra(
        cluster_ids: Option<[u32; 3]>,
        extra: (&'static str, u8, u32),
        extra_data: [&[u8]; 3],
    ) -> PointCloud2<Vec<u8>> {
        let mut fields = vec![
            pf("x", 0, point_field::FLOAT32),
            pf("y", 4, point_field::FLOAT32),
            pf("z", 8, point_field::FLOAT32),
        ];
        let mut step = 12;
        if cluster_ids.is_some() {
            fields.push(pf("cluster_id", 12, point_field::UINT32));
            step = 16;
        }
        let (name, datatype, count) = extra;
        fields.push(PointFieldView {
            name,
            offset: step,
            datatype,
            count,
        });
        step += extra_data[0].len() as u32;

        let mut data = Vec::new();
        for (i, (x, y, z)) in POINTS.iter().enumerate() {
            for v in [x, y, z] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            if let Some(ids) = cluster_ids {
                data.extend_from_slice(&ids[i].to_le_bytes());
            }
            data.extend_from_slice(extra_data[i]);
        }
        let built = build_pcd(&stamped_header(), 3, &fields, step, &data);
        PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip")
    }

    fn make_reflect_input(cluster_ids: Option<[u32; 3]>) -> PointCloud2<Vec<u8>> {
        make_input_with_extra(
            cluster_ids,
            ("reflect", point_field::UINT8, 1),
            [&[0], &[128], &[255]],
        )
    }

    /// Read the UINT8 field `reflect` of every point through its descriptor.
    fn read_reflect(pcd: &PointCloud2<Vec<u8>>) -> Vec<u8> {
        let fields = pcd.fields();
        let field = fields
            .iter()
            .find(|f| f.name == "reflect")
            .expect("reflect field");
        assert_eq!(field.datatype, point_field::UINT8);
        assert_eq!(field.count, 1);
        let offset = field.offset as usize;
        pcd.data()
            .chunks_exact(pcd.point_step() as usize)
            .map(|p| p[offset])
            .collect()
    }

    fn layout(pcd: &PointCloud2<Vec<u8>>) -> Vec<(String, u32, u8, u32)> {
        pcd.fields()
            .iter()
            .map(|f| (f.name.to_string(), f.offset, f.datatype, f.count))
            .collect()
    }

    /// Fill the fusion results of a three-point frame with distinct values.
    fn annotate(frame: &mut FusionFrame) {
        frame.fusion_class = vec![2, 3, 4];
        frame.vision_class = vec![0, 5, 255];
        frame.instance_id = vec![3, 0x0102, 0];
        frame.track_id = vec![7, 0xDEAD_BEEF, 0];
    }

    #[test]
    fn lidar_reflect_matches_input_point_for_point() {
        let header = stamped_header();
        for cluster_ids in [None, Some([4, 0, 9])] {
            let pcd = make_reflect_input(cluster_ids);
            let frame = parse_pcd(&pcd).expect("valid point cloud");
            assert_eq!(frame.reflect, vec![0, 128, 255]);
            assert_eq!(frame.has_clusters(), cluster_ids.is_some());

            let late = serialize_late_fusion(&frame, &header, PCDSource::Lidar);
            let classes = serialize_classes(&frame, &header, PCDSource::Lidar);
            assert_eq!(read_reflect(&late), vec![0, 128, 255]);
            assert_eq!(read_reflect(&classes), vec![0, 128, 255]);
        }
    }

    #[test]
    fn reflect_is_read_from_each_padded_row() {
        let (width, height, point_step, row_step) = (2usize, 2usize, 13usize, 32usize);
        let mut data = vec![0xFFu8; height * row_step];
        for i in 0..width * height {
            let base = (i / width) * row_step + (i % width) * point_step;
            data[base..base + 12].fill(0);
            data[base + 12] = 10 + i as u8;
        }
        let built = PointCloud2::builder()
            .stamp(Time { sec: 0, nanosec: 0 })
            .frame_id("lidar")
            .height(height as u32)
            .width(width as u32)
            .fields(&[
                pf("x", 0, point_field::FLOAT32),
                pf("y", 4, point_field::FLOAT32),
                pf("z", 8, point_field::FLOAT32),
                pf("reflect", 12, point_field::UINT8),
            ])
            .is_bigendian(false)
            .point_step(point_step as u32)
            .row_step(row_step as u32)
            .data(&data)
            .is_dense(true)
            .build()
            .expect("valid PointCloud2");
        let pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");

        let frame = parse_pcd(&pcd).expect("valid point cloud");

        assert_eq!(frame.reflect, vec![10, 11, 12, 13]);
    }

    #[test]
    fn reflect_is_zero_without_a_single_uint8_field() {
        let header = stamped_header();
        let others = [
            ("intensity", point_field::UINT8, 1, 1),
            ("reflect", point_field::INT8, 1, 1),
            ("reflect", point_field::UINT16, 1, 2),
            ("reflect", point_field::UINT32, 1, 4),
            ("reflect", point_field::FLOAT32, 1, 4),
            ("reflect", point_field::UINT8, 2, 2),
        ];
        let mut inputs = vec![
            make_input_pcd(&POINTS, None),
            make_input_pcd(&POINTS, Some(&[4, 0, 9])),
        ];
        for (name, datatype, count, size) in others {
            let value = &[0x42u8; 4][..size];
            for cluster_ids in [None, Some([4, 0, 9])] {
                inputs.push(make_input_with_extra(
                    cluster_ids,
                    (name, datatype, count),
                    [value; 3],
                ));
            }
        }

        for pcd in inputs {
            let frame = parse_pcd(&pcd).expect("valid point cloud");
            assert_eq!(frame.reflect, vec![0; 3], "input {:?}", layout(&pcd));
            let late = serialize_late_fusion(&frame, &header, PCDSource::Lidar);
            let classes = serialize_classes(&frame, &header, PCDSource::Lidar);
            assert_eq!(read_reflect(&late), vec![0; 3]);
            assert_eq!(read_reflect(&classes), vec![0; 3]);
        }
    }

    #[test]
    fn reflect_is_zero_when_its_field_is_outside_point_step() {
        let header = stamped_header();
        let mut data = Vec::new();
        for v in POINTS.iter().flat_map(|(x, y, z)| [x, y, z]) {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for offset in [12, 13, u32::MAX] {
            let built = build_pcd(
                &header,
                3,
                &[
                    pf("x", 0, point_field::FLOAT32),
                    pf("y", 4, point_field::FLOAT32),
                    pf("z", 8, point_field::FLOAT32),
                    pf("reflect", offset, point_field::UINT8),
                ],
                12,
                &data,
            );
            let pcd = PointCloud2::from_cdr(built.into_cdr()).expect("PointCloud2 roundtrip");

            let frame = parse_pcd(&pcd).expect("valid point cloud");

            assert_eq!(frame.x, POINTS.map(|p| p.0));
            assert_eq!(frame.y, POINTS.map(|p| p.1));
            assert_eq!(frame.z, POINTS.map(|p| p.2));
            assert_eq!(frame.reflect, vec![0; 3]);
            let late = serialize_late_fusion(&frame, &header, PCDSource::Lidar);
            assert_eq!(read_reflect(&late), vec![0; 3]);
        }
    }

    #[test]
    fn radar_messages_have_no_reflect() {
        let header = stamped_header();
        let mut frame = parse_pcd(&make_reflect_input(Some([4, 0, 9]))).expect("valid point cloud");
        annotate(&mut frame);

        #[rustfmt::skip]
        let late_data = [
            0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0xBF, 0x00, 0x00, 0x80, 0x3E,
            0x00, 0x00, 0x03, 0x00, 0x07, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x80, 0x40, 0x00, 0x00, 0xA0, 0x40, 0x00, 0x00, 0xC0, 0x40,
            0x05, 0x00, 0x02, 0x01, 0xEF, 0xBE, 0xAD, 0xDE,
            0x00, 0x00, 0xE0, 0xC0, 0x00, 0x00, 0x08, 0x41, 0x00, 0x00, 0x10, 0xC1,
            0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let late_fields = [
            pf("x", 0, point_field::FLOAT32),
            pf("y", 4, point_field::FLOAT32),
            pf("z", 8, point_field::FLOAT32),
            pf("vision_class", 12, point_field::UINT16),
            pf("instance_id", 14, point_field::UINT16),
            pf("track_id", 16, point_field::UINT32),
        ];
        assert_eq!(
            serialize_late_fusion(&frame, &header, PCDSource::Radar).into_cdr(),
            build_pcd(&header, 3, &late_fields, 20, &late_data).into_cdr()
        );

        #[rustfmt::skip]
        let classes_data = [
            0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0xBF, 0x00, 0x00, 0x80, 0x3E,
            0x02, 0x00, 0x03, 0x00,
            0x00, 0x00, 0x80, 0x40, 0x00, 0x00, 0xA0, 0x40, 0x00, 0x00, 0xC0, 0x40,
            0x03, 0x05, 0x02, 0x01,
            0x00, 0x00, 0xE0, 0xC0, 0x00, 0x00, 0x08, 0x41, 0x00, 0x00, 0x10, 0xC1,
            0x04, 0xFF, 0x00, 0x00,
        ];
        let classes_fields = [
            pf("x", 0, point_field::FLOAT32),
            pf("y", 4, point_field::FLOAT32),
            pf("z", 8, point_field::FLOAT32),
            pf("fusion_class", 12, point_field::UINT8),
            pf("vision_class", 13, point_field::UINT8),
            pf("instance_id", 14, point_field::UINT16),
        ];
        assert_eq!(
            serialize_classes(&frame, &header, PCDSource::Radar).into_cdr(),
            build_pcd(&header, 3, &classes_fields, 16, &classes_data).into_cdr()
        );
    }

    #[test]
    fn lidar_appends_reflect_after_the_radar_layout() {
        let header = stamped_header();
        let mut frame = parse_pcd(&make_reflect_input(None)).expect("valid point cloud");
        annotate(&mut frame);

        type Serialize = fn(&FusionFrame, &CloudHeader, PCDSource) -> PointCloud2<Vec<u8>>;
        let cases: [(Serialize, usize); 2] = [(serialize_late_fusion, 20), (serialize_classes, 16)];
        for (serialize, offset) in cases {
            let radar = serialize(&frame, &header, PCDSource::Radar);
            let lidar = serialize(&frame, &header, PCDSource::Lidar);

            let mut fields = layout(&radar);
            fields.push(("reflect".to_string(), offset as u32, point_field::UINT8, 1));
            assert_eq!(layout(&lidar), fields);
            assert_eq!(lidar.point_step() as usize, offset + 1);
            assert_eq!((lidar.height(), lidar.width()), (1, 3));
            assert_eq!(lidar.row_step() as usize, 3 * (offset + 1));
            assert_eq!(lidar.data().len(), 3 * (offset + 1));
            assert_eq!(lidar.stamp(), header.stamp);
            assert_eq!(lidar.frame_id(), "lidar");
            for (a, b) in radar
                .data()
                .chunks_exact(offset)
                .zip(lidar.data().chunks_exact(offset + 1))
            {
                assert_eq!(a, &b[..offset]);
            }
        }
    }

    #[test]
    fn lidar_point_bytes() {
        let mut frame = FusionFrame::new(1);
        frame.x = vec![1.0];
        frame.y = vec![-0.5];
        frame.z = vec![0.25];
        frame.fusion_class = vec![2];
        frame.vision_class = vec![0];
        frame.instance_id = vec![3];
        frame.track_id = vec![7];
        frame.reflect = vec![128];
        frame.len = 1;
        let header = stamped_header();

        #[rustfmt::skip]
        assert_eq!(
            serialize_late_fusion(&frame, &header, PCDSource::Lidar).data(),
            [
                0x00, 0x00, 0x80, 0x3F,
                0x00, 0x00, 0x00, 0xBF,
                0x00, 0x00, 0x80, 0x3E,
                0x00, 0x00,
                0x03, 0x00,
                0x07, 0x00, 0x00, 0x00,
                0x80,
            ]
        );
        #[rustfmt::skip]
        assert_eq!(
            serialize_classes(&frame, &header, PCDSource::Lidar).data(),
            [
                0x00, 0x00, 0x80, 0x3F,
                0x00, 0x00, 0x00, 0xBF,
                0x00, 0x00, 0x80, 0x3E,
                0x02,
                0x00,
                0x03, 0x00,
                0x80,
            ]
        );
    }

    #[test]
    fn lent_label_buffers_hold_the_labels_after_the_others_are_set_aside() {
        let mut frame = FusionFrame::new(3);
        frame.vision_class.fill(4);
        frame.instance_id.fill(5);
        frame.track_id.fill(6);
        let own = frame.vision_class.as_ptr();
        let lent = (vec![9; 8], vec![9; 8]);
        let lent_at = lent.0.as_ptr();
        frame.lend_label_buffers(lent);
        frame.set_aside_object_labels();

        assert_eq!(frame.vision_class, [UNCLASSIFIED; 3]);
        assert_eq!(frame.instance_id, [0; 3]);
        assert_eq!(frame.track_id, [0; 3]);
        assert_eq!(frame.vision_class.as_ptr(), lent_at);
        assert_eq!(frame.object_labels(), (&[4; 3][..], &[5; 3][..]));

        let taken = frame.take_label_buffers();
        assert_eq!(taken.0.as_ptr(), own);

        let mut unused = FusionFrame::new(3);
        unused.lend_label_buffers(taken);
        assert_eq!(unused.object_labels().0, [UNCLASSIFIED; 3]);
        assert_eq!(unused.take_label_buffers().0.as_ptr(), own);
    }
}
