// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

use args::{scrub_empty_env, Args, PCDSource, KEEP};
use clap::Parser;
use edgefirst_schemas::{
    builtin_interfaces::Time,
    edgefirst_msgs::{Detect, DetectBoxView, MaskView, Model, ModelInfo},
    geometry_msgs::{Quaternion, Transform, TransformStamped, Vector3},
    sensor_msgs::{CameraInfo, PointCloud2},
};
use fusion_model::spawn_fusion_model_thread;
use grid::SharedGrid;
use log::{error, info, trace, warn};
use mask::{mask_instance, process_mask, resolve_box_label, Box2D, ProcessedMask, UNCLASSIFIED};
use pcd::{
    parse_pcd, serialize_classes, serialize_grid, serialize_late_fusion, CloudHeader, FusionFrame,
    LabelBuffers,
};
use radius::{ClassRadii, Floor, Instance, RadiusPainter, RadiusTable, Region, SharedFloor};
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{Arc, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use sync::{Selection, SyncedTopic};
use tokio::{join, sync::Mutex};
use tracing::{instrument, level_filters::LevelFilter};
use tracing_subscriber::{layer::SubscriberExt as _, Layer as _, Registry};
use tracker::{ByteTrack, ByteTrackSettings, TrackerBox};
use tracy_client::frame_mark;
use transform::{isometry_from_transform, transform_and_project_points};
use zenoh::{
    bytes::{Encoding, ZBytes},
    handlers::FifoChannelHandler,
    pubsub::{Publisher, Subscriber},
    sample::Sample,
    time::TimestampId,
    Session,
};

mod args;
mod camera_ring;
mod fusion_model;
mod grid;
mod image;
mod kalman;
mod mask;
mod pcd;
mod radius;
#[cfg(test)]
mod radius_scenes;
mod simd;
mod stamp;
mod stats;
mod sync;
mod tflite_model;
mod tracker;
mod transform;

const BASE_LINK_FRAME_ID: &str = "base_link";
const BASE_FOOTPRINT_FRAME_ID: &str = "base_footprint";

type SharedModelOutput = Arc<SyncedTopic<Model<Vec<u8>>>>;

/// The model's labels by class index, if any were received.
type SharedLabels = Arc<std::sync::Mutex<Option<Arc<[String]>>>>;

/// Data loaded from a single point cloud frame: the cloud header, parsed frame,
/// sensor-to-base transform or `None` when it is unknown, camera-to-base
/// transform, and camera intrinsics.
type LoadedFrame = (
    CloudHeader,
    FusionFrame,
    Option<Transform>,
    Transform,
    CameraInfo<Vec<u8>>,
);

const IDENTITY: Transform = Transform {
    translation: Vector3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    },
    rotation: Quaternion {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    },
};

const FUSION_CLASS: &str = "fusion_class";
const INSTANCE_ID: &str = "instance_id";
const REFLECT: &str = "reflect";
const TRACK_ID: &str = "track_id";
const VISION_CLASS: &str = "vision_class";
const MAX_CLASSIFICATION_DISTANCE: f32 = 2.0;
const UNINITIALIZED_COORD: f32 = 99999.0;

/// Pre-computed (sin, cos) for 8 evenly spaced angles (0, 45, 90, ..., 315°).
/// Used by edge-tolerance loops to avoid per-point trig calls.
const EDGE_OFFSETS: [(f32, f32); 8] = {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    [
        (0.0, 1.0),  // 0°
        (S, S),      // 45°
        (1.0, 0.0),  // 90°
        (S, -S),     // 135°
        (0.0, -1.0), // 180°
        (-S, -S),    // 225°
        (-1.0, 0.0), // 270°
        (-S, S),     // 315°
    ]
};

fn main() {
    // SAFETY: single-threaded here; runs before the tokio runtime is built below.
    unsafe { scrub_empty_env::<Args>(KEEP) };

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime")
        .block_on(run());
}

async fn run() {
    let mut args = Args::parse();
    args.normalize();

    args.tracy.then(tracy_client::Client::start);

    let env_filter = tracing_subscriber::EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env_lossy();

    let stdout_log = tracing_subscriber::fmt::layer()
        .pretty()
        .with_filter(env_filter);

    let env_filter = tracing_subscriber::EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env_lossy();

    let journald = match tracing_journald::layer() {
        Ok(journald) => Some(journald.with_filter(env_filter)),
        Err(_) => None,
    };

    let env_filter = tracing_subscriber::EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env_lossy();

    let tracy = match args.tracy {
        true => Some(tracing_tracy::TracyLayer::default().with_filter(env_filter)),
        false => None,
    };

    let subscriber = Registry::default()
        .with(stdout_log)
        .with(journald)
        .with(tracy);
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");
    tracing_log::LogTracer::init().unwrap();

    if let Err(reason) = args.validate_pipeline() {
        error!(
            "{reason} (RADAR_PCD_TOPIC={:?}, LIDAR_PCD_TOPIC={:?}, MODEL={:?})",
            args.radar_pcd_topic, args.lidar_pcd_topic, args.model
        );
        // Exit 1 is a configuration error. The platform unit (meta-maivin)
        // should set RestartPreventExitStatus=1 so Restart=always does not
        // retry this case.
        std::process::exit(1);
    }
    args.warn_disabled_outputs();

    let session = zenoh::open(args.clone()).await.unwrap();

    let info = Arc::new(Mutex::new(None));
    let model_info_cb = model_info_callback(info.clone());
    let _info_sub = session
        .declare_subscriber(args.info_topic.clone())
        .callback_mut(model_info_cb)
        .await
        .expect("Failed to declare Zenoh subscriber");

    let model_output: SharedModelOutput =
        Arc::new(SyncedTopic::new("model/output", args.model_buffer_size));
    let _model_output_sub = if !args.vision_model_topic.is_empty() {
        let cb = model_output_callback(model_output.clone());
        Some(
            session
                .declare_subscriber(args.vision_model_topic.clone())
                .callback_mut(cb)
                .await
                .expect("Failed to declare Zenoh subscriber"),
        )
    } else {
        None
    };

    let model_labels = SharedLabels::default();
    let _model_info_sub = if !args.model_info_topic.is_empty() {
        let cb = model_labels_callback(model_labels.clone());
        Some(
            session
                .declare_subscriber(args.model_info_topic.clone())
                .callback_mut(cb)
                .await
                .expect("Failed to declare Zenoh subscriber"),
        )
    } else {
        None
    };

    let transform = Arc::new(Mutex::new(HashMap::<(String, String), Transform>::new()));
    let tf_static_cb = tf_static_callback(transform.clone());
    let _transform_sub = session
        .declare_subscriber("tf_static")
        .callback_mut(tf_static_cb)
        .await
        .expect("Failed to declare Zenoh subscriber");

    let floor = SharedFloor::default();
    let _floor_sub = if args.class_radius_enabled() {
        Some(
            session
                .declare_subscriber("tf")
                .callback_mut(floor_callback(floor.clone()))
                .await
                .expect("Failed to declare Zenoh subscriber"),
        )
    } else {
        None
    };

    let grid: SharedGrid = Arc::new(SyncedTopic::new("fusion/grid", 4));
    let fusion_model_handle =
        spawn_fusion_model_thread(session.clone(), args.clone(), grid.clone());

    let (radar_sub, lidar_sub, grid_publ, bbox_publ) = declare_sub_pub(&session, &args).await;

    // Declare per-context publishers for the per-sensor output topics.
    // Each fusion thread needs its own publisher instance.
    let radar_output_publ = if !args.radar_output_topic.is_empty() {
        Some(
            session
                .declare_publisher(args.radar_output_topic.clone())
                .await
                .expect("Failed to declare Zenoh publisher"),
        )
    } else {
        None
    };
    let lidar_output_publ = if !args.lidar_output_topic.is_empty() {
        Some(
            session
                .declare_publisher(args.lidar_output_topic.clone())
                .await
                .expect("Failed to declare Zenoh publisher"),
        )
    } else {
        None
    };

    // wait 2s for the tf_static to get transforms
    tokio::time::sleep(Duration::from_secs(2)).await;

    let tf_session = session.clone();
    tokio::spawn(async move {
        if let Err(e) = tf_static(tf_session).await {
            log::error!("TF static publisher failed: {e}");
        }
    });

    let ts_id = stamp::timestamp_id(&session);
    let mut zenoh_radar = ZenohCtx {
        ts_id,
        source: PCDSource::Radar,
        pcd_sub: radar_sub,
        output_publ: radar_output_publ,
        grid_publ: None,
        bbox_publ: None,
    };

    let mut zenoh_lidar = ZenohCtx {
        ts_id,
        source: PCDSource::Lidar,
        pcd_sub: lidar_sub,
        output_publ: lidar_output_publ,
        grid_publ: None,
        bbox_publ: None,
    };
    let data_radar = Mutexes {
        model_output: model_output.clone(),
        info: info.clone(),
        tf_static: transform.clone(),
        grid: grid.clone(),
        model_info: model_labels.clone(),
        floor: floor.clone(),
    };

    let data_lidar = Mutexes {
        model_output,
        info,
        tf_static: transform,
        grid,
        model_info: model_labels,
        floor,
    };

    if let Some(gp) = grid_publ {
        match args.grid_src {
            PCDSource::Radar => zenoh_radar.grid_publ = Some(gp),
            PCDSource::Lidar => zenoh_lidar.grid_publ = Some(gp),
            _ => {}
        }
    }

    if let Some(bbox_publ) = bbox_publ {
        match args.bbox3d_src {
            PCDSource::Radar => zenoh_radar.bbox_publ = Some(bbox_publ),
            PCDSource::Lidar => zenoh_lidar.bbox_publ = Some(bbox_publ),
            PCDSource::Disabled => {}
        }
    }

    let mut handles = Vec::new();
    if !args.lidar_pcd_topic.is_empty() {
        handles.push(spawn_fusion_thread(data_lidar, zenoh_lidar, args.clone()));
    }
    if !args.radar_pcd_topic.is_empty() {
        handles.push(spawn_fusion_thread(data_radar, zenoh_radar, args.clone()));
    }
    handles.push(fusion_model_handle);
    for handle in handles {
        let _ = handle.join();
    }
}

fn model_info_callback(
    info: Arc<Mutex<Option<CameraInfo<Vec<u8>>>>>,
) -> impl FnMut(zenoh::sample::Sample) {
    move |s: Sample| {
        let new_info = match CameraInfo::from_cdr(s.payload().to_bytes().to_vec()) {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to deserialize message: {e:?}");
                return;
            }
        };
        let mut guard = info.try_lock();
        if let Ok(ref mut guard) = guard {
            **guard = Some(new_info);
        }
    }
}

fn model_output_callback(model: SharedModelOutput) -> impl FnMut(Sample) {
    move |s: Sample| match Model::from_cdr(s.payload().to_bytes().to_vec()) {
        Ok(m) => {
            let stamp = m.stamp();
            model.push(stamp, m);
        }
        Err(e) => error!("Failed to deserialize Model: {e:?}"),
    }
}

/// Model output nearest `target_ns` within the configured gate, or `None`.
async fn select_model(
    topic: &SyncedTopic<Model<Vec<u8>>>,
    target_ns: u64,
    max_delta_ns: u64,
    wait: Duration,
    stats: &mut stats::PairStats,
    label: &str,
) -> Option<Arc<Model<Vec<u8>>>> {
    let start = std::time::Instant::now();
    let selection = topic.select_nearest(target_ns, max_delta_ns, wait).await;
    stats.record_wait(start.elapsed());
    match selection {
        Selection::Match { item, delta_ns } => {
            stats.paired += 1;
            stats.delta_ns.record_ns(delta_ns);
            Some(item.data)
        }
        Selection::TooFar { delta_ns } => {
            stats.too_far += 1;
            if !stats.warned_too_far {
                stats.warned_too_far = true;
                warn!(
                    "[{label}] model/output stamp is {:.3} s from the point cloud (limit {:.3} s); \
                     classification skipped. Point-cloud and camera stamps are in different \
                     clock domains or a service is stalled. Set MAX_TEMPORAL_DELTA=0 to pair \
                     with the nearest output regardless.",
                    delta_ns as f64 * 1e-9,
                    max_delta_ns as f64 * 1e-9
                );
            }
            None
        }
        Selection::Empty | Selection::Pending => {
            stats.missing += 1;
            None
        }
    }
}

/// Stats label for the fusion thread consuming `source` point clouds.
fn fusion_label(source: PCDSource) -> &'static str {
    match source {
        PCDSource::Lidar => "fusion/lidar",
        _ => "fusion/radar",
    }
}

/// Fusion-model grid predictions nearest `target_ns` within the gate, or
/// none. Does not wait for a later grid.
async fn select_grid(
    grid: &SharedGrid,
    target_ns: u64,
    max_delta_ns: u64,
    stats: &mut stats::PairStats,
    label: &str,
) -> Vec<Box2D> {
    match grid
        .select_nearest(target_ns, max_delta_ns, Duration::ZERO)
        .await
    {
        Selection::Match { item, delta_ns } => {
            stats.grid_delta_ns.record_ns(delta_ns);
            item.data.predictions.clone()
        }
        Selection::TooFar { delta_ns } => {
            stats.grid_too_far += 1;
            if !stats.warned_grid_too_far {
                stats.warned_grid_too_far = true;
                warn!(
                    "[{label}] fusion grid stamp is {:.3} s from the point cloud (limit {:.3} s); \
                     fusion classification skipped. Set MAX_GRID_DELTA=0 to pair with the \
                     nearest grid regardless.",
                    delta_ns as f64 * 1e-9,
                    max_delta_ns as f64 * 1e-9
                );
            }
            Vec::new()
        }
        Selection::Empty | Selection::Pending => {
            stats.grid_missing += 1;
            Vec::new()
        }
    }
}

/// Keep the labels of the latest model info.
fn model_labels_callback(labels: SharedLabels) -> impl FnMut(Sample) {
    move |s: Sample| {
        let info = match ModelInfo::from_cdr(s.payload().to_bytes().to_vec()) {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to deserialize ModelInfo: {e:?}");
                return;
            }
        };
        let new = info.labels().into_iter().map(str::to_string).collect();
        *labels.lock().unwrap_or_else(PoisonError::into_inner) = Some(new);
    }
}

fn tf_static_callback(
    transform: Arc<Mutex<HashMap<(String, String), Transform>>>,
) -> impl FnMut(zenoh::sample::Sample) {
    move |s: Sample| {
        let new_transform = match TransformStamped::from_cdr(s.payload().to_bytes().to_vec()) {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to deserialize message: {e:?}");
                return;
            }
        };

        if let Ok(mut guard) = transform.try_lock() {
            guard.insert(
                (
                    new_transform.frame_id().to_string(),
                    new_transform.child_frame_id().to_string(),
                ),
                new_transform.transform(),
            );
        }
    }
}

/// Keep the latest usable transform from `base_link` to `base_footprint`, with
/// the time it was received. Transforms between other frames are ignored.
fn floor_callback(floor: SharedFloor) -> impl FnMut(Sample) {
    move |s: Sample| {
        let received = Instant::now();
        let msg = match TransformStamped::from_cdr(s.payload().to_bytes().to_vec()) {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to deserialize message: {e:?}");
                return;
            }
        };
        if msg.frame_id() != BASE_LINK_FRAME_ID || msg.child_frame_id() != BASE_FOOTPRINT_FRAME_ID {
            return;
        }
        if let Some(new) = Floor::new(&msg.transform(), received) {
            *floor.lock().unwrap_or_else(PoisonError::into_inner) = Some(new);
        }
    }
}

async fn declare_sub_pub(
    session: &Session,
    args: &Args,
) -> (
    Option<Subscriber<FifoChannelHandler<Sample>>>,
    Option<Subscriber<FifoChannelHandler<Sample>>>,
    Option<Publisher<'static>>,
    Option<Publisher<'static>>,
) {
    let radar_sub = if !args.radar_pcd_topic.is_empty() {
        Some(
            session
                .declare_subscriber(args.radar_pcd_topic.clone())
                .await
                .expect("Failed to declare Zenoh subscriber"),
        )
    } else {
        None
    };

    let lidar_sub = if !args.lidar_pcd_topic.is_empty() {
        Some(
            session
                .declare_subscriber(args.lidar_pcd_topic.clone())
                .await
                .expect("Failed to declare Zenoh subscriber"),
        )
    } else {
        None
    };

    let grid_publ = if args.grid_enabled() {
        Some(
            session
                .declare_publisher(args.grid_topic.clone())
                .await
                .expect("Failed to declare Zenoh publisher"),
        )
    } else {
        None
    };

    let bbox_publ = if args.bbox3d_enabled() {
        Some(
            session
                .declare_publisher(args.bbox3d_topic.clone())
                .await
                .expect("Failed to declare Zenoh publisher"),
        )
    } else {
        None
    };

    (radar_sub, lidar_sub, grid_publ, bbox_publ)
}

pub fn spawn_fusion_thread(data: Mutexes, zenoh: ZenohCtx, args: Args) -> JoinHandle<()> {
    thread::Builder::new()
        .name("fusion_thread".to_string())
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(fusion_loop(data, zenoh, &args));
        })
        .unwrap()
}

#[derive(Debug)]
pub struct ZenohCtx {
    ts_id: TimestampId,
    /// Sensor whose point clouds this context's fusion thread consumes.
    source: PCDSource,
    pcd_sub: Option<Subscriber<FifoChannelHandler<Sample>>>,
    output_publ: Option<Publisher<'static>>,
    grid_publ: Option<Publisher<'static>>,
    bbox_publ: Option<Publisher<'static>>,
}

#[derive(Clone)]
pub struct Mutexes {
    model_output: SharedModelOutput,
    info: Arc<Mutex<Option<CameraInfo<Vec<u8>>>>>,
    tf_static: Arc<Mutex<HashMap<(String, String), Transform>>>,
    grid: SharedGrid,
    model_info: SharedLabels,
    floor: SharedFloor,
}

fn setup_bins(bins: &mut Vec<Vec<Bin>>, args: &Args) {
    let mut i = args.angle_bin_limit[0];
    while i <= args.angle_bin_limit[1] {
        let mut range_bins = Vec::new();
        let mut j = args.range_bin_limit[0];
        while j <= args.range_bin_limit[1] {
            range_bins.push(Bin {
                vision_classes: Vec::new(),
                fusion_classes: Vec::new(),
                last_masked: 0,
                first_marked: u128::MAX,
            });
            j += args.range_bin_width
        }
        bins.push(range_bins);
        i += args.angle_bin_width;
    }
}

#[instrument(skip_all)]
async fn load_data(msg: &Sample, data: &Mutexes) -> Result<LoadedFrame, String> {
    let (header, frame) = {
        let pcd = match PointCloud2::from_cdr(msg.payload().to_bytes().to_vec()) {
            Ok(v) => v,
            Err(e) => return Err(format!("Failed to deserialize PCD: {e:?}")),
        };
        let frame = parse_pcd(&pcd)?;
        let header = CloudHeader {
            stamp: pcd.stamp(),
            frame_id: pcd.frame_id().to_string(),
        };
        (header, frame)
    };

    let pcd_frame_id = header.frame_id.clone();

    let transform = data
        .tf_static
        .lock()
        .await
        .get(&(BASE_LINK_FRAME_ID.to_owned(), pcd_frame_id.clone()))
        .copied()
        .or_else(|| {
            if pcd_frame_id == BASE_LINK_FRAME_ID {
                return Some(IDENTITY);
            }
            warn!("Did not find transform from base_link to {}", pcd_frame_id);
            None
        });

    let cam_info_cdr = {
        let guard = data.info.lock().await;
        match guard.as_ref() {
            Some(v) => v.to_cdr(),
            None => return Err("No Camera Info".to_string()),
        }
    };
    let cam_info = CameraInfo::from_cdr(cam_info_cdr)
        .map_err(|e| format!("Failed to clone CameraInfo: {e:?}"))?;

    let cam_frame_id = cam_info.frame_id().to_string();

    let cam_transform = data
        .tf_static
        .lock()
        .await
        .get(&(BASE_LINK_FRAME_ID.to_owned(), cam_frame_id.clone()))
        .copied()
        .unwrap_or_else(|| {
            warn!("Did not find transform from base_link to {cam_frame_id}");
            IDENTITY
        });

    Ok((header, frame, transform, cam_transform, cam_info))
}

#[instrument(skip_all)]
#[allow(clippy::too_many_arguments)]
async fn fusion(
    frame: &mut FusionFrame,
    transform: Option<Transform>,
    cam_transform: Transform,
    cam_info: &CameraInfo<Vec<u8>>,
    args: &Args,
    data: &Mutexes,
    source: PCDSource,
    header: &CloudHeader,
    stats: &mut stats::PairStats,
    limiter: &mut RadiusLimiter,
    object_outputs: ObjectOutputs,
) -> HashMap<u32, Vec<usize>> {
    let cam_mtx = cam_info.k().map(|v| v as f32);
    transform_and_project_points(
        frame,
        &transform.unwrap_or(IDENTITY),
        &cam_transform,
        &cam_mtx,
        (cam_info.width() as f32, cam_info.height() as f32),
    );

    let ids = get_cluster_ids(frame);

    let offset_s = match source {
        PCDSource::Lidar => args.lidar_time_offset,
        _ => args.radar_time_offset,
    };
    let label = fusion_label(source);
    let cloud_ns = stamp::time_to_ns(header.stamp);
    let target_ns = stamp::offset_ns(cloud_ns, offset_s);
    let model = if args.vision_model_topic.is_empty() {
        None
    } else {
        select_model(
            &data.model_output,
            target_ns,
            args.max_temporal_delta_ns(),
            args.sync_wait_duration(),
            stats,
            label,
        )
        .await
    };

    let labels = data
        .model_info
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let labels = labels.as_deref();
    let radii = match source {
        PCDSource::Lidar => limiter.classes.update(labels),
        _ => &RadiusTable::NONE,
    };
    let instances = get_vision_class_and_instance(
        frame,
        model.as_deref(),
        &ids,
        labels,
        args.background_index,
        radii,
        object_outputs.need_labels(frame.has_clusters()),
    );

    if !instances.is_empty() {
        let start = Instant::now();
        limiter.paint(frame, &instances, transform.as_ref(), &data.floor, start);
        stats.record_radius(start.elapsed());
    }

    if args.has_fusion_model() {
        // The grid comes from the radar cube, so it pairs on the cloud stamp;
        // the time offsets only correct for the camera's view.
        let predictions =
            select_grid(&data.grid, cloud_ns, args.max_grid_delta_ns(), stats, label).await;
        get_fusion_class(frame, &predictions, &ids);
    }

    ids
}

/// Which outputs built from whole objects a fusion thread publishes.
#[derive(Debug, Clone, Copy, Default)]
struct ObjectOutputs {
    boxes3d: bool,
    grid: bool,
}

impl ObjectOutputs {
    fn of(zenoh: &ZenohCtx) -> Self {
        Self {
            boxes3d: zenoh.bbox_publ.is_some(),
            grid: zenoh.grid_publ.is_some(),
        }
    }

    /// True when an output reads the labels of a cloud, `clustered` or not.
    fn need_labels(self, clustered: bool) -> bool {
        self.grid || (self.boxes3d && clustered)
    }
}

/// Labels the objects of classes with a radius, keeping its buffers and the
/// availability of the floor from one point cloud to the next.
struct RadiusLimiter {
    classes: ClassRadii,
    painter: RadiusPainter,
    floor_known: Option<bool>,
    label_buffers: LabelBuffers,
}

impl RadiusLimiter {
    fn new(args: &Args) -> Self {
        Self {
            classes: ClassRadii::new(args.class_radii()),
            painter: RadiusPainter::default(),
            floor_known: None,
            label_buffers: LabelBuffers::default(),
        }
    }

    /// Label the points of `instances`, using the floor when it is usable at
    /// `now`. `sensor` is the transform from `base_link` to the point cloud;
    /// without it the floor is not used.
    fn paint(
        &mut self,
        frame: &mut FusionFrame,
        instances: &[Instance],
        sensor: Option<&Transform>,
        floor: &SharedFloor,
        now: Instant,
    ) {
        let Some(sensor) = sensor else {
            let sensor = isometry_from_transform(&IDENTITY);
            self.painter.paint(frame, instances, &sensor, None);
            return;
        };
        let floor = floor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .filter(|f| f.is_usable(now));
        if self.note_floor(floor.is_some()) {
            match floor {
                Some(_) => info!(
                    "Received {BASE_LINK_FRAME_ID} to {BASE_FOOTPRINT_FRAME_ID} on tf; class \
                     labels leave out the floor and fill in the points a detection missed"
                ),
                None => warn!(
                    "No recent {BASE_LINK_FRAME_ID} to {BASE_FOOTPRINT_FRAME_ID} on tf; class \
                     labels are limited to their radius without knowing the floor, and not \
                     filled in"
                ),
            }
        }
        self.painter.paint(
            frame,
            instances,
            &isometry_from_transform(sensor),
            floor.as_ref(),
        );
    }

    /// Record whether the floor is known. Returns true when that is new.
    fn note_floor(&mut self, known: bool) -> bool {
        self.floor_known.replace(known) != Some(known)
    }
}

/// State a fusion thread keeps from one point cloud to the next.
struct FusionState {
    bins: Vec<Vec<Bin>>,
    frame_index: u128,
    timeout: DrainRecvTimeoutSettings,
    point_tracker: ByteTrack,
    stats: stats::PairStats,
    limiter: RadiusLimiter,
}

impl FusionState {
    fn new(args: &Args) -> Self {
        let mut bins = Vec::new();
        setup_bins(&mut bins, args);
        Self {
            bins,
            frame_index: 0,
            timeout: DrainRecvTimeoutSettings::default(),
            point_tracker: ByteTrack::new_with_settings(ByteTrackSettings {
                track_high_conf: 0.5,
                track_extra_lifespan: args.track_extra_lifespan,
                track_iou: args.track_iou,
                track_update: args.track_update,
            }),
            stats: stats::PairStats::point_cloud(),
            limiter: RadiusLimiter::new(args),
        }
    }
}

async fn fusion_loop(data: Mutexes, zenoh: ZenohCtx, args: &Args) {
    let Some(pcd_sub) = zenoh.pcd_sub.as_ref() else {
        return;
    };

    let mut state = FusionState::new(args);
    let mut last_stats = std::time::Instant::now();
    let label = fusion_label(zenoh.source);

    loop {
        if args.stats_interval > 0.0 && last_stats.elapsed().as_secs_f32() >= args.stats_interval {
            state.stats.log_and_reset(label);
            last_stats = std::time::Instant::now();
        }

        fusion_turn(pcd_sub, &data, &zenoh, args, &mut state).await;
    }
}

/// Wait for a point cloud, then process and publish the newest one received.
/// Returns without a result when none arrives before the receive timeout.
async fn fusion_turn(
    pcd_sub: &Subscriber<FifoChannelHandler<Sample>>,
    data: &Mutexes,
    zenoh: &ZenohCtx,
    args: &Args,
    state: &mut FusionState,
) {
    let FusionState {
        bins,
        frame_index,
        timeout,
        point_tracker,
        stats,
        limiter,
    } = state;

    let Some((msg, skipped)) = drain_recv(pcd_sub, timeout).await else {
        return;
    };
    let work_start = std::time::Instant::now();
    stats.received += skipped + 1;
    stats.skipped += skipped;

    let (header, mut frame, transform, cam_transform, cam_info) = match load_data(&msg, data).await
    {
        Ok(v) => v,
        Err(e) => {
            warn!("{e}");
            stats.failed += 1;
            stats.record_work(work_start.elapsed());
            return;
        }
    };

    let latency_ns = i128::from(stamp::time_to_ns(stamp::now_stamp()))
        - i128::from(stamp::time_to_ns(header.stamp));
    stats
        .latency_ns
        .record_ns(latency_ns.clamp(i64::MIN.into(), i64::MAX.into()) as i64);

    if args.max_model_age > 0.0 {
        if let Some(received) = data.model_output.newest_received() {
            let age = received.elapsed();
            if age.as_secs_f32() > args.max_model_age {
                warn!(
                    "Newest model output was received {:.0}ms ago (limit: {:.0}ms)",
                    age.as_millis(),
                    args.max_model_age * 1000.0
                );
            }
        }
    }

    frame.lend_label_buffers(std::mem::take(&mut limiter.label_buffers));
    let ids = fusion(
        &mut frame,
        transform,
        cam_transform,
        &cam_info,
        args,
        data,
        zenoh.source,
        &header,
        stats,
        limiter,
        ObjectOutputs::of(zenoh),
    )
    .await;

    let published = publish(
        zenoh,
        args,
        &header,
        &frame,
        &ids,
        point_tracker,
        bins,
        *frame_index,
    )
    .await;
    limiter.label_buffers = frame.take_label_buffers();
    if published {
        stats.published += 1;
    } else {
        stats.failed += 1;
    }

    clear_bins(bins, *frame_index, args);
    *frame_index += 1;
    stats.record_work(work_start.elapsed());

    args.tracy.then(frame_mark);
}

/// Publish the outputs of one point cloud. Returns false when the output cloud
/// could not be published.
#[instrument(skip_all)]
#[allow(clippy::too_many_arguments)]
async fn publish(
    zenoh: &ZenohCtx,
    args: &Args,
    header: &CloudHeader,
    frame: &FusionFrame,
    ids: &HashMap<u32, Vec<usize>>,
    point_tracker: &mut ByteTrack,
    bins: &mut [Vec<Bin>],
    frame_index: u128,
) -> bool {
    let publ_bbox = publish_bbox3d(zenoh.bbox_publ.as_ref(), zenoh.ts_id, header, frame, ids);

    let publ_output = publish_output(
        zenoh.output_publ.as_ref(),
        zenoh.ts_id,
        frame,
        header,
        zenoh.source,
        args.has_fusion_model(),
    );

    let publ_grid = publish_grid(
        zenoh.grid_publ.as_ref(),
        zenoh.ts_id,
        header,
        frame,
        point_tracker,
        (bins, frame_index),
        args,
        ids,
    );

    let ((), published, ()) = join!(publ_bbox, publ_output, publ_grid);
    published
}

/// Publish with the Zenoh sample timestamp equal to the message stamp. Returns
/// false, after logging the error, when Zenoh does not accept the message.
pub(crate) async fn put_stamped(
    publ: &Publisher<'_>,
    buf: ZBytes,
    enc: Encoding,
    ts_id: TimestampId,
    stamp: Time,
) -> bool {
    match publ
        .put(buf)
        .encoding(enc)
        .timestamp(stamp::zenoh_timestamp(ts_id, stamp))
        .await
    {
        Ok(_) => {
            trace!("Message Sent on {:?}", publ.key_expr());
            true
        }
        Err(e) => {
            error!("Message Error on {:?}: {:?}", publ.key_expr(), e);
            false
        }
    }
}

/// Hash a track ID string to a u32 using FNV-1a.
///
/// Empty string returns 0 (reserved for no-track). Non-empty string hashes
/// to a u32 (never 0) that is deterministic and stable across processes,
/// platforms, and language implementations.
///
/// Algorithm: FNV-1a 32-bit (offset basis `0x811c9dc5`, prime `0x01000193`)
/// operating on the raw UTF-8 bytes of the input string.
///
/// Reference: <https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function>
pub fn hash_track_id(track_id: &str) -> u32 {
    if track_id.is_empty() {
        return 0;
    }
    let mut h: u32 = 0x811c_9dc5;
    for &byte in track_id.as_bytes() {
        h ^= byte as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Parse a detection box label string to u8 class index.
/// Delegates to [`resolve_box_label`] and logs an error on failure.
fn parse_box_label(label: &str, labels: Option<&[String]>) -> Option<u8> {
    let cls = resolve_box_label(label, labels);
    if cls.is_none() {
        error!("Unrecognized box label '{}', skipping box", label);
    }
    cls
}

/// Assign each projected point to the detection box whose centre is nearest.
/// When a point falls inside multiple overlapping boxes, the box with the
/// smallest squared distance to the point wins.  Equal distances are broken
/// by iteration order (first box in `detect.boxes` wins), which is
/// deterministic for a given detection frame.  Boxes of a class in `radii`
/// are ignored.
fn box_fusion_no_cluster(
    frame: &mut FusionFrame,
    boxes: &[DetectBoxView],
    labels: Option<&[String]>,
    radii: &RadiusTable,
) {
    // Pre-resolve labels once per box to avoid repeated parsing/logging per point
    let resolved: Vec<Option<(u8, u16, u32)>> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            parse_box_label(b.label, labels)
                .filter(|&cls| !radii.contains(cls))
                .map(|cls| (cls, (i + 1) as u16, hash_track_id(b.track_id)))
        })
        .collect();

    let n = frame.len;
    for i in 0..n {
        let px = frame.proj_u[i];
        let py = frame.proj_v[i];
        if !check_in_bounds(&px, &py) {
            continue;
        }
        let mut best_dist2 = f32::MAX;
        let mut best_class: Option<u8> = None;
        let mut best_instance = 0u16;
        let mut best_track = 0u32;

        for (box_idx, b) in boxes.iter().enumerate() {
            let Some((label, instance, track)) = resolved[box_idx] else {
                continue;
            };
            let half_w = b.width / 2.0;
            let half_h = b.height / 2.0;
            if (px - b.center_x).abs() <= half_w && (py - b.center_y).abs() <= half_h {
                let dist2 = (px - b.center_x).powi(2) + (py - b.center_y).powi(2);
                if dist2 < best_dist2 {
                    best_dist2 = dist2;
                    best_class = Some(label);
                    best_instance = instance;
                    best_track = track;
                }
            }
        }
        if let Some(cls) = best_class {
            frame.vision_class[i] = cls;
            frame.instance_id[i] = best_instance;
            frame.track_id[i] = best_track;
        }
    }
}

/// Assign each cluster to the detection box holding most of its points, among
/// the boxes where it has the most points of any cluster.  Boxes of a class in
/// `radii` are ignored.
fn box_fusion_clustered(
    frame: &mut FusionFrame,
    boxes: &[DetectBoxView],
    clusters: &HashMap<u32, Vec<usize>>,
    labels: Option<&[String]>,
    radii: &RadiusTable,
) {
    // For each cluster, track best box assignment: (class, instance_id, track_id, point_count)
    let mut cluster_assignment: HashMap<u32, (u8, u16, u32, usize)> = HashMap::new();

    for (box_idx, b) in boxes.iter().enumerate() {
        let half_w = b.width / 2.0;
        let half_h = b.height / 2.0;
        let Some(label) = parse_box_label(b.label, labels).filter(|&cls| !radii.contains(cls))
        else {
            continue;
        };
        let instance = (box_idx + 1) as u16;
        let track = hash_track_id(b.track_id);

        let mut cluster_counts: HashMap<u32, usize> = HashMap::new();
        for i in 0..frame.len {
            let px = frame.proj_u[i];
            let py = frame.proj_v[i];
            if !check_in_bounds(&px, &py) {
                continue;
            }
            if (px - b.center_x).abs() <= half_w && (py - b.center_y).abs() <= half_h {
                let id = frame.cluster_id[i];
                if id > 0 {
                    *cluster_counts.entry(id).or_default() += 1;
                }
            }
        }

        if let Some((&best_cluster, &best_count)) =
            cluster_counts.iter().max_by_key(|(_, count)| *count)
        {
            let entry = cluster_assignment
                .entry(best_cluster)
                .or_insert((UNCLASSIFIED, 0, 0, 0));
            if best_count > entry.3 {
                *entry = (label, instance, track, best_count);
            }
        }
    }

    for (cluster_id, (label, instance, track, _)) in &cluster_assignment {
        if let Some(point_indices) = clusters.get(cluster_id) {
            for &idx in point_indices {
                frame.vision_class[idx] = *label;
                frame.instance_id[idx] = *instance;
                frame.track_id[idx] = *track;
            }
        }
    }
}

/// Label the points of every detection whose class is not in `radii`, and
/// return the detections whose class is. A full-frame mask labels every class
/// and returns none.
///
/// With `keep_object_labels` and a detection to return, `frame.object_labels`
/// holds the labels of all the detections, as if `radii` were empty.
fn get_vision_class_and_instance(
    frame: &mut FusionFrame,
    model: Option<&Model<Vec<u8>>>,
    ids: &HashMap<u32, Vec<usize>>,
    labels: Option<&[String]>,
    background_index: i16,
    radii: &RadiusTable,
    keep_object_labels: bool,
) -> Vec<Instance> {
    let model = match model {
        Some(m) => m,
        None => return Vec::new(),
    };

    let masks = model.masks();
    let boxes = model.boxes();

    // PREFER masks when available (more precise)
    if let Some(first_mask) = masks.first() {
        if first_mask.boxed && !boxes.is_empty() {
            // Instance segmentation: per-box masks placed at box coordinates
            let prepared = prepare_box_masks(&masks, &boxes, labels);
            let instances = mask_instances(&prepared, radii);
            if keep_object_labels && !instances.is_empty() {
                boxed_mask_fusion(frame, &prepared, ids, &RadiusTable::NONE);
                frame.set_aside_object_labels();
            }
            boxed_mask_fusion(frame, &prepared, ids, radii);
            return instances;
        } else {
            // Semantic segmentation: process full-frame mask
            let mut mask = ProcessedMask::from_view(first_mask);
            let channels = process_mask(&mut mask);
            if mask.mask.is_empty() || mask.width == 0 || mask.height == 0 {
                return Vec::new();
            }
            if frame.has_clusters() {
                late_fusion_clustered(frame, &mask, ids, channels, background_index);
            } else {
                late_fusion_no_cluster(frame, &mask);
            }
            return Vec::new();
        }
    }

    // Fallback: detection only (boxes, no masks)
    if boxes.is_empty() {
        return Vec::new();
    }
    let box_fusion = |frame: &mut FusionFrame, radii: &RadiusTable| {
        if frame.has_clusters() {
            box_fusion_clustered(frame, &boxes, ids, labels, radii);
        } else {
            box_fusion_no_cluster(frame, &boxes, labels, radii);
        }
    };
    let instances = box_instances(&boxes, labels, radii);
    if keep_object_labels && !instances.is_empty() {
        box_fusion(frame, &RadiusTable::NONE);
        frame.set_aside_object_labels();
    }
    box_fusion(frame, radii);
    instances
}

/// The detection boxes whose class is in `radii`.
fn box_instances(
    boxes: &[DetectBoxView],
    labels: Option<&[String]>,
    radii: &RadiusTable,
) -> Vec<Instance> {
    if radii.is_empty() {
        return Vec::new();
    }
    boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let class = resolve_box_label(b.label, labels)?;
            Some(Instance {
                class,
                instance_id: (i + 1) as u16,
                track_id: hash_track_id(b.track_id),
                radius: radii.get(class)?,
                region: Region::Box {
                    center: (b.center_x, b.center_y),
                    half_size: (b.width / 2.0, b.height / 2.0),
                },
            })
        })
        .collect()
}

/// The per-box masks whose class is in `radii`. A mask of class indices gives
/// one instance for each class in `radii` that it holds.
fn mask_instances(prepared: &[Arc<PreparedBoxMask>], radii: &RadiusTable) -> Vec<Instance> {
    if radii.is_empty() {
        return Vec::new();
    }
    let mut instances = Vec::new();
    for bm in prepared {
        let mut held = [false; 256];
        if bm.argmaxed {
            bm.mask
                .iter()
                .for_each(|&class| held[class as usize] = true);
        } else {
            held[bm.class_idx as usize] = true;
        }
        for class in 0..UNCLASSIFIED {
            let Some(radius) = radii.get(class).filter(|_| held[class as usize]) else {
                continue;
            };
            instances.push(Instance {
                class,
                instance_id: bm.instance_id,
                track_id: bm.track_id,
                radius,
                region: Region::Mask(bm.clone()),
            });
        }
    }
    instances
}

/// Per-box instance mask data after preprocessing.
struct PreparedBoxMask {
    mask: Vec<u8>,
    width: usize,
    height: usize,
    class_idx: u8,
    instance_id: u16,
    track_id: u32,
    /// True if the mask went through argmax (values are class indices)
    argmaxed: bool,
    /// Box bounds in normalized [0,1] image coordinates
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl PreparedBoxMask {
    /// Mask value at a point in normalized image coordinates, or `None`
    /// outside the box.
    fn value_at(&self, u: f32, v: f32) -> Option<u8> {
        if u < self.x0 || u > self.x1 || v < self.y0 || v > self.y1 {
            return None;
        }
        // Relative position within box [0, 1)
        let rel_x = ((u - self.x0) / (self.x1 - self.x0)).clamp(0.0, 0.9999);
        let rel_y = ((v - self.y0) / (self.y1 - self.y0)).clamp(0.0, 0.9999);
        let mx = (rel_x * self.width as f32) as usize;
        let my = (rel_y * self.height as f32) as usize;
        Some(self.mask[my * self.width + mx])
    }

    /// True when the mask holds `class` at a point inside the image.
    fn holds(&self, u: f32, v: f32, class: u8) -> bool {
        check_in_bounds(&u, &v)
            && self.value_at(u, v).is_some_and(|val| {
                if self.argmaxed {
                    val == class
                } else {
                    val >= MASK_THRESHOLD
                }
            })
    }

    /// True when the mask holds `class` at a point or at one of the points
    /// [`MASK_EDGE_TOLERANCE`] around it.
    fn holds_near(&self, u: f32, v: f32, class: u8) -> bool {
        let t = MASK_EDGE_TOLERANCE;
        if !(u >= self.x0 - t && u <= self.x1 + t && v >= self.y0 - t && v <= self.y1 + t) {
            return false;
        }
        self.holds(u, v, class)
            || EDGE_OFFSETS
                .iter()
                .any(|&(sin_a, cos_a)| self.holds(u + t * sin_a, v + t * cos_a, class))
    }
}

/// Prepare per-box masks: decompress/argmax, resolve labels, compute box bounds.
/// For single-channel confidence masks, an unresolved label skips the box.
/// For argmaxed masks (channels > 1), the class comes from the pixel value
/// so label resolution is not required.
fn prepare_box_masks(
    masks: &[MaskView],
    boxes: &[DetectBoxView],
    labels: Option<&[String]>,
) -> Vec<Arc<PreparedBoxMask>> {
    masks
        .iter()
        .zip(boxes.iter())
        .enumerate()
        .filter_map(|(i, (mask, det_box))| {
            let mut m = ProcessedMask::from_view(mask);
            let channels = process_mask(&mut m);
            let w = m.width as usize;
            let h = m.height as usize;
            if w == 0 || h == 0 || m.mask.len() != w * h {
                return None;
            }
            let argmaxed = channels > 1;
            // For argmaxed masks the pixel value is the class; label is only
            // needed for single-channel confidence masks.
            let class_idx = if argmaxed {
                parse_box_label(det_box.label, labels).unwrap_or(0)
            } else {
                parse_box_label(det_box.label, labels)?
            };
            let half_w = det_box.width / 2.0;
            let half_h = det_box.height / 2.0;
            Some(Arc::new(PreparedBoxMask {
                mask: m.mask,
                width: w,
                height: h,
                class_idx,
                instance_id: (i + 1) as u16,
                track_id: hash_track_id(det_box.track_id),
                argmaxed,
                x0: det_box.center_x - half_w,
                y0: det_box.center_y - half_h,
                x1: det_box.center_x + half_w,
                y1: det_box.center_y + half_h,
            }))
        })
        .collect()
}

/// Mask confidence threshold: pixels below this in single-channel masks are
/// treated as background. For multi-channel (argmax) masks, background is 0.
const MASK_THRESHOLD: u8 = 128;

/// Distance from a per-box mask, in normalized image coordinates, at which a
/// point still takes its class.
const MASK_EDGE_TOLERANCE: f32 = 0.02;

/// Maximum depth spread (in meters) within an instance. Points farther than
/// this from the median depth of the instance are removed.
const MAX_INSTANCE_DEPTH_SPREAD: f32 = 1.0;

/// The box masks that hold a point.
struct MaskHit {
    /// Class, instance and track from the best mask of a class that is not in
    /// the radius table, or [`NO_LABEL`].
    label: (u8, u16, u32),
    /// Whether the best mask of any class is of one in the radius table, or
    /// `None` when no mask holds the point.
    in_radii: Option<bool>,
}

const NO_LABEL: (u8, u16, u32) = (UNCLASSIFIED, 0, 0);

/// Look up the best (highest-confidence) box mask hit for a point at (u,v)
/// in normalized image coordinates.
fn lookup_point_in_masks(
    u: f32,
    v: f32,
    prepared: &[Arc<PreparedBoxMask>],
    radii: &RadiusTable,
) -> MaskHit {
    let (mut best_score, mut top_score) = (0u8, 0u8);
    let mut hit = MaskHit {
        label: NO_LABEL,
        in_radii: None,
    };
    for bm in prepared {
        let Some(val) = bm.value_at(u, v) else {
            continue;
        };
        if bm.argmaxed {
            // Argmaxed: val is a class index. First hit wins.
            if val == UNCLASSIFIED {
                continue;
            }
            let in_radii = radii.contains(val);
            if top_score < u8::MAX {
                top_score = u8::MAX;
                hit.in_radii = Some(in_radii);
            }
            if !in_radii {
                hit.label = (val, bm.instance_id, bm.track_id);
                return hit;
            }
        } else if val >= MASK_THRESHOLD {
            // Single-channel confidence: pick highest above threshold.
            let in_radii = radii.contains(bm.class_idx);
            if val > top_score {
                top_score = val;
                hit.in_radii = Some(in_radii);
            }
            if !in_radii && val > best_score {
                best_score = val;
                hit.label = (bm.class_idx, bm.instance_id, bm.track_id);
            }
        }
    }
    hit
}

/// Look up a point in the image, then the points [`MASK_EDGE_TOLERANCE`]
/// around it, until one has a label.
fn lookup_point_near_masks(
    u: f32,
    v: f32,
    prepared: &[Arc<PreparedBoxMask>],
    radii: &RadiusTable,
) -> MaskHit {
    let mut near = MaskHit {
        label: NO_LABEL,
        in_radii: None,
    };
    let around = EDGE_OFFSETS.iter().map(|&(sin_a, cos_a)| {
        (
            u + MASK_EDGE_TOLERANCE * sin_a,
            v + MASK_EDGE_TOLERANCE * cos_a,
        )
    });
    for (u, v) in std::iter::once((u, v)).chain(around) {
        if !check_in_bounds(&u, &v) {
            continue;
        }
        let hit = lookup_point_in_masks(u, v, prepared, radii);
        near.in_radii = near.in_radii.or(hit.in_radii);
        if hit.label.0 != UNCLASSIFIED {
            near.label = hit.label;
            break;
        }
    }
    near
}

/// Remove outlier points from each instance based on depth. Points farther
/// than MAX_INSTANCE_DEPTH_SPREAD from the median depth are reset to unclassified.
///
/// Points marked in `shared`, which has one value per point, do not count
/// towards the median unless the instance has no others.
fn filter_depth_outliers(frame: &mut FusionFrame, shared: &[bool]) {
    let n = frame.len;

    // Pre-compute all depths in a single SIMD-accelerated pass
    let mut all_depths = vec![0.0f32; n];
    simd::magnitude3_f32(&frame.x[..n], &frame.y[..n], &frame.z[..n], &mut all_depths);

    // Group point indices by instance_id
    let mut instance_points: HashMap<u16, Vec<usize>> = HashMap::new();
    for (i, &inst) in frame.instance_id[..n].iter().enumerate() {
        if inst > 0 {
            instance_points.entry(inst).or_default().push(i);
        }
    }

    for indices in instance_points.values() {
        if indices.len() < 2 {
            continue;
        }
        // Gather pre-computed depths and find median
        let own = indices.iter().filter(|&&i| !shared[i]);
        let mut depths: Vec<f32> = own.map(|&i| all_depths[i]).collect();
        if depths.is_empty() {
            depths.extend(indices.iter().map(|&i| all_depths[i]));
        }
        depths.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = depths[depths.len() / 2];

        // Remove points too far from the median
        for &idx in indices {
            if (all_depths[idx] - median).abs() > MAX_INSTANCE_DEPTH_SPREAD {
                frame.vision_class[idx] = UNCLASSIFIED;
                frame.instance_id[idx] = 0;
                frame.track_id[idx] = 0;
            }
        }
    }
}

/// Fuse per-box instance masks with projected lidar points.
/// Each per-box mask is placed at its detection box coordinates in image space.
/// Classes in `radii` are left out.
fn boxed_mask_fusion(
    frame: &mut FusionFrame,
    prepared: &[Arc<PreparedBoxMask>],
    ids: &HashMap<u32, Vec<usize>>,
    radii: &RadiusTable,
) {
    if frame.has_clusters() {
        boxed_mask_fusion_clustered(frame, prepared, ids, radii);
    } else {
        boxed_mask_fusion_no_cluster(frame, prepared, radii);
    }
}

fn boxed_mask_fusion_no_cluster(
    frame: &mut FusionFrame,
    prepared: &[Arc<PreparedBoxMask>],
    radii: &RadiusTable,
) {
    let mut shared = vec![false; frame.len];
    for (i, shared) in shared.iter_mut().enumerate() {
        let hit = lookup_point_near_masks(frame.proj_u[i], frame.proj_v[i], prepared, radii);
        if hit.label.0 != UNCLASSIFIED {
            (
                frame.vision_class[i],
                frame.instance_id[i],
                frame.track_id[i],
            ) = hit.label;
            *shared = hit.in_radii == Some(true);
        }
    }

    filter_depth_outliers(frame, &shared);
}

/// Label each cluster from the masks that hold its points. The points a class in
/// `radii` holds over the others are shared, and so are those in no mask when
/// such classes hold more of the cluster than the others do.
fn boxed_mask_fusion_clustered(
    frame: &mut FusionFrame,
    prepared: &[Arc<PreparedBoxMask>],
    clusters: &HashMap<u32, Vec<usize>>,
    radii: &RadiusTable,
) {
    let mut shared = vec![false; frame.len];
    let mut outside = Vec::new();
    for point_indices in clusters.values() {
        // Majority vote on instance_id among projected pixels in this cluster
        let mut votes: HashMap<u16, (u8, u32, usize)> = HashMap::new();
        let (mut in_radii, mut others) = (0, 0);
        outside.clear();
        for &idx in point_indices {
            let u = frame.proj_u[idx];
            let v = frame.proj_v[idx];
            if !check_in_bounds(&u, &v) {
                outside.push(idx);
                continue;
            }
            let hit = lookup_point_in_masks(u, v, prepared, radii);
            match hit.in_radii {
                None => outside.push(idx),
                Some(false) => others += 1,
                Some(true) => {
                    in_radii += 1;
                    shared[idx] = true;
                }
            }
            let (cls, inst, trk) = hit.label;
            if cls != UNCLASSIFIED {
                let entry = votes.entry(inst).or_insert((cls, trk, 0));
                entry.2 += 1;
            }
        }
        if in_radii > others {
            outside.iter().for_each(|&idx| shared[idx] = true);
        }
        // Pick the instance with the most votes
        if let Some((&best_inst, &(best_class, best_track, _))) =
            votes.iter().max_by_key(|(_, (_, _, count))| *count)
        {
            for &idx in point_indices {
                frame.vision_class[idx] = best_class;
                frame.instance_id[idx] = best_inst;
                frame.track_id[idx] = best_track;
            }
        }
    }

    filter_depth_outliers(frame, &shared);
}

fn get_fusion_class(
    frame: &mut FusionFrame,
    fusion_predictions: &[Box2D],
    ids: &HashMap<u32, Vec<usize>>,
) {
    if frame.has_clusters() {
        grid_nearest_cluster(fusion_predictions, frame, ids);
    } else {
        grid_nearest_point_no_cluster(fusion_predictions, frame);
    }
}

#[instrument(skip_all)]
async fn publish_bbox3d(
    bbox_publ: Option<&Publisher<'_>>,
    ts_id: TimestampId,
    header: &CloudHeader,
    frame: &FusionFrame,
    ids: &HashMap<u32, Vec<usize>>,
) {
    if bbox_publ.is_none() {
        return;
    }
    // Only create 3d bbox message when there are cluster IDs and bbox publishing is
    // enabled
    if !frame.has_clusters() {
        return;
    }

    let bbox_publ = bbox_publ.unwrap();
    let (buf_bbox, enc_bbox) = get_3d_bbox(header, frame, ids);

    put_stamped(bbox_publ, buf_bbox, enc_bbox, ts_id, header.stamp).await;
}

/// Publish the output cloud. Returns false when the publication fails, and true
/// when there is no publisher.
#[instrument(skip_all)]
async fn publish_output(
    publ: Option<&Publisher<'_>>,
    ts_id: TimestampId,
    frame: &FusionFrame,
    header: &CloudHeader,
    source: PCDSource,
    has_fusion_model: bool,
) -> bool {
    let publ = match publ {
        Some(p) => p,
        None => return true,
    };
    let pcd = if has_fusion_model {
        serialize_classes(frame, header, source)
    } else {
        serialize_late_fusion(frame, header, source)
    };
    let buf = ZBytes::from(pcd.into_cdr());
    let enc = Encoding::APPLICATION_CDR.with_schema("sensor_msgs/msg/PointCloud2");
    put_stamped(publ, buf, enc, ts_id, header.stamp).await
}

#[instrument(skip_all)]
#[allow(clippy::too_many_arguments)]
async fn publish_grid(
    grid_publ: Option<&Publisher<'_>>,
    ts_id: TimestampId,
    header: &CloudHeader,
    frame: &FusionFrame,
    point_tracker: &mut ByteTrack,
    bins_data: (&mut [Vec<Bin>], u128),
    args: &Args,
    ids: &HashMap<u32, Vec<usize>>,
) {
    if grid_publ.is_none() {
        return;
    };
    let grid_publ = grid_publ.unwrap();
    let (buf_grid, enc_grid) = if frame.has_clusters() {
        get_occupied_cluster(header, frame, ids, point_tracker)
    } else {
        let (bins, frame_index) = bins_data;
        get_occupied_no_cluster(header, frame, bins, frame_index, args)
    };
    put_stamped(grid_publ, buf_grid, enc_grid, ts_id, header.stamp).await;
}

// Gets 3D bounding boxes from the PCD points. Any classified cluster
// (vision_class != UNCLASSIFIED) will get a 3D bounding box generated.
// It is assumed that all points in the same cluster ID will have the same class.
fn get_3d_bbox(
    header: &CloudHeader,
    frame: &FusionFrame,
    cluster_ids: &HashMap<u32, Vec<usize>>,
) -> (ZBytes, Encoding) {
    let (classes, instances) = frame.object_labels();
    let mut bbox_owned: Vec<(f32, f32, f32, f32, f32, String, String)> = Vec::new();
    for inds in cluster_ids.values() {
        if inds.is_empty() {
            continue;
        }

        // assumes that all points with the same class ID has the same class
        let class = classes[inds[0]];
        if class == UNCLASSIFIED {
            continue;
        }

        // get the max and min x,y,z values of the cluster
        let (mut x_max, mut y_max, mut z_max) = (
            -UNINITIALIZED_COORD,
            -UNINITIALIZED_COORD,
            -UNINITIALIZED_COORD,
        );
        let (mut x_min, mut y_min, mut z_min) = (
            UNINITIALIZED_COORD,
            UNINITIALIZED_COORD,
            UNINITIALIZED_COORD,
        );

        for ind in inds.iter() {
            debug_assert_eq!(class, classes[*ind]);
            x_max = x_max.max(frame.x[*ind]);
            x_min = x_min.min(frame.x[*ind]);

            y_max = y_max.max(frame.y[*ind]);
            y_min = y_min.min(frame.y[*ind]);

            z_max = z_max.max(frame.z[*ind]);
            z_min = z_min.min(frame.z[*ind]);
        }

        // Add a 3D box using the max and min x,y,z values
        // TODO: Add 3D tracking to improve smoothness
        let inst = instances[inds[0]];
        bbox_owned.push((
            -(y_max + y_min) / 2.0, // optical frame: positive X is right
            -(z_max + z_min) / 2.0, // optical frame: positive Y is down
            y_max - y_min,
            z_max - z_min,
            (x_max + x_min) / 2.0,
            class.to_string(),
            if inst > 0 {
                inst.to_string()
            } else {
                String::new()
            },
        ));
    }
    let bbox_3d: Vec<DetectBoxView> = bbox_owned
        .iter()
        .map(|(cx, cy, w, h, dist, label, track_id)| DetectBoxView {
            center_x: *cx,
            center_y: *cy,
            width: *w,
            height: *h,
            label,
            score: 1.0,
            distance: *dist,
            speed: 0.0,
            track_id,
            track_lifetime: 0,
            track_created: header.stamp,
        })
        .collect();
    let new_msg = Detect::builder()
        .stamp(header.stamp)
        .frame_id(header.frame_id.as_str())
        .input_timestamp(header.stamp)
        .model_time(Time { sec: 0, nanosec: 0 })
        .output_time(header.stamp)
        .boxes(&bbox_3d)
        .build()
        .expect("valid Detect");
    let msg = ZBytes::from(new_msg.into_cdr());
    let enc = Encoding::APPLICATION_CDR.with_schema("edgefirst_msgs/msg/Detect");
    (msg, enc)
}

async fn tf_static(session: Session) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let publ = session.declare_publisher("tf_static").await?;
    let ts_id = stamp::timestamp_id(&session);
    let enc = Encoding::APPLICATION_CDR.with_schema("geometry_msgs/msg/TransformStamped");
    let mut interval = tokio::time::interval(Duration::from_secs(1));
    loop {
        interval.tick().await;
        let now = stamp::now_stamp();
        let msg = build_tf_msg(now)?;
        put_stamped(&publ, ZBytes::from(msg.into_cdr()), enc.clone(), ts_id, now).await;
    }
}

fn build_tf_msg(
    stamp: Time,
) -> Result<TransformStamped<Vec<u8>>, edgefirst_schemas::cdr::CdrError> {
    TransformStamped::builder()
        .stamp(stamp)
        .frame_id(BASE_LINK_FRAME_ID)
        .child_frame_id(format!("{BASE_LINK_FRAME_ID}_optical"))
        .transform(Transform {
            translation: Vector3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            // Un-normalized quaternion; will be normalized by UnitQuaternion::new_normalize
            // in transform.rs when applied
            rotation: Quaternion {
                x: -1.0,
                y: 1.0,
                z: -1.0,
                w: 1.0,
            },
        })
        .build()
}

#[instrument(skip_all)]
// For each predicted grid box, find the nearest point in the PCD. If the
// nearest point is within 2m, set the class of the point to the class of the
// grid box
fn grid_nearest_point_no_cluster(fusion_predictions: &[Box2D], frame: &mut FusionFrame) {
    for b in fusion_predictions {
        let mut min_dist2 = f32::MAX;
        let mut min_point_ind = 0;
        for ind in 0..frame.len {
            let dist2 = (frame.x[ind] - b.center_x).powi(2) + (frame.y[ind] - b.center_y).powi(2);
            if dist2 < min_dist2 {
                min_dist2 = dist2;
                min_point_ind = ind;
            }
        }
        if min_dist2 < MAX_CLASSIFICATION_DISTANCE * MAX_CLASSIFICATION_DISTANCE {
            frame.fusion_class[min_point_ind] = b.label;
        }
    }
}

// For each predicted grid box, find the nearest cluster in the PCD. If the
// nearest cluster is within 2m, set the class of all points in the cluster to
// the class of the grid box
fn grid_nearest_cluster(
    fusion_predictions: &[Box2D],
    frame: &mut FusionFrame,
    clusters: &HashMap<u32, Vec<usize>>,
) {
    for b in fusion_predictions {
        let mut min_dist2 = f32::MAX;
        let mut min_point_ind = 0;
        for ind in 0..frame.len {
            if frame.cluster_id[ind] == 0 {
                continue;
            }

            let dist2 = (frame.x[ind] - b.center_x).powi(2) + (frame.y[ind] - b.center_y).powi(2);
            if dist2 < min_dist2 {
                min_dist2 = dist2;
                min_point_ind = ind;
            }
        }
        if min_dist2 > MAX_CLASSIFICATION_DISTANCE * MAX_CLASSIFICATION_DISTANCE {
            continue;
        }
        let cluster_id = frame.cluster_id[min_point_ind];
        if cluster_id == 0 {
            continue;
        }
        if let Some(indices) = clusters.get(&cluster_id) {
            for ind in indices {
                frame.fusion_class[*ind] = b.label;
            }
        }
    }
}

/// For each point, get the class of the point using the projection onto the
/// semantic segmentation mask (already argmax'd by `process_mask`).
/// The mask pixel value is used directly as the class index, including
/// background — fusion does not interpret classes.
///
/// Note: edge-tolerance (checking surrounding pixels for unclassified points)
/// was removed because it relied on class 0 meaning "background". With the
/// UNCLASSIFIED sentinel, all argmax results are valid classes.
#[instrument(skip_all)]
fn late_fusion_no_cluster(frame: &mut FusionFrame, mask: &ProcessedMask) {
    let mask_height = mask.height as usize;
    let mask_width = mask.width as usize;
    let index_mask = |x: f32, y: f32| -> u8 {
        let x = (x * mask_width as f32) as usize;
        let y = (y * mask_height as f32) as usize;
        mask.mask[y * mask_width + x]
    };

    for i in 0..frame.len {
        let x = frame.proj_u[i];
        let y = frame.proj_v[i];
        if !check_in_bounds(&x, &y) {
            continue;
        }
        frame.vision_class[i] = index_mask(x, y);
    }
}

fn check_in_bounds(x: &f32, y: &f32) -> bool {
    (0.0..1.0).contains(x) && (0.0..1.0).contains(y)
}

/// For each mask instance, (found using flood fill of the mask), find the most
/// common cluster ID that projects only the mask. All points with that cluster
/// ID will become the class of that mask instance.
/// Assumes that the mask is already argmax'd
#[instrument(skip_all)]
fn late_fusion_clustered(
    frame: &mut FusionFrame,
    mask: &ProcessedMask,
    clusters: &HashMap<u32, Vec<usize>>,
    channels: usize,
    background_index: i16,
) {
    let mask_height = mask.height as usize;
    let mask_width = mask.width as usize;
    let index_mask = |x: f32, y: f32| -> u8 {
        let x = (x * mask_width as f32) as usize;
        let y = (y * mask_height as f32) as usize;
        mask.mask[y * mask_width + x]
    };

    // Determine which class to skip during instance detection so background
    // doesn't form one giant blob claiming all clusters.
    // Guard against selecting UNCLASSIFIED as a skip class (sentinel collision).
    let skip_class = match background_index {
        i if i < 0 && channels > 1 && (channels - 1) < UNCLASSIFIED as usize => {
            Some((channels - 1) as u8)
        }
        i if i >= 0 && (i as usize) < channels && i as u8 != UNCLASSIFIED => Some(i as u8),
        i => {
            if channels > 1 {
                warn!(
                    "background_index {} invalid for {channels} channels; \
                     instance detection will include background",
                    i
                );
            }
            None
        }
    };
    let bbox_2d = mask_instance(&mask.mask, mask_width, skip_class);
    let mut bbox_id = Vec::new();
    for b in &bbox_2d {
        let mut bbox_cluster_ids = Vec::new();
        for i in 0..frame.len {
            let x = frame.proj_u[i];
            let y = frame.proj_v[i];
            if (0.0..1.0).contains(&y)
                && (0.0..1.0).contains(&x)
                && (b.center_x - x).abs() <= b.width / 2.0
                && (b.center_y - y).abs() <= b.height / 2.0
                && frame.cluster_id[i] > 0
                && index_mask(x, y) == b.label
            {
                bbox_cluster_ids.push(frame.cluster_id[i]);
            }
        }
        if let Some(cluster_id) = mode_slice(&bbox_cluster_ids) {
            bbox_id.push(*cluster_id);
        }
    }
    for (box2d, cluster_id) in bbox_2d.into_iter().zip(bbox_id) {
        if let Some(indices) = clusters.get(&cluster_id) {
            for i in indices {
                frame.vision_class[*i] = box2d.label;
            }
        }
    }
}

/// Checks if there are any cluster IDs in the PCD and builds the cluster map.
/// Noise points (id == 0) are not included in the HashMap.
fn get_cluster_ids(frame: &FusionFrame) -> HashMap<u32, Vec<usize>> {
    let mut cluster_ids: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &id) in frame.cluster_id.iter().enumerate() {
        if id == 0 {
            // we ignore noise points
            continue;
        }
        cluster_ids.entry(id).or_default().push(i);
    }
    cluster_ids
}

fn centroids_get_class(cluster_ids: &HashMap<u32, Vec<usize>>, frame: &FusionFrame) -> FusionFrame {
    let capacity = cluster_ids.len();
    let mut centroid = FusionFrame::new(capacity);
    let (classes, instances) = frame.object_labels();

    for id in cluster_ids {
        // sanity check, should not have cluster_ids with no points
        if id.1.is_empty() {
            continue;
        }
        let vision_class = classes[id.1[0]];
        let fusion_class = frame.fusion_class[id.1[0]];
        let instance_id = instances[id.1[0]];
        let mut xyzv = id.1.iter().fold([0.0, 0.0, 0.0, 0.0], |mut xyzv, ind| {
            xyzv[0] += frame.x[*ind];
            xyzv[1] += frame.y[*ind];
            xyzv[2] += frame.z[*ind];
            xyzv
        });
        for v in xyzv.iter_mut() {
            *v /= id.1.len() as f32
        }

        centroid.x.push(xyzv[0]);
        centroid.y.push(xyzv[1]);
        centroid.z.push(xyzv[2]);
        centroid.cluster_id.push(*id.0);
        centroid.vision_class[centroid.len] = vision_class;
        centroid.fusion_class[centroid.len] = fusion_class;
        centroid.instance_id[centroid.len] = instance_id;
        centroid.len += 1;
    }
    centroid
}

/// Update centroid classes using the ByteTrack multi-object tracker.
fn centroids_update_tracker_classes(
    centroid: &mut FusionFrame,
    point_tracker: &mut ByteTrack,
    timestamp: u64,
) {
    let mut boxes: Vec<TrackerBox> = (0..centroid.len)
        .map(|ind| TrackerBox {
            xmin: centroid.x[ind] - 0.5,
            xmax: centroid.x[ind] + 0.5,
            ymin: centroid.y[ind] - 0.5,
            ymax: centroid.y[ind] + 0.5,
            score: if centroid.vision_class[ind] != UNCLASSIFIED
                || centroid.fusion_class[ind] != UNCLASSIFIED
            {
                1.0
            } else {
                0.3
            },
            vision_class: centroid.vision_class[ind],
            fusion_class: centroid.fusion_class[ind],
        })
        .collect();
    let track_info = point_tracker.update(&mut boxes, timestamp);
    for (i, inf) in track_info.into_iter().enumerate() {
        if inf.is_none() {
            continue;
        }
        let uuid = inf.unwrap().uuid;
        let tracklet = point_tracker
            .get_tracklet_from_uuid(&uuid)
            .expect("Got invalid UUID for track match");
        if tracklet.last_updated_high_conf
            + ((point_tracker.settings.track_extra_lifespan * 1e9) as u64)
            < timestamp
        {
            continue;
        }
        if boxes[i].vision_class == UNCLASSIFIED {
            if let Some(hist) = point_tracker.uuid_class_histogram.get(&uuid) {
                centroid.vision_class[i] = hist.majority_vision();
            }
        }
        if boxes[i].fusion_class == UNCLASSIFIED {
            if let Some(hist) = point_tracker.uuid_class_histogram.get(&uuid) {
                centroid.fusion_class[i] = hist.majority_fusion();
            }
        }
    }
}

fn centroids_add_tracks(centroid: &mut FusionFrame, point_tracker: &mut ByteTrack, timestamp: u64) {
    for i in point_tracker.get_tracklets() {
        if i.last_updated == timestamp {
            continue;
        }
        if i.last_updated_high_conf + ((point_tracker.settings.track_extra_lifespan * 1e9) as u64)
            < timestamp
        {
            continue;
        }
        if i.count < 5 {
            continue;
        }
        // this track wasn't updated

        let predicted = i.get_predicted_location();
        let px = (predicted.xmin + predicted.xmax) / 2.0;
        let py = (predicted.ymin + predicted.ymax) / 2.0;

        centroid.x.push(px);
        centroid.y.push(py);
        centroid.z.push(0.0);
        centroid.cluster_id.push(0);
        // Extend annotation arrays
        let hist = point_tracker.uuid_class_histogram.get(&i.id);
        let vc = hist.map_or(UNCLASSIFIED, |h| h.majority_vision());
        let fc = hist.map_or(UNCLASSIFIED, |h| h.majority_fusion());
        if centroid.len >= centroid.vision_class.len() {
            centroid.reflect.push(0);
            centroid.vision_class.push(vc);
            centroid.fusion_class.push(fc);
            centroid.instance_id.push(0);
            centroid.track_id.push(0);
        } else {
            centroid.reflect[centroid.len] = 0;
            centroid.vision_class[centroid.len] = vc;
            centroid.fusion_class[centroid.len] = fc;
            centroid.instance_id[centroid.len] = 0;
            centroid.track_id[centroid.len] = 0;
        }
        centroid.len += 1;
        trace!("added extra point");
    }
}

/// Returns the centroid of classified clusters. All points in a cluster should
/// have the same class.
fn get_occupied_cluster(
    header: &CloudHeader,
    frame: &FusionFrame,
    cluster_ids: &HashMap<u32, Vec<usize>>,
    point_tracker: &mut ByteTrack,
) -> (ZBytes, Encoding) {
    let mut centroid = centroids_get_class(cluster_ids, frame);
    let timestamp = stamp::mono_ns();
    centroids_update_tracker_classes(&mut centroid, point_tracker, timestamp);
    centroids_add_tracks(&mut centroid, point_tracker, timestamp);

    let pcd = serialize_grid(&centroid, header);
    let buf = ZBytes::from(pcd.into_cdr());
    let enc = Encoding::APPLICATION_CDR.with_schema("sensor_msgs/msg/PointCloud2");

    (buf, enc)
}

fn update_bins(frame: &FusionFrame, bins: &mut [Vec<Bin>], args: &Args) {
    let n = frame.len;
    let (classes, _) = frame.object_labels();

    // Batch-compute range and angle using SIMD-accelerated functions
    let mut ranges = vec![0.0f32; n];
    let mut angles = vec![0.0f32; n];
    simd::magnitude3_f32(&frame.x[..n], &frame.y[..n], &frame.z[..n], &mut ranges);
    simd::atan2_f32(&frame.y[..n], &frame.x[..n], &mut angles);

    // Convert radians to degrees and assign bins (scalar — involves Vec pushes)
    for ind in 0..n {
        let mut angle = angles[ind].to_degrees();
        let mut range = ranges[ind];

        angle = angle.clamp(args.angle_bin_limit[0], args.angle_bin_limit[1] - 0.001);
        range = range.clamp(args.range_bin_limit[0], args.range_bin_limit[1] - 0.001);

        let i = ((angle - args.angle_bin_limit[0]) / args.angle_bin_width).floor() as usize;
        let j = ((range - args.range_bin_limit[0]) / args.range_bin_width).floor() as usize;
        let vision_class = classes[ind];
        if vision_class != UNCLASSIFIED {
            bins[i][j].vision_classes.push(vision_class);
        }

        let fusion_class = frame.fusion_class[ind];
        if fusion_class != UNCLASSIFIED {
            bins[i][j].fusion_classes.push(fusion_class);
        }
    }
}

fn mark_grid_one_column(
    bins: &mut [Vec<Bin>],
    frame_index: u128,
    angle_found_occupied: &mut [bool],
    args: &Args,
) {
    for i in 0..bins.len() {
        for j in 0..bins[i].len() {
            let sum0 = get_val_in_bin(bins, i as i32, j as i32, 0, 0);
            let sum1 = get_val_in_bin(bins, i as i32, j as i32, 0, -1);
            let sum2 = get_val_in_bin(bins, i as i32, j as i32, 0, -2);
            if sum0 >= args.threshold {
                mark_grid(&mut bins[i][j], frame_index);
                angle_found_occupied[i] = true;
                // don't check more ranges
                break;
            }
            if j >= 1 && sum0 + sum1 >= args.threshold {
                mark_grid(&mut bins[i][j - 1], frame_index);
                angle_found_occupied[i] = true;
                // don't check more ranges
                break;
            }
            if j >= 2 && sum0 + sum1 + sum2 >= args.threshold {
                mark_grid(&mut bins[i][j - 2], frame_index);
                angle_found_occupied[i] = true;
                // don't check more ranges
                break;
            }
        }
    }
}

fn mark_cell_three_column(
    i: usize,
    j: usize,
    bins: &mut [Vec<Bin>],
    frame_index: u128,
    angle_found_occupied: &mut [bool],
    args: &Args,
) -> bool {
    let mut sum0 = get_val_in_bin(bins, i as i32, j as i32, 0, 0);
    let mut sum1 = get_val_in_bin(bins, i as i32, j as i32, 0, -1);
    let mut sum2 = get_val_in_bin(bins, i as i32, j as i32, 0, -2);
    if 0 < i && !angle_found_occupied[i - 1] {
        sum0 += get_val_in_bin(bins, i as i32, j as i32, -1, 0);
        sum1 += get_val_in_bin(bins, i as i32, j as i32, -1, -1);
        sum2 += get_val_in_bin(bins, i as i32, j as i32, -1, -2);
    }
    if i + 1 < bins.len() && !angle_found_occupied[i + 1] {
        sum0 += get_val_in_bin(bins, i as i32, j as i32, 1, 0);
        sum1 += get_val_in_bin(bins, i as i32, j as i32, 1, -1);
        sum2 += get_val_in_bin(bins, i as i32, j as i32, 1, -2);
    }

    let mut set_bins_occupied = |i: usize, bins: &mut [Vec<Bin>]| {
        angle_found_occupied[i] = true;
        if 0 < i {
            angle_found_occupied[i - 1] = true;
        }
        if i + 1 < bins.len() {
            angle_found_occupied[i + 1] = true;
        }
    };

    if sum0 >= args.threshold {
        mark_grid(&mut bins[i][j], frame_index);
        set_bins_occupied(i, bins);
        // don't check more ranges
        return true;
    }
    if j >= 1 && sum0 + sum1 >= args.threshold {
        mark_grid(&mut bins[i][j - 1], frame_index);
        set_bins_occupied(i, bins);
        // don't check more ranges
        return true;
    }
    if j >= 2 && sum0 + sum1 + sum2 >= args.threshold {
        mark_grid(&mut bins[i][j - 2], frame_index);
        set_bins_occupied(i, bins);
        // don't check more ranges
        return true;
    }
    false
}

fn mark_grid_three_column(
    bins: &mut [Vec<Bin>],
    frame_index: u128,
    angle_found_occupied: &mut [bool],
    args: &Args,
) {
    for i in 0..bins.len() {
        for j in 0..bins[i].len() {
            if mark_cell_three_column(i, j, bins, frame_index, angle_found_occupied, args) {
                break;
            }
        }
    }
}

fn find_marked_bins(bins: &[Vec<Bin>], frame_index: u128, args: &Args) -> FusionFrame {
    let mut grid_frame = FusionFrame::new(0);

    let mut angle_found_marked = vec![false; bins.len()];
    for thresh in 0..=args.bin_delay {
        for i in 0..bins.len() {
            if angle_found_marked[i] {
                continue;
            }
            for j in 0..bins[i].len() {
                if bins[i][j].first_marked != u128::MAX
                    && frame_index - bins[i][j].first_marked >= args.bin_delay
                    && frame_index - bins[i][j].last_masked <= thresh
                {
                    let (x, y, vision, fusion) = draw_point(bins, i, j, args);
                    grid_frame.x.push(x);
                    grid_frame.y.push(y);
                    grid_frame.z.push(0.0);
                    grid_frame.reflect.push(0);
                    grid_frame.vision_class.push(vision);
                    grid_frame.fusion_class.push(fusion);
                    grid_frame.instance_id.push(0);
                    grid_frame.track_id.push(0);
                    grid_frame.len += 1;
                    angle_found_marked[i] = true;
                    // don't check more ranges
                    break;
                }
            }
        }
    }
    grid_frame
}

/// Do a grid and highlight the grid based on point classes
fn get_occupied_no_cluster(
    header: &CloudHeader,
    frame: &FusionFrame,
    bins: &mut [Vec<Bin>],
    frame_index: u128,
    args: &Args,
) -> (ZBytes, Encoding) {
    update_bins(frame, bins, args);

    let mut angle_found_occupied = vec![false; bins.len()];
    mark_grid_one_column(bins, frame_index, &mut angle_found_occupied, args);
    mark_grid_three_column(bins, frame_index, &mut angle_found_occupied, args);

    let grid_frame = find_marked_bins(bins, frame_index, args);
    let pcd = serialize_grid(&grid_frame, header);
    let buf = ZBytes::from(pcd.into_cdr());
    let enc = Encoding::APPLICATION_CDR.with_schema("sensor_msgs/msg/PointCloud2");

    (buf, enc)
}

/// Returns the mode of the slice. Returns None if the slice is empty.
/// From https://stackoverflow.com/a/50000027
fn mode_slice<T: Ord + Hash>(numbers: &[T]) -> Option<&T> {
    let mut counts = HashMap::new();

    numbers.iter().max_by_key(|&n| {
        let count = counts.entry(n).or_insert(0);
        *count += 1;
        *count
    })
}

fn clear_bins(bins: &mut Vec<Vec<Bin>>, curr: u128, args: &Args) {
    for i in bins {
        for j in i {
            j.vision_classes.clear();
            j.fusion_classes.clear();
            if j.last_masked + args.bin_delay < curr {
                j.first_marked = u128::MAX;
            }
        }
    }
}

fn get_val_in_bin(bins: &[Vec<Bin>], i: i32, j: i32, offset_i: i32, offset_j: i32) -> u32 {
    if i + offset_i < 0 {
        return 0;
    }
    if i + offset_i >= bins.len() as i32 {
        return 0;
    }

    if j + offset_j < 0 {
        return 0;
    }
    if j + offset_j > bins[0].len() as i32 {
        return 0;
    }

    let radar = bins[(i + offset_i) as usize][(j + offset_j) as usize]
        .fusion_classes
        .len() as u32;
    let vision = bins[(i + offset_i) as usize][(j + offset_j) as usize]
        .vision_classes
        .len() as u32;

    radar + vision
}

fn mark_grid(bin: &mut Bin, curr: u128) {
    bin.last_masked = curr;
    if bin.first_marked == u128::MAX {
        bin.first_marked = curr;
    }
}

fn draw_point(bins: &[Vec<Bin>], i: usize, j: usize, args: &Args) -> (f32, f32, u8, u8) {
    let vision_class = *mode_slice(bins[i][j].vision_classes.as_slice()).unwrap_or(&UNCLASSIFIED);
    let fusion_class = *mode_slice(bins[i][j].fusion_classes.as_slice()).unwrap_or(&UNCLASSIFIED);

    let angle = args.angle_bin_width * (i as f32 + 0.5) + args.angle_bin_limit[0];
    let range = args.range_bin_width * (j as f32 + 0.5) + args.range_bin_limit[0];
    let x = angle.to_radians().cos() * range;
    let y = angle.to_radians().sin() * range;
    (x, y, vision_class, fusion_class)
}

struct Bin {
    vision_classes: Vec<u8>,
    fusion_classes: Vec<u8>,
    last_masked: u128,
    first_marked: u128,
}

struct DrainRecvTimeoutSettings {
    initial_timeout: std::time::Duration,
    max_timeout: std::time::Duration,
    curr_timeout: std::time::Duration,
    multiplier: u32,
}

impl Default for DrainRecvTimeoutSettings {
    fn default() -> Self {
        Self {
            initial_timeout: Duration::from_secs(2),
            curr_timeout: Duration::from_secs(2),
            max_timeout: Duration::from_secs(3600),
            multiplier: 2,
        }
    }
}

/// If the receiver is empty, waits for the next message, otherwise returns the
/// most recent message on this receiver. The count is the number of older
/// messages discarded. If the receiver times out or is closed, returns None
async fn drain_recv(
    sub: &Subscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    timeout: &mut DrainRecvTimeoutSettings,
) -> Option<(Sample, u64)> {
    let mut drained = 0;
    if let Some(v) = sub.drain().inspect(|_| drained += 1).last() {
        Some((v, drained - 1))
    } else {
        match sub.recv_timeout(timeout.curr_timeout) {
            Ok(v) => match v {
                Some(v) => {
                    timeout.curr_timeout = timeout.initial_timeout;
                    Some((v, 0))
                }
                None => {
                    warn!(
                        "Timeout on {} after waiting for {:?}",
                        sub.key_expr(),
                        timeout.curr_timeout
                    );
                    timeout.curr_timeout =
                        (timeout.curr_timeout * timeout.multiplier).min(timeout.max_timeout);
                    None
                }
            },
            Err(e) => {
                error!("error receiving radar cube on {}: {:?}", sub.key_expr(), e);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use edgefirst_schemas::sensor_msgs::{point_field, PointFieldView};
    use zenoh::Wait;

    fn centroid_tracker(track_extra_lifespan: f32) -> ByteTrack {
        ByteTrack::new_with_settings(ByteTrackSettings {
            track_high_conf: 0.5,
            track_extra_lifespan,
            track_iou: 0.1,
            track_update: 0.25,
        })
    }

    /// One classified single-point cluster per x position, so each centroid's
    /// tracker box scores 1.0 and creates a tracklet.
    fn classified_clusters(xs: &[f32]) -> FusionFrame {
        let mut frame = FusionFrame::new(xs.len());
        for (i, x) in xs.iter().enumerate() {
            frame.x.push(*x);
            frame.y.push(0.0);
            frame.z.push(0.0);
            frame.cluster_id.push(i as u32 + 1);
            frame.vision_class[i] = 1;
        }
        frame.len = xs.len();
        frame
    }

    fn cloud_header(sec: i32) -> CloudHeader {
        CloudHeader {
            stamp: Time { sec, nanosec: 0 },
            frame_id: "radar".into(),
        }
    }

    #[test]
    fn centroid_tracker_uses_monotonic_time_not_stamps() {
        let mut tracker = centroid_tracker(0.01);
        let both = classified_clusters(&[5.0, 20.0]);
        let _ = get_occupied_cluster(
            &cloud_header(1_790_000_000),
            &both,
            &get_cluster_ids(&both),
            &mut tracker,
        );
        assert_eq!(tracker.get_tracklets().len(), 2);
        std::thread::sleep(Duration::from_millis(50));
        // A header stamp one hour in the past must not make the unmatched
        // track immortal: its lifetime runs on the monotonic clock.
        let one = classified_clusters(&[5.0]);
        let _ = get_occupied_cluster(
            &cloud_header(1_789_996_400),
            &one,
            &get_cluster_ids(&one),
            &mut tracker,
        );
        assert_eq!(tracker.get_tracklets().len(), 1);
        assert_eq!(tracker.get_tracklets()[0].count, 2);
    }

    #[test]
    fn centroid_tracks_survive_forward_stamp_jump() {
        let mut tracker = centroid_tracker(0.5);
        let both = classified_clusters(&[5.0, 20.0]);
        let _ = get_occupied_cluster(
            &cloud_header(1_790_000_000),
            &both,
            &get_cluster_ids(&both),
            &mut tracker,
        );
        // A stamp one hour ahead must not expire a track missed for one frame.
        let one = classified_clusters(&[5.0]);
        let _ = get_occupied_cluster(
            &cloud_header(1_790_003_600),
            &one,
            &get_cluster_ids(&one),
            &mut tracker,
        );
        assert_eq!(tracker.get_tracklets().len(), 2);
    }

    fn assert_parallel(frame: &FusionFrame) {
        let lens = [
            frame.x.len(),
            frame.y.len(),
            frame.z.len(),
            frame.reflect.len(),
            frame.vision_class.len(),
            frame.fusion_class.len(),
            frame.instance_id.len(),
            frame.track_id.len(),
        ];
        assert_eq!(lens, [frame.len; 8]);
    }

    #[test]
    fn grid_frames_have_one_value_per_point_in_every_vector() {
        let mut tracker = centroid_tracker(10.0);
        let both = classified_clusters(&[5.0, 20.0]);
        let ids = get_cluster_ids(&both);
        for timestamp in 1..=6 {
            let mut centroid = centroids_get_class(&ids, &both);
            centroids_update_tracker_classes(&mut centroid, &mut tracker, timestamp);
            assert_parallel(&centroid);
        }
        let one = classified_clusters(&[5.0]);
        let mut centroid = centroids_get_class(&get_cluster_ids(&one), &one);
        centroids_update_tracker_classes(&mut centroid, &mut tracker, 7);
        centroids_add_tracks(&mut centroid, &mut tracker, 7);
        assert_eq!(centroid.len, 2);
        assert_parallel(&centroid);

        let args = Args::try_parse_from(["edgefirst-fusion", "--bin-delay", "0"]).unwrap();
        let bins = vec![vec![Bin {
            vision_classes: vec![1],
            fusion_classes: vec![1],
            last_masked: 0,
            first_marked: 0,
        }]];
        let marked = find_marked_bins(&bins, 0, &args);
        assert_eq!(marked.len, 1);
        assert_parallel(&marked);
    }

    async fn local_session() -> Session {
        let mut cfg = zenoh::Config::default();
        cfg.insert_json5("scouting/multicast/enabled", "false")
            .unwrap();
        cfg.insert_json5("listen/endpoints", "[]").unwrap();
        zenoh::open(cfg).await.unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn output_layout_follows_the_source() {
        let session = local_session().await;
        let cases = [
            (PCDSource::Lidar, "", 21),
            (PCDSource::Radar, "", 20),
            (PCDSource::Lidar, "model.tflite", 17),
            (PCDSource::Radar, "model.tflite", 16),
        ];
        for (i, (source, model, point_step)) in cases.into_iter().enumerate() {
            let mut args = Args::try_parse_from(["edgefirst-fusion", "--model", model]).unwrap();
            args.normalize();
            let key = format!("test/output/{i}");
            let sub = session.declare_subscriber(key.clone()).await.unwrap();
            let zenoh = ZenohCtx {
                ts_id: stamp::timestamp_id(&session),
                source,
                pcd_sub: None,
                output_publ: Some(session.declare_publisher(key).await.unwrap()),
                grid_publ: None,
                bbox_publ: None,
            };
            let mut frame = classified_clusters(&[5.0, 20.0]);
            frame.reflect = vec![128, 255];

            publish(
                &zenoh,
                &args,
                &cloud_header(1),
                &frame,
                &HashMap::new(),
                &mut centroid_tracker(0.5),
                &mut [],
                0,
            )
            .await;

            let sample = sub.recv_async().await.unwrap();
            let pcd = PointCloud2::from_cdr(sample.payload().to_bytes().to_vec()).unwrap();
            assert_eq!(pcd.point_step(), point_step, "{source:?} model={model:?}");
            let has_reflect = pcd.fields().iter().any(|f| f.name == "reflect");
            assert_eq!(has_reflect, source == PCDSource::Lidar);
        }
    }

    const SCAN_BASE_NS: u64 = 1_790_000_000_000_000_000;
    const SCAN_PERIOD_NS: u64 = 100_000_000;

    /// LiDAR cloud number `i`: `3 + i % 4` points with values unique to the
    /// cloud and the point.
    fn scan(i: u64) -> Vec<u8> {
        let field = |name, offset, datatype| PointFieldView {
            name,
            offset,
            datatype,
            count: 1,
        };
        let points = 3 + i % 4;
        let mut data = Vec::new();
        for p in 0..points {
            for v in [i as f32 + 1.0, p as f32, -(p as f32)] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            data.push((i * 7 + p) as u8);
        }
        PointCloud2::builder()
            .stamp(stamp::ns_to_time(SCAN_BASE_NS + i * SCAN_PERIOD_NS))
            .frame_id("lidar")
            .height(1)
            .width(points as u32)
            .fields(&[
                field("x", 0, point_field::FLOAT32),
                field("y", 4, point_field::FLOAT32),
                field("z", 8, point_field::FLOAT32),
                field("reflect", 12, point_field::UINT8),
            ])
            .is_bigendian(false)
            .point_step(13)
            .row_step(data.len() as u32)
            .data(&data)
            .is_dense(true)
            .build()
            .unwrap()
            .into_cdr()
    }

    /// The bytes of x, y, z and reflect of every point.
    fn xyz_reflect(pcd: &PointCloud2<Vec<u8>>) -> Vec<Vec<u8>> {
        let fields = pcd.fields();
        let reflect = fields.iter().find(|f| f.name == "reflect").unwrap();
        pcd.data()
            .chunks_exact(pcd.point_step() as usize)
            .map(|p| [&p[..12], &[p[reflect.offset as usize]]].concat())
            .collect()
    }

    struct ScanRig {
        session: Session,
        input: Publisher<'static>,
        output: Subscriber<FifoChannelHandler<Sample>>,
        data: Mutexes,
        zenoh: ZenohCtx,
        args: Args,
    }

    async fn scan_rig(name: &str) -> ScanRig {
        let session = local_session().await;
        let (input_key, output_key) = (format!("test/{name}/in"), format!("test/{name}/out"));
        let info = CameraInfo::builder()
            .frame_id("camera")
            .height(480)
            .width(640)
            .k([500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0])
            .build()
            .unwrap();
        let mut args = Args::try_parse_from([
            "edgefirst-fusion",
            "--sync-wait",
            "0.02",
            "--max-model-age=0",
        ])
        .unwrap();
        args.normalize();
        ScanRig {
            input: session.declare_publisher(input_key.clone()).await.unwrap(),
            output: session
                .declare_subscriber(output_key.clone())
                .await
                .unwrap(),
            data: Mutexes {
                model_output: Arc::new(SyncedTopic::new("model/output", 8)),
                info: Arc::new(Mutex::new(Some(
                    CameraInfo::from_cdr(info.into_cdr()).unwrap(),
                ))),
                tf_static: Arc::new(Mutex::new(HashMap::new())),
                grid: Arc::new(SyncedTopic::new("fusion/grid", 4)),
                model_info: SharedLabels::default(),
                floor: SharedFloor::default(),
            },
            zenoh: ZenohCtx {
                ts_id: stamp::timestamp_id(&session),
                source: PCDSource::Lidar,
                pcd_sub: Some(session.declare_subscriber(input_key).await.unwrap()),
                output_publ: Some(session.declare_publisher(output_key).await.unwrap()),
                grid_publ: None,
                bbox_publ: None,
            },
            args,
            session,
        }
    }

    impl ScanRig {
        async fn turn(&self, state: &mut FusionState) {
            let sub = self.zenoh.pcd_sub.as_ref().unwrap();
            fusion_turn(sub, &self.data, &self.zenoh, &self.args, state).await;
        }
    }

    fn counts(stats: &stats::PairStats) -> [u64; 4] {
        [stats.received, stats.skipped, stats.published, stats.failed]
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_received_scan_is_skipped_published_or_failed() {
        let rig = scan_rig("counts").await;
        let mut state = FusionState::new(&rig.args);

        rig.input.put(scan(0)).await.unwrap();
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [1, 0, 1, 0]);
        assert_eq!(state.stats.work_ns.len(), 1);

        for i in 1..5 {
            rig.input.put(scan(i)).await.unwrap();
        }
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [5, 3, 2, 0]);
        assert_eq!(state.stats.work_ns.len(), 2);

        rig.input.put(vec![0u8; 3]).await.unwrap();
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [6, 3, 2, 1]);
        assert_eq!(state.stats.work_ns.len(), 3);

        let info = rig.data.info.lock().await.take();
        rig.input.put(scan(5)).await.unwrap();
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [7, 3, 2, 2]);
        assert_eq!(state.stats.work_ns.len(), 4);
        *rig.data.info.lock().await = info;

        rig.input.put(scan(6)).await.unwrap();
        rig.session.close().await.unwrap();
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [8, 3, 2, 3]);
        assert_eq!(state.stats.work_ns.len(), 5);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn counts_balance_and_clouds_are_intact_when_turns_stall() {
        const SCANS: u64 = 100;
        let rig = scan_rig("stall").await;
        let mut state = FusionState::new(&rig.args);
        let model_stamp = stamp::ns_to_time(SCAN_BASE_NS - 1);
        rig.data
            .model_output
            .push(model_stamp, model_with_stamp(model_stamp));

        for i in 0..2 {
            rig.input.put(scan(i)).await.unwrap();
        }
        rig.turn(&mut state).await;
        assert_eq!(counts(&state.stats), [2, 1, 1, 0]);

        let session = rig.session.clone();
        let key = rig.input.key_expr().clone();
        let producer = std::thread::spawn(move || {
            for i in 2..SCANS {
                let payload = if i % 9 == 4 { vec![0u8; 3] } else { scan(i) };
                session.put(&key, payload).wait().unwrap();
                std::thread::sleep(Duration::from_millis(3));
            }
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while state.stats.received < SCANS && std::time::Instant::now() < deadline {
            rig.turn(&mut state).await;
            let [received, skipped, published, failed] = counts(&state.stats);
            assert_eq!(received, skipped + published + failed);
        }
        let [received, _, published, _] = counts(&state.stats);
        if received == SCANS || producer.is_finished() {
            producer.join().expect("producer thread panicked");
        }
        assert_eq!(received, SCANS, "scans missing at the deadline");

        let outputs: Vec<Sample> = rig.output.drain().collect();
        assert_eq!(outputs.len() as u64, published);
        for sample in outputs {
            let out = PointCloud2::from_cdr(sample.payload().to_bytes().to_vec()).unwrap();
            let i = (stamp::time_to_ns(out.stamp()) - SCAN_BASE_NS) / SCAN_PERIOD_NS;
            let source = PointCloud2::from_cdr(scan(i)).unwrap();
            assert_eq!(out.stamp(), source.stamp());
            assert_eq!(out.frame_id(), source.frame_id());
            assert_eq!((out.height(), out.width()), (1, source.width()));
            assert_eq!(xyz_reflect(&out), xyz_reflect(&source));
        }
    }

    #[test]
    fn tf_msg_carries_given_stamp() {
        let stamp = Time {
            sec: 1_790_000_000,
            nanosec: 42,
        };
        let msg = build_tf_msg(stamp).expect("tf msg");
        assert_eq!(msg.stamp(), stamp);
        assert_eq!(msg.frame_id(), BASE_LINK_FRAME_ID);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn put_stamped_sets_sample_timestamp_to_stamp() {
        let session = local_session().await;
        let sub = session.declare_subscriber("test/stamped").await.unwrap();
        let publ = session.declare_publisher("test/stamped").await.unwrap();
        let stamp = Time {
            sec: 1_790_000_000,
            nanosec: 987_654_321,
        };
        put_stamped(
            &publ,
            ZBytes::from(vec![1u8]),
            Encoding::APPLICATION_CDR,
            stamp::timestamp_id(&session),
            stamp,
        )
        .await;
        let sample = sub.recv_async().await.unwrap();
        let ts = sample.timestamp().expect("timestamp attached");
        let got = ts.get_time().to_duration().as_nanos() as u64;
        assert!(got.abs_diff(stamp::time_to_ns(stamp)) <= 2);
    }

    fn model_with_stamp(stamp: Time) -> Model<Vec<u8>> {
        Model::builder()
            .stamp(stamp)
            .frame_id("camera_optical")
            .build()
            .expect("model")
    }

    #[tokio::test(flavor = "current_thread")]
    async fn select_model_picks_nearest_stamp() {
        let topic = SyncedTopic::new("model/output", 8);
        for ms in [0u64, 33, 66, 100] {
            let t = stamp::ns_to_time(1_790_000_000_000_000_000 + ms * 1_000_000);
            topic.push(t, model_with_stamp(t));
        }
        let target = 1_790_000_000_000_000_000 + 60 * 1_000_000;
        let mut stats = stats::PairStats::point_cloud();
        let m = select_model(
            &topic,
            target,
            50_000_000,
            Duration::ZERO,
            &mut stats,
            "fusion/radar",
        )
        .await
        .expect("paired");
        assert_eq!(
            stamp::time_to_ns(m.stamp()),
            1_790_000_000_000_000_000 + 66 * 1_000_000
        );
        assert_eq!(stats.paired, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unpaired_warning_is_logged_once() {
        let topic = SyncedTopic::new("model/output", 8);
        let t = stamp::ns_to_time(1_000_000_000_000_000_000);
        topic.push(t, model_with_stamp(t));
        let mut stats = stats::PairStats::point_cloud();
        for _ in 0..3 {
            assert!(select_model(
                &topic,
                1_790_000_000_000_000_000,
                100_000_000,
                Duration::ZERO,
                &mut stats,
                "fusion/radar",
            )
            .await
            .is_none());
        }
        assert_eq!(stats.too_far, 3);
        assert!(stats.warned_too_far);
    }

    fn grid_with_x(x: f32) -> grid::GridFrame {
        grid::GridFrame {
            predictions: vec![Box2D {
                center_x: x,
                ..Default::default()
            }],
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn select_grid_pairs_by_stamp() {
        const BASE: u64 = 1_790_000_000_000_000_000;
        const MS: u64 = 1_000_000;
        let grid: SharedGrid = Arc::new(SyncedTopic::new("fusion/grid", 4));
        let mut stats = stats::PairStats::point_cloud();
        assert!(
            select_grid(&grid, BASE, 100 * MS, &mut stats, "fusion/radar")
                .await
                .is_empty()
        );
        assert_eq!(stats.grid_missing, 1);
        assert_eq!(stats.missing, 0);

        for (ms, x) in [(0u64, 1.0), (55, 2.0), (110, 3.0)] {
            grid.push(stamp::ns_to_time(BASE + ms * MS), grid_with_x(x));
        }
        let p = select_grid(&grid, BASE + 60 * MS, 100 * MS, &mut stats, "fusion/radar").await;
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].center_x, 2.0);

        let p = select_grid(&grid, BASE + 900 * MS, 100 * MS, &mut stats, "fusion/radar").await;
        assert!(p.is_empty());
        assert_eq!(stats.grid_too_far, 1);
        assert_eq!(stats.too_far, 0);
        assert_eq!(
            stats.grid_delta_ns.summary().unwrap(),
            "grid_delta p50=-5.0ms p95=5.0ms max=5.0ms"
        );
        assert!(stats.warned_grid_too_far);
        assert!(!stats.warned_too_far);
    }

    fn make_box<'a>(
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        label: &'a str,
        track_id: &'a str,
    ) -> DetectBoxView<'a> {
        DetectBoxView {
            center_x: cx,
            center_y: cy,
            width: w,
            height: h,
            label,
            score: 1.0,
            distance: 0.0,
            speed: 0.0,
            track_id,
            track_lifetime: 0,
            track_created: Time { sec: 0, nanosec: 0 },
        }
    }

    fn make_model(boxes: &[DetectBoxView], masks: &[MaskView]) -> Model<Vec<u8>> {
        Model::builder()
            .boxes(boxes)
            .masks(masks)
            .build()
            .expect("valid Model")
    }

    fn mask_view<'a>(
        width: u32,
        height: u32,
        length: u32,
        encoding: &'a str,
        mask: &'a [u8],
        boxed: bool,
    ) -> MaskView<'a> {
        MaskView {
            height,
            width,
            length,
            encoding,
            mask,
            boxed,
        }
    }

    /// Helper to build a FusionFrame with projection data set.
    fn make_frame_with_proj(
        points: &[(f32, f32, f32)],
        cluster_ids: Option<&[u32]>,
        proj: &[[f32; 2]],
    ) -> FusionFrame {
        let n = points.len();
        let mut frame = FusionFrame::new(n);
        for (x, y, z) in points {
            frame.x.push(*x);
            frame.y.push(*y);
            frame.z.push(*z);
        }
        if let Some(cids) = cluster_ids {
            frame.cluster_id = cids.to_vec();
        }
        frame.proj_u = proj.iter().map(|p| p[0]).collect();
        frame.proj_v = proj.iter().map(|p| p[1]).collect();
        frame.len = n;
        frame
    }

    #[test]
    fn test_box_fusion_no_cluster_single_box() {
        let boxes = vec![make_box(0.5, 0.5, 0.4, 0.4, "3", "track-abc")];
        let proj = vec![[0.5, 0.5], [0.1, 0.1]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None, &proj);
        box_fusion_no_cluster(&mut frame, &boxes, None, &RadiusTable::NONE);

        assert_eq!(
            frame.vision_class[0], 3,
            "point inside box should get class 3"
        );
        assert_eq!(frame.instance_id[0], 1, "serial instance_id should be 1");
        assert_ne!(
            frame.track_id[0], 0,
            "tracked box should have non-zero track_id"
        );
        assert_eq!(
            frame.vision_class[1], UNCLASSIFIED,
            "point outside box should stay unclassified"
        );
        assert_eq!(
            frame.instance_id[1], 0,
            "point outside box should get instance 0"
        );
        assert_eq!(
            frame.track_id[1], 0,
            "point outside box should get track_id 0"
        );
    }

    #[test]
    fn test_box_fusion_no_cluster_no_track_id() {
        let boxes = vec![make_box(0.5, 0.5, 0.4, 0.4, "2", "")];
        let proj = vec![[0.5, 0.5]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0)], None, &proj);
        box_fusion_no_cluster(&mut frame, &boxes, None, &RadiusTable::NONE);

        assert_eq!(frame.vision_class[0], 2);
        assert_eq!(frame.instance_id[0], 1, "serial instance_id should be 1");
        assert_eq!(
            frame.track_id[0], 0,
            "empty track_id should produce track_id 0"
        );
    }

    #[test]
    fn test_box_fusion_clustered_assigns_whole_cluster() {
        let proj = vec![[0.5, 0.5], [0.55, 0.5], [0.6, 0.5]];
        let mut frame = make_frame_with_proj(
            &[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
            Some(&[10, 10, 20]),
            &proj,
        );
        let boxes = vec![make_box(0.55, 0.5, 0.2, 0.2, "5", "uuid-xyz")];
        let mut clusters: HashMap<u32, Vec<usize>> = HashMap::new();
        clusters.insert(10, vec![0, 1]);
        clusters.insert(20, vec![2]);

        box_fusion_clustered(&mut frame, &boxes, &clusters, None, &RadiusTable::NONE);

        assert_eq!(
            frame.vision_class[0], 5,
            "first point of winning cluster should get class"
        );
        assert_eq!(
            frame.vision_class[1], 5,
            "second point of winning cluster should get class"
        );
        assert_eq!(
            frame.instance_id[0], frame.instance_id[1],
            "all points in cluster get same instance"
        );
        assert_ne!(frame.instance_id[0], 0, "instance should be non-zero");
        assert_ne!(
            frame.track_id[0], 0,
            "track_id should be non-zero for tracked box"
        );
        assert_eq!(
            frame.track_id[0], frame.track_id[1],
            "all points in cluster get same track_id"
        );
        assert_eq!(
            frame.vision_class[2], UNCLASSIFIED,
            "losing cluster should not get class"
        );
        assert_eq!(
            frame.instance_id[2], 0,
            "losing cluster should not get instance"
        );
    }

    #[test]
    fn test_box_fusion_empty_boxes_returns_zeros() {
        let boxes: Vec<DetectBoxView> = vec![];
        let proj = vec![[0.5, 0.5], [0.3, 0.7]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None, &proj);
        box_fusion_no_cluster(&mut frame, &boxes, None, &RadiusTable::NONE);

        assert!(
            frame.vision_class.iter().all(|&c| c == UNCLASSIFIED),
            "all classes should be unclassified"
        );
        assert!(
            frame.instance_id.iter().all(|&i| i == 0),
            "all instances should be 0"
        );
        assert!(
            frame.track_id.iter().all(|&t| t == 0),
            "all track_ids should be 0"
        );
    }

    #[test]
    fn test_hash_track_id_deterministic() {
        // FNV-1a 32-bit of b"some-uuid-123" — verifiable in any language.
        assert_eq!(hash_track_id("some-uuid-123"), 0x781c_f9b2);
        assert_eq!(
            hash_track_id("some-uuid-123"),
            hash_track_id("some-uuid-123"),
            "same input must always produce the same hash"
        );
        assert_ne!(hash_track_id("some-uuid-123"), 0);
    }

    #[test]
    fn test_hash_track_id_empty_returns_zero() {
        assert_eq!(hash_track_id(""), 0, "empty track_id should return 0");
    }

    #[test]
    fn test_parse_box_label_valid() {
        assert_eq!(parse_box_label("0", None), Some(0));
        assert_eq!(parse_box_label("1", None), Some(1));
        assert_eq!(parse_box_label("254", None), Some(254));
        // 255 is the UNCLASSIFIED sentinel, not a valid class
        assert_eq!(parse_box_label("255", None), None);
    }

    #[test]
    fn test_parse_box_label_empty_returns_none() {
        assert_eq!(parse_box_label("", None), None);
    }

    #[test]
    fn test_parse_box_label_non_numeric_returns_none() {
        assert_eq!(parse_box_label("abc", None), None);
    }

    #[test]
    fn test_parse_box_label_out_of_range_returns_none() {
        assert_eq!(parse_box_label("300", None), None);
    }

    #[test]
    fn test_parse_box_label_with_labels_list() {
        let labels = vec!["person".to_string(), "car".to_string()];
        assert_eq!(parse_box_label("person", Some(&labels)), Some(0));
        assert_eq!(parse_box_label("car", Some(&labels)), Some(1));
    }

    #[test]
    fn test_parse_box_label_unknown_label_with_list() {
        let labels = vec!["person".to_string(), "car".to_string()];
        assert_eq!(parse_box_label("truck", Some(&labels)), None);
        assert_eq!(parse_box_label("5", Some(&labels)), Some(5));
    }

    #[test]
    fn test_box_fusion_clustered_overlapping_boxes() {
        let proj = vec![[0.5, 0.5], [0.55, 0.5], [0.6, 0.5]];
        let mut frame = make_frame_with_proj(
            &[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
            Some(&[10, 10, 10]),
            &proj,
        );
        let box_a = make_box(0.55, 0.5, 0.3, 0.3, "7", "track-a");
        let box_b = make_box(0.5, 0.5, 0.02, 0.02, "9", "track-b");
        let boxes = vec![box_a, box_b];

        let mut clusters: HashMap<u32, Vec<usize>> = HashMap::new();
        clusters.insert(10, vec![0, 1, 2]);

        box_fusion_clustered(&mut frame, &boxes, &clusters, None, &RadiusTable::NONE);

        assert_eq!(frame.vision_class[0], 7, "cluster should get Box A's class");
        assert_eq!(frame.vision_class[1], 7);
        assert_eq!(frame.vision_class[2], 7);
        assert_ne!(frame.instance_id[0], 0);
        assert_eq!(frame.instance_id[0], frame.instance_id[1]);
        assert_eq!(frame.instance_id[1], frame.instance_id[2]);
        assert_ne!(frame.track_id[0], 0);
        assert_eq!(frame.track_id[0], frame.track_id[1]);
    }

    #[test]
    fn test_process_mask_argmax() {
        // 2x2 mask with 3 channels: pixel scores determine class via argmax
        let mut mask = ProcessedMask {
            width: 2,
            height: 2,
            encoding: String::new(),
            mask: vec![
                10, 20, 5, // pixel (0,0): channel 1 wins -> class 1
                30, 5, 10, // pixel (1,0): channel 0 wins -> class 0
                5, 5, 40, // pixel (0,1): channel 2 wins -> class 2
                2, 1, 1, // pixel (1,1): channel 0 wins -> class 0
            ],
        };
        process_mask(&mut mask);
        assert_eq!(mask.mask, vec![1, 0, 2, 0]);
    }

    #[test]
    fn test_process_mask_single_channel() {
        // Single channel: mask passes through unchanged
        let mut mask = ProcessedMask {
            width: 2,
            height: 2,
            encoding: String::new(),
            mask: vec![0, 1, 2, 3],
        };
        process_mask(&mut mask);
        assert_eq!(mask.mask, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_process_mask_zstd() {
        // Compress a known mask and verify decompression works
        let original = vec![0u8, 1, 2, 3];
        let compressed = zstd::encode_all(original.as_slice(), 3).unwrap();
        let mut mask = ProcessedMask {
            width: 2,
            height: 2,
            encoding: "zstd".to_string(),
            mask: compressed,
        };
        process_mask(&mut mask);
        assert_eq!(mask.encoding, "");
        assert_eq!(mask.mask, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_get_vision_class_and_instance_detection_only() {
        // Model with boxes only, no masks
        let boxes = vec![make_box(0.5, 0.5, 0.4, 0.4, "2", "det-track")];
        let model = make_model(&boxes, &[]);
        let proj = vec![[0.5, 0.5]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0)], None, &proj);
        let ids = HashMap::new();

        get_vision_class_and_instance(
            &mut frame,
            Some(&model),
            &ids,
            None,
            -1,
            &RadiusTable::NONE,
            false,
        );
        assert_eq!(frame.vision_class[0], 2);
        assert_ne!(frame.instance_id[0], 0);
        assert_ne!(
            frame.track_id[0], 0,
            "tracked detection should have non-zero track_id"
        );
    }

    #[test]
    fn test_get_vision_class_and_instance_semantic() {
        // Model with semantic mask (not boxed), no boxes
        let mask_bytes = vec![0, 1, 2, 3];
        let mask = mask_view(2, 2, 1, "", &mask_bytes, false);
        let model = make_model(&[], &[mask]);
        // Project to pixel (1,1) in normalized coords -> (0.75, 0.75) -> mask[1*2+1] = 3
        let proj = vec![[0.75, 0.75]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0)], None, &proj);
        let ids = HashMap::new();

        get_vision_class_and_instance(
            &mut frame,
            Some(&model),
            &ids,
            None,
            -1,
            &RadiusTable::NONE,
            false,
        );
        assert_eq!(frame.vision_class[0], 3);
        assert_eq!(
            frame.instance_id[0], 0,
            "semantic segmentation has no instance IDs"
        );
        assert_eq!(
            frame.track_id[0], 0,
            "semantic segmentation has no track IDs"
        );
    }

    #[test]
    fn test_get_vision_class_and_instance_instance_seg() {
        // Model with boxed instance masks
        let labels = vec!["bg".to_string(), "person".to_string()];
        let mask_bytes = vec![255, 255, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mask = mask_view(4, 4, 1, "", &mask_bytes, true);
        let det_box = make_box(0.25, 0.25, 0.5, 0.5, "person", "track-1");
        let model = make_model(&[det_box], &[mask]);
        // First point projects into the mask, second projects outside
        let proj = vec![[0.1, 0.1], [0.9, 0.9]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0), (5.0, 0.0, 0.0)], None, &proj);
        let ids = HashMap::new();

        get_vision_class_and_instance(
            &mut frame,
            Some(&model),
            &ids,
            Some(&labels),
            -1,
            &RadiusTable::NONE,
            false,
        );
        assert_eq!(
            frame.vision_class[0], 1,
            "point inside instance mask should get class 1 (person)"
        );
        assert_ne!(
            frame.instance_id[0], 0,
            "point inside instance mask should get instance"
        );
        assert_ne!(
            frame.track_id[0], 0,
            "point inside instance mask should get track_id"
        );
        assert_eq!(
            frame.vision_class[1], UNCLASSIFIED,
            "point outside instance mask should be unclassified"
        );
    }

    #[test]
    fn test_instance_mask_fusion_no_cluster() {
        // Box 1: centered at (0.25, 0.25), size 0.5x0.5 -> covers [0.0, 0.0] to [0.5, 0.5]
        // Box 2: centered at (0.75, 0.75), size 0.5x0.5 -> covers [0.5, 0.5] to [1.0, 1.0]
        let mask_a = [255u8, 255, 255, 255];
        let mask_b = [255u8, 255, 255, 255];
        let masks = [
            mask_view(2, 2, 1, "", &mask_a, true),
            mask_view(2, 2, 1, "", &mask_b, true),
        ];
        let boxes = [
            make_box(0.25, 0.25, 0.5, 0.5, "1", "track-a"),
            make_box(0.75, 0.75, 0.5, 0.5, "2", "track-b"),
        ];
        let ids: HashMap<u32, Vec<usize>> = HashMap::new();
        // Point in box 1, point in box 2, point well outside both boxes (beyond edge tolerance)
        let proj = vec![[0.1, 0.1], [0.75, 0.75], [0.55, 1.1]];
        let mut frame = make_frame_with_proj(
            &[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
            None,
            &proj,
        );

        let prepared = prepare_box_masks(&masks, &boxes, None);
        boxed_mask_fusion(&mut frame, &prepared, &ids, &RadiusTable::NONE);
        assert_eq!(frame.vision_class[0], 1, "point in box 1 should be class 1");
        assert_eq!(
            frame.instance_id[0], 1,
            "point in box 1 should be instance 1"
        );
        assert_ne!(frame.track_id[0], 0, "point in box 1 should have track_id");
        assert_eq!(frame.vision_class[1], 2, "point in box 2 should be class 2");
        assert_eq!(
            frame.instance_id[1], 2,
            "point in box 2 should be instance 2"
        );
        assert_ne!(frame.track_id[1], 0, "point in box 2 should have track_id");
        assert_eq!(
            frame.vision_class[2], UNCLASSIFIED,
            "point outside boxes should be unclassified"
        );
    }

    #[test]
    fn test_box_fusion_class_zero_is_valid() {
        // Class 0 (e.g., "person" at index 0) must be assigned, not treated as unclassified
        let labels = vec!["person".to_string(), "car".to_string()];
        let boxes = vec![make_box(0.5, 0.5, 0.2, 0.2, "person", "track-p")];
        let proj = vec![[0.5, 0.5], [0.05, 0.05]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None, &proj);
        box_fusion_no_cluster(&mut frame, &boxes, Some(&labels), &RadiusTable::NONE);

        assert_eq!(
            frame.vision_class[0], 0,
            "point inside box should get class 0 (person)"
        );
        assert_ne!(
            frame.vision_class[0], UNCLASSIFIED,
            "class 0 must not be confused with UNCLASSIFIED"
        );
        assert_eq!(frame.instance_id[0], 1);
        assert_eq!(
            frame.vision_class[1], UNCLASSIFIED,
            "point outside box should stay unclassified"
        );
    }

    #[test]
    fn test_argmaxed_boxed_mask_returns_pixel_class() {
        // 2-channel raw mask: process_mask will argmax it into class indices
        // For a 2x2 mask with 2 channels, raw data is 8 bytes (interleaved per pixel)
        // Pixel 0: [10, 5] → argmax = 0 (class 0)
        // Pixel 1: [3, 8]  → argmax = 1 (class 1)
        // Pixel 2: [3, 9]  → argmax = 1 (class 1)
        // Pixel 3: [2, 7]  → argmax = 1 (class 1)
        let labels = vec!["cat".to_string(), "dog".to_string()];
        let mask_bytes = vec![10, 5, 3, 8, 3, 9, 2, 7];
        let mask = mask_view(2, 2, 2, "", &mask_bytes, true);
        let det_box = make_box(0.5, 0.5, 1.0, 1.0, "cat", "track-am");
        let model = make_model(&[det_box], &[mask]);
        // Point 0 projects to top-left (class 0), point 1 to bottom-right (class 1)
        let proj = vec![[0.1, 0.1], [0.9, 0.9]];
        let mut frame = make_frame_with_proj(&[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], None, &proj);
        let ids = HashMap::new();

        get_vision_class_and_instance(
            &mut frame,
            Some(&model),
            &ids,
            Some(&labels),
            -1,
            &RadiusTable::NONE,
            false,
        );
        assert_eq!(
            frame.vision_class[0], 0,
            "argmaxed mask pixel class 0 should be assigned directly"
        );
        assert_eq!(
            frame.vision_class[1], 1,
            "argmaxed mask pixel class 1 should be assigned directly"
        );
    }

    #[test]
    fn test_instance_mask_fusion_clustered() {
        // Box centered at (0.25, 0.25), covering [0.0, 0.0] to [0.5, 0.5]
        let mask_bytes = [255u8, 255, 255, 255];
        let masks = [mask_view(2, 2, 1, "", &mask_bytes, true)];
        let boxes = [make_box(0.25, 0.25, 0.5, 0.5, "1", "track-a")];
        // Both points in cluster 5 project into box region
        let proj = vec![[0.1, 0.1], [0.2, 0.2]];
        let mut frame =
            make_frame_with_proj(&[(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], Some(&[5, 5]), &proj);
        let mut clusters: HashMap<u32, Vec<usize>> = HashMap::new();
        clusters.insert(5, vec![0, 1]);

        let prepared = prepare_box_masks(&masks, &boxes, None);
        boxed_mask_fusion(&mut frame, &prepared, &clusters, &RadiusTable::NONE);
        assert_eq!(frame.vision_class[0], 1);
        assert_eq!(frame.vision_class[1], 1);
        assert_eq!(frame.instance_id[0], 1);
        assert_eq!(frame.instance_id[1], 1);
        assert_ne!(frame.track_id[0], 0);
        assert_ne!(frame.track_id[1], 0);
    }

    const PERSON_AND_CHAIR: [&str; 2] = ["person", "chair"];

    /// A radius of 0.5 m for class 0.
    fn person_radius() -> RadiusTable {
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        ClassRadii::new(vec![("person".into(), 0.5)])
            .update(Some(&labels))
            .clone()
    }

    /// Twelve points of a person at 2 m, each 0.05 m above the last, then six
    /// of a chair at 2.8 m. All project inside the image, the chair's around
    /// the middle of the person's.
    fn person_before_chair(cluster_ids: Option<&[u32]>) -> FusionFrame {
        let person = (0..12).map(|k| (2.0, 0.0, k as f32 * 0.05));
        let chair = (0..6).map(|k| (2.8, k as f32 * 0.05, 0.3));
        let points: Vec<_> = person.chain(chair).collect();
        let proj: Vec<[f32; 2]> = (0..12)
            .map(|k| [0.5, 0.35 + k as f32 * 0.02])
            .chain((0..6).map(|k| [0.48 + k as f32 * 0.01, 0.46]))
            .collect();
        make_frame_with_proj(&points, cluster_ids, &proj)
    }

    fn paint_people(frame: &mut FusionFrame, instances: &[Instance]) {
        let identity = nalgebra::Isometry3::identity();
        RadiusPainter::default().paint(frame, instances, &identity, None);
    }

    #[test]
    fn chair_keeps_its_label_behind_the_box_of_a_person() {
        let boxes = [
            make_box(0.5, 0.46, 0.3, 0.3, "person", "p"),
            make_box(0.5, 0.40, 0.3, 0.3, "chair", "c"),
        ];
        let full = [255u8; 4];
        let mask = || mask_view(2, 2, 1, "", &full, true);
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        let noise = [0; 18];
        let one_cluster = [5; 18];
        for masks in [vec![], vec![mask(), mask()]] {
            for cluster_ids in [None, Some(&noise[..]), Some(&one_cluster[..])] {
                let model = make_model(&boxes, &masks);
                let mut frame = person_before_chair(cluster_ids);
                let ids = get_cluster_ids(&frame);
                let instances = get_vision_class_and_instance(
                    &mut frame,
                    Some(&model),
                    &ids,
                    Some(&labels),
                    -1,
                    &person_radius(),
                    false,
                );
                assert_eq!(instances.len(), 1);
                assert!(!frame.vision_class.contains(&0));
                let first_pass = frame.vision_class.clone();
                paint_people(&mut frame, &instances);
                assert_eq!(frame.vision_class[..12], [0; 12]);
                assert_eq!(frame.instance_id[..12], [1; 12]);
                assert_eq!(frame.track_id[..12], [hash_track_id("p"); 12]);
                assert_eq!(frame.vision_class[12..], first_pass[12..]);
                if cluster_ids != Some(&noise[..]) && masks.is_empty() {
                    assert_eq!(frame.vision_class[12..], [1; 6]);
                    assert_eq!(frame.instance_id[12..], [2; 6]);
                }
            }
        }
    }

    #[test]
    fn chair_behind_a_person_keeps_its_points_when_their_masks_overlap() {
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        let boxes = [
            make_box(0.4, 0.5, 0.2, 0.6, "person", "p"),
            make_box(0.55, 0.5, 0.5, 0.6, "chair", "c"),
        ];
        let (person, chair) = ([255u8; 4], [200u8; 4]);
        let masks = [
            mask_view(2, 2, 1, "", &person, true),
            mask_view(2, 2, 1, "", &chair, true),
        ];
        let model = make_model(&boxes, &masks);
        // Eight more points of the person project below both masks.
        let proj: Vec<[f32; 2]> = (0..12)
            .map(|k| [0.4, 0.3 + k as f32 * 0.03])
            .chain((0..6).map(|k| [0.65 + k as f32 * 0.02, 0.5]))
            .chain((0..8).map(|_| [0.4, 0.95]))
            .collect();
        let apart = [vec![1; 12], vec![2; 6], vec![1; 8]].concat();
        let together = [1; 26];
        for depth in [2.8, 3.2, 4.0] {
            for (cluster_ids, without) in [
                (None, [1; 6]),
                (Some(&apart[..]), [1; 6]),
                (Some(&together[..]), [UNCLASSIFIED; 6]),
            ] {
                let points: Vec<_> = (0..12)
                    .map(|k| (2.0, 0.0, k as f32 * 0.05))
                    .chain((0..6).map(|k| (depth, -0.5 - k as f32 * 0.05, 0.3)))
                    .chain((0..8).map(|k| (2.0, 0.0, -0.05 * k as f32)))
                    .collect();
                let paint = |radii: &RadiusTable| {
                    let mut frame = make_frame_with_proj(&points, cluster_ids, &proj);
                    let ids = get_cluster_ids(&frame);
                    let instances = get_vision_class_and_instance(
                        &mut frame,
                        Some(&model),
                        &ids,
                        Some(&labels),
                        -1,
                        radii,
                        false,
                    );
                    paint_people(&mut frame, &instances);
                    frame
                };
                let case = format!("{depth} m, {cluster_ids:?}");
                let frame = paint(&person_radius());
                assert_eq!(frame.vision_class[..12], [0; 12], "{case}");
                assert_eq!(frame.instance_id[..12], [1; 12], "{case}");
                assert_eq!(frame.vision_class[12..18], [1; 6], "{case}");
                assert_eq!(frame.instance_id[12..18], [2; 6], "{case}");
                if depth > 3.0 {
                    let frame = paint(&RadiusTable::NONE);
                    assert_eq!(frame.vision_class[12..18], without, "{case}");
                }
            }
        }
    }

    #[test]
    fn labels_are_unchanged_without_a_detection_of_a_class_with_a_radius() {
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        let full = [255u8; 4];
        let semantic = [0u8, 1, 1, 0];
        let chairs = [
            make_box(0.5, 0.46, 0.3, 0.3, "chair", "a"),
            make_box(0.5, 0.40, 0.3, 0.3, "1", "b"),
        ];
        let models = [
            make_model(&chairs, &[]),
            make_model(&chairs, &[mask_view(2, 2, 1, "", &full, true)]),
            make_model(&[], &[mask_view(2, 2, 1, "", &semantic, false)]),
            make_model(&[], &[]),
        ];
        let clusters = [vec![1; 12], vec![2; 6]].concat();
        for model in &models {
            for cluster_ids in [None, Some(&clusters[..])] {
                let paint = |radii: &RadiusTable| {
                    let mut frame = person_before_chair(cluster_ids);
                    let ids = get_cluster_ids(&frame);
                    let instances = get_vision_class_and_instance(
                        &mut frame,
                        Some(model),
                        &ids,
                        Some(&labels),
                        -1,
                        radii,
                        true,
                    );
                    assert!(instances.is_empty());
                    (frame.vision_class, frame.instance_id, frame.track_id)
                };
                assert_eq!(paint(&person_radius()), paint(&RadiusTable::NONE));
            }
        }
    }

    #[test]
    fn class_index_mask_gives_people_a_radius_and_paints_the_rest() {
        // Two channels: the upper half is class 0 and the lower half class 1.
        let mask_bytes = [9, 1, 9, 1, 1, 9, 1, 9];
        let mask = mask_view(2, 2, 2, "", &mask_bytes, true);
        let model = make_model(&[make_box(0.5, 0.5, 1.0, 1.0, "chair", "t")], &[mask]);
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        let mut frame = make_frame_with_proj(
            &[(2.0, 0.0, 0.3), (2.0, 0.0, 0.1)],
            None,
            &[[0.5, 0.2], [0.5, 0.8]],
        );
        let instances = get_vision_class_and_instance(
            &mut frame,
            Some(&model),
            &HashMap::new(),
            Some(&labels),
            -1,
            &person_radius(),
            false,
        );
        assert_eq!(frame.vision_class, [UNCLASSIFIED, 1]);
        paint_people(&mut frame, &instances);
        assert_eq!(frame.vision_class, [0, 1]);
    }

    /// Boxes and occupied points of a cloud, sorted.
    fn object_outputs(frame: &FusionFrame, args: &Args) -> (Vec<String>, Vec<Vec<u8>>, Vec<u8>) {
        let ids = get_cluster_ids(frame);
        let header = cloud_header(1);
        let (boxes, _) = get_3d_bbox(&header, frame, &ids);
        let detect = Detect::from_cdr(boxes.to_bytes().to_vec()).unwrap();
        let mut boxes: Vec<String> = detect.boxes().iter().map(|b| format!("{b:?}")).collect();
        boxes.sort();
        let sorted_points = |cloud: ZBytes| {
            let pcd = PointCloud2::from_cdr(cloud.to_bytes().to_vec()).unwrap();
            let step = pcd.point_step() as usize;
            let mut points: Vec<_> = pcd.data().chunks_exact(step).map(<[u8]>::to_vec).collect();
            points.sort();
            points
        };
        let (cells, _) = get_occupied_cluster(&header, frame, &ids, &mut centroid_tracker(0.5));
        let mut bins = Vec::new();
        setup_bins(&mut bins, args);
        let (binned, _) = get_occupied_no_cluster(&header, frame, &mut bins, 0, args);
        (boxes, sorted_points(cells), sorted_points(binned).concat())
    }

    #[test]
    fn boxes_and_occupancy_are_unchanged_by_a_radius() {
        let args = Args::try_parse_from(["edgefirst-fusion", "--bin-delay", "0"]).unwrap();
        let labels = PERSON_AND_CHAIR.map(str::to_string);
        let boxes = [
            make_box(0.5, 0.46, 0.3, 0.3, "person", "p"),
            make_box(0.5, 0.46, 0.06, 0.02, "chair", "c"),
        ];
        let full = [255u8; 4];
        let mask = || mask_view(2, 2, 1, "", &full, true);
        // The person's cluster also holds half of the chair.
        let clusters = [vec![1; 15], vec![2; 3]].concat();
        for masks in [vec![], vec![mask(), mask()]] {
            let model = make_model(&boxes, &masks);
            let paint = |radii: &RadiusTable| {
                let mut frame = person_before_chair(Some(&clusters));
                let ids = get_cluster_ids(&frame);
                let instances = get_vision_class_and_instance(
                    &mut frame,
                    Some(&model),
                    &ids,
                    Some(&labels),
                    -1,
                    radii,
                    true,
                );
                paint_people(&mut frame, &instances);
                frame
            };
            let (with, without) = (paint(&person_radius()), paint(&RadiusTable::NONE));
            assert_ne!(with.vision_class, without.vision_class);
            let outputs = object_outputs(&without, &args);
            assert!(!outputs.0.is_empty() && !outputs.1.is_empty() && !outputs.2.is_empty());
            assert_eq!(object_outputs(&with, &args), outputs);
        }
    }

    #[test]
    fn floor_state_is_reported_when_it_changes() {
        let args = Args::try_parse_from(["edgefirst-fusion"]).unwrap();
        let mut limiter = RadiusLimiter::new(&args);
        let states = [false, false, true, true, false, false];
        let reported = states.map(|known| limiter.note_floor(known));
        assert_eq!(reported, [true, false, true, false, true, false]);
    }

    fn footprint_msg(parent: &str, child: &str, stamp: Time, height: f64) -> Vec<u8> {
        TransformStamped::builder()
            .stamp(stamp)
            .frame_id(parent)
            .child_frame_id(child)
            .transform(Transform {
                translation: Vector3 {
                    x: 0.0,
                    y: 0.0,
                    z: -height,
                },
                rotation: Quaternion {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    w: 1.0,
                },
            })
            .build()
            .unwrap()
            .into_cdr()
    }

    /// A cloud of a column of 13 points standing on a floor 0.5 m below the
    /// sensor, after giving `rig` a person's box that covers the upper 12.
    async fn detected_column(rig: &ScanRig, frame_id: &str) -> Vec<u8> {
        let mut points = Vec::new();
        for k in 0..13 {
            for v in [2.0f32, 0.0, -0.35 + k as f32 * 0.05] {
                points.extend_from_slice(&v.to_le_bytes());
            }
            points.push(k as u8);
        }
        let field = |name, offset, datatype| PointFieldView {
            name,
            offset,
            datatype,
            count: 1,
        };
        let cloud = PointCloud2::builder()
            .stamp(stamp::ns_to_time(SCAN_BASE_NS))
            .frame_id(frame_id)
            .height(1)
            .width(13)
            .fields(&[
                field("x", 0, point_field::FLOAT32),
                field("y", 4, point_field::FLOAT32),
                field("z", 8, point_field::FLOAT32),
                field("reflect", 12, point_field::UINT8),
            ])
            .is_bigendian(false)
            .point_step(13)
            .row_step(points.len() as u32)
            .data(&points)
            .is_dense(true)
            .build()
            .unwrap()
            .into_cdr();

        let sensor = (BASE_LINK_FRAME_ID.into(), "lidar".into());
        rig.data.tf_static.lock().await.insert(sensor, IDENTITY);
        // The camera looks along +z, so its frame turns +z to the sensor's +x.
        rig.data.tf_static.lock().await.insert(
            (BASE_LINK_FRAME_ID.into(), "camera".into()),
            build_tf_msg(Time { sec: 0, nanosec: 0 })
                .unwrap()
                .transform(),
        );
        let bottom = 0.5 + 0.325 / 2.0 * 500.0 / 480.0;
        let person = make_box(0.5, bottom / 2.0, 0.2, bottom, "person", "p");
        let model_stamp = stamp::ns_to_time(SCAN_BASE_NS);
        let model = Model::builder()
            .stamp(model_stamp)
            .boxes(&[person])
            .masks(&[])
            .build()
            .unwrap();
        rig.data.model_output.push(model_stamp, model);
        *rig.data.model_info.lock().unwrap() = Some(PERSON_AND_CHAIR.map(str::to_string).into());
        cloud
    }

    #[test]
    fn model_labels_received_while_they_are_read_are_kept() {
        let session = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(local_session());
        let labels = SharedLabels::default();
        let (entered, callback) = std::sync::mpsc::channel();
        let _sub = session
            .declare_subscriber("test/labels/info")
            .callback_mut({
                let mut keep = model_labels_callback(labels.clone());
                move |sample| {
                    entered.send(()).unwrap();
                    keep(sample);
                }
            })
            .wait()
            .unwrap();
        let info = ModelInfo::builder()
            .labels(&PERSON_AND_CHAIR)
            .build()
            .unwrap()
            .into_cdr();

        let reader = labels.lock().unwrap();
        let sender = std::thread::spawn(move || {
            session.put("test/labels/info", info).wait().unwrap();
            session
        });
        callback.recv_timeout(Duration::from_secs(10)).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        drop(reader);
        let _session = sender.join().unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        while labels.lock().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let labels = labels.lock().unwrap().clone().unwrap();
        assert_eq!(*labels, PERSON_AND_CHAIR);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lidar_labels_use_the_floor_on_tf_while_it_is_recent() {
        let mut rig = scan_rig("floor").await;
        rig.args.lidar_pcd_topic = "lidar".into();
        rig.args.class_radius = "Person=0.5".into();
        assert!(rig.args.class_radius_enabled());
        let _floor_sub = rig
            .session
            .declare_subscriber("test/floor/tf")
            .callback_mut(floor_callback(rig.data.floor.clone()))
            .await
            .unwrap();
        let mut state = FusionState::new(&rig.args);

        let cloud = detected_column(&rig, "lidar").await;
        rig.zenoh.grid_publ = Some(
            rig.session
                .declare_publisher("test/floor/grid")
                .await
                .unwrap(),
        );

        let old = Time { sec: 1, nanosec: 0 };
        let put = |parent, child, height| {
            rig.session
                .put("test/floor/tf", footprint_msg(parent, child, old, height))
        };
        put("odom", BASE_LINK_FRAME_ID, 0.5).await.unwrap();
        put(BASE_LINK_FRAME_ID, "other", 0.5).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(rig.data.floor.lock().unwrap().is_none());

        let mut labelled = Vec::new();
        for turn in 0..3 {
            match turn {
                1 => {
                    put(BASE_LINK_FRAME_ID, BASE_FOOTPRINT_FRAME_ID, 0.5)
                        .await
                        .unwrap();
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while rig.data.floor.lock().unwrap().is_none() {
                        assert!(Instant::now() < deadline, "no floor at the deadline");
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
                2 => {
                    let mut floor = rig.data.floor.lock().unwrap();
                    let received = Instant::now() - Duration::from_millis(2100);
                    let msg = footprint_msg(BASE_LINK_FRAME_ID, BASE_FOOTPRINT_FRAME_ID, old, 0.5);
                    let pose = TransformStamped::from_cdr(msg).unwrap().transform();
                    *floor = Floor::new(&pose, received);
                }
                _ => {}
            }
            rig.input.put(cloud.clone()).await.unwrap();
            rig.turn(&mut state).await;
            let sample = rig.output.recv_async().await.unwrap();
            let out = PointCloud2::from_cdr(sample.payload().to_bytes().to_vec()).unwrap();
            let source = PointCloud2::from_cdr(cloud.clone()).unwrap();
            assert_eq!(xyz_reflect(&out), xyz_reflect(&source));
            let people = out.data().as_chunks::<21>().0;
            let people = people.iter().filter(|p| p[12] == 0).count();
            labelled.push(people);
        }
        assert_eq!(labelled, [12, 13, 12]);
        assert_eq!(state.stats.radius_ns.len(), 3);
        assert_eq!(state.limiter.floor_known, Some(false));
        assert!(state.limiter.label_buffers.0.capacity() >= 13);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_floor_is_used_only_when_the_pose_of_the_sensor_is_known() {
        for (frame_id, labelled) in [("lidar", 13), ("unknown", 12), (BASE_LINK_FRAME_ID, 13)] {
            let mut rig = scan_rig("pose").await;
            rig.args.lidar_pcd_topic = "lidar".into();
            rig.args.class_radius = "person=0.5".into();
            let mut state = FusionState::new(&rig.args);
            let cloud = detected_column(&rig, frame_id).await;
            let time = Time { sec: 1, nanosec: 0 };
            let msg = footprint_msg(BASE_LINK_FRAME_ID, BASE_FOOTPRINT_FRAME_ID, time, 0.5);
            let pose = TransformStamped::from_cdr(msg).unwrap().transform();
            *rig.data.floor.lock().unwrap() = Floor::new(&pose, Instant::now());

            rig.input.put(cloud).await.unwrap();
            rig.turn(&mut state).await;
            let sample = rig.output.recv_async().await.unwrap();
            let out = PointCloud2::from_cdr(sample.payload().to_bytes().to_vec()).unwrap();
            let people = out.data().as_chunks::<21>().0;
            let people = people.iter().filter(|p| p[12] == 0).count();
            assert_eq!(people, labelled, "{frame_id}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn radar_points_are_labelled_without_a_radius() {
        for (source, step, labelled) in [(PCDSource::Lidar, 21, 13), (PCDSource::Radar, 20, 12)] {
            let mut rig = scan_rig("source").await;
            rig.zenoh.source = source;
            rig.args.lidar_pcd_topic = "lidar".into();
            rig.args.class_radius = "person=0.5".into();
            let mut state = FusionState::new(&rig.args);
            let cloud = detected_column(&rig, "lidar").await;
            let time = Time { sec: 1, nanosec: 0 };
            let msg = footprint_msg(BASE_LINK_FRAME_ID, BASE_FOOTPRINT_FRAME_ID, time, 0.5);
            let pose = TransformStamped::from_cdr(msg).unwrap().transform();
            *rig.data.floor.lock().unwrap() = Floor::new(&pose, Instant::now());

            rig.input.put(cloud).await.unwrap();
            rig.turn(&mut state).await;
            let sample = rig.output.recv_async().await.unwrap();
            let out = PointCloud2::from_cdr(sample.payload().to_bytes().to_vec()).unwrap();
            assert_eq!(out.point_step(), step);
            let points = out.data().chunks_exact(step as usize);
            let people = points.filter(|p| p[12] == 0).count();
            assert_eq!(people, labelled, "{source:?}");
            let is_lidar = source == PCDSource::Lidar;
            assert_eq!(state.stats.radius_ns.len(), is_lidar as usize);
        }
    }
}
