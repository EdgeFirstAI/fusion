// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

use clap::{CommandFactory, Parser, ValueEnum};
use serde_json::json;
use std::path::PathBuf;
use zenoh::config::{Config, WhatAmI};

/// Parse a path that may be empty. An empty string is accepted and stored as an
/// empty PathBuf, which `Args::normalize()` later converts to `None`.
fn parse_optional_path(s: &str) -> Result<PathBuf, std::convert::Infallible> {
    Ok(PathBuf::from(s))
}

/// `CLASS_RADIUS` when it is empty or not set.
const DEFAULT_CLASS_RADIUS: &str = "person=0.5";

/// Smallest and largest radius accepted by [`parse_class_radius`], in metres.
const CLASS_RADIUS_RANGE: (f64, f64) = (0.1, 3.0);

/// Parse a comma-separated list of `label=metres` into labels, trimmed and in
/// their original letter case, with their radius in metres.
///
/// Empty text means `person=0.5`. `none`, in any letter case, gives an empty
/// list. Metres are digits with an optional decimal part, from 0.1 to 3.0.
/// Spaces and tabs around the text, an entry, a label and a number are
/// ignored. An entry is split at its first `=`.
///
/// # Errors
///
/// Returns a message quoting the first entry that has no `=`, has an empty
/// label, has a malformed or out-of-range number, or repeats an earlier label
/// ignoring letter case.
pub fn parse_class_radius(text: &str) -> Result<Vec<(String, f32)>, String> {
    fn trim(s: &str) -> &str {
        s.trim_matches([' ', '\t'])
    }
    let text = match trim(text) {
        "" => DEFAULT_CLASS_RADIUS,
        t if t.eq_ignore_ascii_case("none") => return Ok(Vec::new()),
        t => t,
    };
    let mut radii: Vec<(String, f32)> = Vec::new();
    for entry in text.split(',').map(trim) {
        let fail = |reason: &str| Err(format!("CLASS_RADIUS entry {entry:?} {reason}"));
        let Some((label, metres)) = entry.split_once('=') else {
            return fail("is not label=metres");
        };
        let (label, metres) = (trim(label), trim(metres));
        if label.is_empty() {
            return fail("has no label");
        }
        let Some(value) = parse_plain_decimal(metres) else {
            return fail("does not have a plain decimal number of metres");
        };
        let (min, max) = CLASS_RADIUS_RANGE;
        if !(min..=max).contains(&value) {
            return fail(&format!("is outside {min:.1} to {max:.1} m"));
        }
        if radii
            .iter()
            .any(|(l, _)| l.to_lowercase() == label.to_lowercase())
        {
            return fail("repeats a label");
        }
        radii.push((label.to_owned(), value as f32));
    }
    Ok(radii)
}

/// Parse ASCII digits with an optional `.` and more digits.
fn parse_plain_decimal(text: &str) -> Option<f64> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let plain = match text.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(text),
    };
    plain.then(|| text.parse().ok()).flatten()
}

/// Environment variables where an empty value is meaningful and must be
/// preserved: each has a non-empty default but `""` is the documented
/// "leave empty to disable" sentinel, so scrubbing it would silently
/// re-enable an output the operator turned off.
pub const KEEP: &[&str] = &[
    "LIDAR_OUTPUT_TOPIC",
    "RADAR_OUTPUT_TOPIC",
    "VISION_MODEL_TOPIC",
    "MODEL_INFO_TOPIC",
    // Non-empty default, but `""` disables the radar late-fusion pipeline.
    "RADAR_PCD_TOPIC",
];

/// Names of this program's env-bound arguments whose value, as reported by
/// `var`, is present but empty and not listed in `keep`.
///
/// Pure: the environment is only read through `var`, so this can be unit
/// tested with a fake lookup and no process-wide mutation.
pub fn empty_env_vars<C: CommandFactory>(
    keep: &[&str],
    var: impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    C::command()
        .get_arguments()
        .filter_map(|arg| arg.get_env().map(|e| e.to_string_lossy().into_owned()))
        .filter(|name| !keep.contains(&name.as_str()))
        .filter(|name| var(name).is_some_and(|v| v.is_empty()))
        .collect()
}

/// Treat an empty environment variable as unset, so clap's declared
/// `default_value` applies instead of failing to parse.
///
/// Only variables bound to this program's own arguments are considered;
/// unrelated process environment is left alone. `keep` names variables
/// where an empty value is meaningful and must be preserved.
///
/// # Safety
/// Must be called before any thread is spawned — that is, before the tokio
/// runtime is built. Mutating the process environment is not thread-safe.
pub unsafe fn scrub_empty_env<C: CommandFactory>(keep: &[&str]) {
    for name in empty_env_vars::<C>(keep, |name| std::env::var(name).ok()) {
        std::env::remove_var(&name);
    }
}

#[derive(Debug, Clone, ValueEnum, Copy, Eq, PartialEq)]
pub enum PCDSource {
    Disabled,
    Radar,
    Lidar,
}
#[derive(Debug, Clone, Parser)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Radar point cloud input topic. Default `radar/clusters`. Set to empty
    /// (`""`) to disable radar late-fusion. Unset uses the default; empty is
    /// not the same as unset.
    #[arg(long, env, default_value = "radar/clusters")]
    pub radar_pcd_topic: String,

    /// LiDAR point cloud input topic. Default empty (disabled). Set a topic
    /// such as `lidar/clusters` to enable LiDAR late-fusion.
    #[arg(long, env, default_value = "")]
    pub lidar_pcd_topic: String,

    /// LiDAR fusion output topic. Default `fusion/lidar`. Set to empty (`""`)
    /// to disable publishing. Unset uses the default; empty is not the same
    /// as unset.
    #[arg(long, env, default_value = "fusion/lidar")]
    pub lidar_output_topic: String,

    /// Radar fusion output topic. Default `fusion/radar`. Set to empty (`""`)
    /// to disable publishing. Unset uses the default; empty is not the same
    /// as unset.
    #[arg(long, env, default_value = "fusion/radar")]
    pub radar_output_topic: String,

    /// camera info input topic
    #[arg(long, env, default_value = "camera/info")]
    pub info_topic: String,

    /// unified vision model output topic. leave empty to disable
    #[arg(long, env, default_value = "model/output")]
    pub vision_model_topic: String,

    /// model info topic for label resolution. leave empty to disable
    #[arg(long, env, default_value = "model/info")]
    pub model_info_topic: String,

    /// Maximum age in seconds for model output data before warning. 0 = disabled
    #[arg(long, env, default_value = "0.5")]
    pub max_model_age: f32,

    /// Maximum time in seconds to wait for a model output stamped at or after
    /// the point cloud before pairing with the nearest one available.
    #[arg(long, env, default_value = "0.05", allow_hyphen_values = true)]
    pub sync_wait: f32,

    /// Maximum stamp difference in seconds between a point cloud and the model
    /// output it is fused with, and between a radar cube and its camera frame.
    /// Larger differences skip that input. 0 disables the check and always
    /// uses the nearest.
    #[arg(long, env, default_value = "0.1", allow_hyphen_values = true)]
    pub max_temporal_delta: f32,

    /// Maximum stamp difference in seconds between a point cloud and the
    /// fusion-model grid it is fused with. The grid for an instant is ready
    /// later than the point cloud, so it is paired without waiting and its
    /// nearest stamp lags by the model latency. 0 disables the check.
    #[arg(long, env, default_value = "0.3", allow_hyphen_values = true)]
    pub max_grid_delta: f32,

    /// Number of model outputs buffered for stamp pairing.
    #[arg(long, env, default_value = "16")]
    pub model_buffer_size: usize,

    /// Number of pre-converted camera frames buffered for radar-cube pairing.
    /// A cube arrives 110–150 ms after its stamp, so its match is several
    /// frames back.
    #[arg(long, env, default_value = "8")]
    pub camera_buffer_size: usize,

    /// Seconds added to the radar point-cloud stamp to form the model-output
    /// pairing target (constant residual between the radar stamp and the
    /// camera's view).
    #[arg(long, env, default_value = "0.0", allow_hyphen_values = true)]
    pub radar_time_offset: f32,

    /// Seconds added to the lidar point-cloud stamp (start of sweep) to form
    /// the model-output pairing target, e.g. the time the sweep crosses the
    /// camera view.
    #[arg(long, env, default_value = "0.0", allow_hyphen_values = true)]
    pub lidar_time_offset: f32,

    /// Seconds between statistics log lines. 0 disables.
    #[arg(long, env, default_value = "10.0", allow_hyphen_values = true)]
    pub stats_interval: f32,

    /// bbox3d output topic
    #[arg(long, env, default_value = "fusion/boxes3d")]
    pub bbox3d_topic: String,

    /// bbox3d source
    #[arg(long, env, default_value = "radar")]
    pub bbox3d_src: PCDSource,

    /// camera frame input topic (`CameraFrame`)
    #[arg(long, env, default_value = "camera/frame")]
    pub camera_topic: String,

    /// radarcube input topic
    #[arg(long, env, default_value = "radar/cube")]
    pub radarcube_topic: String,

    /// radar model output
    #[arg(long, env, default_value = "fusion/model_output")]
    pub model_output_topic: String,

    /// TFLite fusion model path (.tflite). Leave empty to disable.
    #[arg(short, long, env, value_parser = parse_optional_path)]
    pub model: Option<PathBuf>,

    /// model decoder
    #[arg(long, env, value_parser = parse_optional_path)]
    pub model_decoder: Option<PathBuf>,

    /// set the model to be polar
    #[arg(long, env, action)]
    pub model_polar: bool,

    /// Model threshold for the model output topic
    #[arg(long, env, default_value = "0.5")]
    pub model_threshold: f32,

    /// model grid size. This is the real world size (length, width) in meters
    /// of a 1x1 model output grid cell. If the model is polar, the width is
    /// in degrees.
    #[arg(long, env, value_delimiter = ' ', default_value = "1 1")]
    pub model_grid_size: Vec<f32>,

    /// engine for model context
    #[arg(long, env, default_value = "npu")]
    pub engine: String,

    /// apply sigmoid the model output
    #[arg(long, env, default_value = "true")]
    pub logits: bool,

    /// enable tracking to reduce flickering in model output
    #[arg(long, env, action)]
    pub track: bool,

    /// The number of seconds the tracked object can be missing for before being
    /// removed.
    #[arg(long, env, default_value = "0.5")]
    pub track_extra_lifespan: f32,

    /// Tracking iou threshold for box association. Higher values will require
    /// boxes to have higher IOU to the predicted track to be associated.
    #[arg(long, env, default_value = "0.1")]
    pub track_iou: f32,

    /// Higher update factor will also mean
    /// less smoothing but more rapid response to change (0.0 to 1.0)
    #[arg(long, env, default_value = "0.4")]
    pub track_update: f32,

    /// Occupancy grid output topic
    #[arg(long, env, default_value = "fusion/occupancy")]
    pub grid_topic: String,

    /// Occupancy grid source
    #[arg(long, env, default_value = "radar")]
    pub grid_src: PCDSource,

    /// Used for model grid. Used for occupancy if input PCD
    /// does not have cluster_id field.
    #[arg(long, env, num_args = 2, value_delimiter = ' ', default_value = "0 16")]
    pub range_bin_limit: Vec<f32>,

    /// Used for model grid. Used for occupancy if input PCD
    /// does not have cluster_id field.
    #[arg(long, env, default_value = "1.0")]
    pub range_bin_width: f32,

    /// angle_bin_limit, 0 degrees is forwards. Used for occupancy if input PCD
    /// does not have cluster_id field. Used for model grid if model_polar.
    /// is true
    #[arg(
        long,
        env,
        num_args = 2,
        value_delimiter = ' ',
        default_value = "-55 55"
    )]
    pub angle_bin_limit: Vec<f32>,

    /// angle_bin_width in degrees. Used for occupancy if input PCD
    /// does not have cluster_id field. Used for model grid if model_polar
    /// is true.
    #[arg(long, env, default_value = "6.875")]
    pub angle_bin_width: f32,

    /// occupancy threshold. Only used if input PCD does not have cluster_id
    /// field
    #[arg(long, env, default_value = "1")]
    pub threshold: u32,

    /// bin delay in radar message count (grid needs to be valid for `BIN_DELAY`
    /// frames before it is drawn. grid stops being drawn after being invalid
    /// for `BIN_DELAY` frames). Only used if input PCD does not have
    /// cluster_id field
    #[arg(long, env, default_value = "3")]
    pub bin_delay: u128,

    /// Background class index for semantic segmentation instance detection.
    /// -1 = last channel (default), 0..N = explicit index.
    #[arg(long, env, default_value = "-1", allow_hyphen_values = true)]
    pub background_index: i16,

    /// Radius in metres around each detected object within which LiDAR points
    /// take its class, per class: comma-separated `label=metres`, 0.1 to 3.0.
    /// Labels are those of the model, in any letter case. Classes not listed
    /// have no radius. `none` turns it off; empty uses the default.
    #[arg(long, env, default_value = DEFAULT_CLASS_RADIUS)]
    pub class_radius: String,

    /// Enable Tracy profiler broadcast
    #[arg(long, env)]
    pub tracy: bool,

    /// zenoh connection mode
    #[arg(long, env, default_value = "peer")]
    mode: WhatAmI,

    /// connect to zenoh endpoints
    #[arg(long, env)]
    connect: Vec<String>,

    /// listen to zenoh endpoints
    #[arg(long, env)]
    listen: Vec<String>,

    /// disable zenoh multicast scouting
    #[arg(long, env)]
    no_multicast_scouting: bool,
}

/// Non-negative seconds to nanoseconds, rounded to microseconds so the f32
/// representation error of decimal inputs such as 0.1 does not leak into the
/// nanosecond bound. Saturates instead of overflowing.
fn seconds_to_ns(seconds: f32) -> u64 {
    ((seconds.max(0.0) as f64 * 1e6).round() as u64).saturating_mul(1_000)
}

impl Args {
    pub fn sync_wait_duration(&self) -> std::time::Duration {
        std::time::Duration::from_secs_f32(self.sync_wait.max(0.0))
    }

    pub fn max_temporal_delta_ns(&self) -> u64 {
        seconds_to_ns(self.max_temporal_delta)
    }

    pub fn max_grid_delta_ns(&self) -> u64 {
        seconds_to_ns(self.max_grid_delta)
    }

    /// Labels with a radius, in metres. Empty when `CLASS_RADIUS` is `none` or
    /// was rejected by [`Args::validate_pipeline`].
    pub fn class_radii(&self) -> Vec<(String, f32)> {
        parse_class_radius(&self.class_radius).unwrap_or_default()
    }

    /// True when LiDAR points are fused and at least one class has a radius.
    pub fn class_radius_enabled(&self) -> bool {
        !self.lidar_pcd_topic.is_empty() && !self.class_radii().is_empty()
    }

    /// Returns true when a fusion model is configured (early/mid fusion mode).
    pub fn has_fusion_model(&self) -> bool {
        self.model.is_some()
    }

    /// Normalize parsed arguments: convert empty strings to None for optional
    /// path parameters, and filter empty strings from endpoint lists. This
    /// allows setting `MODEL=""` or `CONNECT=""` in environment files to
    /// represent the disabled/unset state.
    pub fn normalize(&mut self) {
        if self
            .model
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            self.model = None;
        }
        if self
            .model_decoder
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            self.model_decoder = None;
        }
        self.connect.retain(|s| !s.is_empty());
        self.listen.retain(|s| !s.is_empty());
    }

    /// True when at least one late-fusion PCD input topic is set.
    pub fn has_pcd_input(&self) -> bool {
        !self.radar_pcd_topic.is_empty() || !self.lidar_pcd_topic.is_empty()
    }

    /// PCD topic for a sensor source. Empty when the source is disabled.
    pub fn pcd_topic_for(&self, src: PCDSource) -> &str {
        match src {
            PCDSource::Radar => self.radar_pcd_topic.as_str(),
            PCDSource::Lidar => self.lidar_pcd_topic.as_str(),
            PCDSource::Disabled => "",
        }
    }

    /// True when 3D boxes should be published: `bbox3d_src` names a sensor
    /// whose PCD topic is non-empty.
    pub fn bbox3d_enabled(&self) -> bool {
        !matches!(self.bbox3d_src, PCDSource::Disabled)
            && !self.pcd_topic_for(self.bbox3d_src).is_empty()
    }

    /// True when the occupancy-grid publisher should be declared.
    pub fn grid_enabled(&self) -> bool {
        self.has_fusion_model()
            && !self.grid_topic.is_empty()
            && !matches!(self.grid_src, PCDSource::Disabled)
            && !self.pcd_topic_for(self.grid_src).is_empty()
    }

    /// Reject a config that would start no pipeline (no model and no PCD).
    pub fn validate_pipeline(&self) -> Result<(), String> {
        let finite = [
            self.sync_wait,
            self.max_temporal_delta,
            self.max_grid_delta,
            self.stats_interval,
            self.radar_time_offset,
            self.lidar_time_offset,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite {
            return Err(
                "SYNC_WAIT, MAX_TEMPORAL_DELTA, MAX_GRID_DELTA, STATS_INTERVAL, \
                 RADAR_TIME_OFFSET and LIDAR_TIME_OFFSET must be finite"
                    .into(),
            );
        }
        let bounds = [
            ("SYNC_WAIT", self.sync_wait, 0.0, 10.0),
            ("MAX_TEMPORAL_DELTA", self.max_temporal_delta, 0.0, 3600.0),
            ("MAX_GRID_DELTA", self.max_grid_delta, 0.0, 3600.0),
            ("STATS_INTERVAL", self.stats_interval, 0.0, 86400.0),
            ("RADAR_TIME_OFFSET", self.radar_time_offset, -10.0, 10.0),
            ("LIDAR_TIME_OFFSET", self.lidar_time_offset, -10.0, 10.0),
        ];
        for (name, value, min, max) in bounds {
            if !(min..=max).contains(&value) {
                return Err(format!("{name}={value} is outside [{min}, {max}]"));
            }
        }
        if self.model_buffer_size == 0 || self.camera_buffer_size == 0 {
            return Err("MODEL_BUFFER_SIZE and CAMERA_BUFFER_SIZE must be >= 1".into());
        }
        parse_class_radius(&self.class_radius)?;
        if self.has_fusion_model() || self.has_pcd_input() {
            return Ok(());
        }
        Err(
            "no fusion pipeline is configured: set MODEL and/or RADAR_PCD_TOPIC / LIDAR_PCD_TOPIC"
                .into(),
        )
    }

    /// Log when bbox/grid sources point at a disabled PCD topic.
    pub fn warn_disabled_outputs(&self) {
        if !matches!(self.bbox3d_src, PCDSource::Disabled)
            && self.pcd_topic_for(self.bbox3d_src).is_empty()
        {
            tracing::warn!(
                "BBOX3D_SRC={:?} names a sensor with an empty PCD topic; fusion/boxes3d will not be declared",
                self.bbox3d_src
            );
        }
        if self.has_fusion_model()
            && !matches!(self.grid_src, PCDSource::Disabled)
            && self.pcd_topic_for(self.grid_src).is_empty()
        {
            tracing::warn!(
                "GRID_SRC={:?} names a sensor with an empty PCD topic; occupancy grid will not be declared",
                self.grid_src
            );
        }
    }
}

/// System hostname used as the Zenoh session namespace.
///
/// Empty or `/`-containing hostnames would create unintended sub-keys, so we
/// fall back to `"localhost"` and warn. Two devices both falling back would
/// silently share a namespace; that is a deployment defect.
fn zenoh_namespace() -> String {
    let raw = gethostname::gethostname().to_string_lossy().into_owned();
    if raw.is_empty() || raw.contains('/') {
        tracing::warn!(
            hostname = %raw,
            "system hostname is empty or contains '/' — falling back to \"localhost\""
        );
        "localhost".into()
    } else {
        raw
    }
}

/// Batches that each Zenoh link queues at the `Data` priority.
const POINT_CLOUD_QUEUE_SIZE: usize = 16;

impl From<Args> for Config {
    fn from(args: Args) -> Self {
        let mut config = Config::default();

        // Session namespace = hostname: application keys are bare
        // (`fusion/radar`) and the wire form is `{hostname}/fusion/radar`.
        config
            .insert_json5("namespace", &json!(zenoh_namespace()).to_string())
            .unwrap();

        config
            .insert_json5("mode", &json!(args.mode).to_string())
            .unwrap();

        if !args.connect.is_empty() {
            config
                .insert_json5("connect/endpoints", &json!(args.connect).to_string())
                .unwrap();
        }

        if !args.listen.is_empty() {
            config
                .insert_json5("listen/endpoints", &json!(args.listen).to_string())
                .unwrap();
        }

        if args.no_multicast_scouting {
            config
                .insert_json5("scouting/multicast/enabled", &json!(false).to_string())
                .unwrap();
        }

        config
            .insert_json5("scouting/multicast/interface", &json!("lo").to_string())
            .unwrap();

        config
            .insert_json5(
                "transport/link/tx/queue/size/data",
                &json!(POINT_CLOUD_QUEUE_SIZE).to_string(),
            )
            .unwrap();

        config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::collections::HashMap;

    /// Env-bound arguments with a non-empty default where we have consciously
    /// decided that an empty value is NOT meaningful (so scrubbing to the
    /// default is correct).
    const SCRUB_REVIEWED: &[&str] = &[
        "INFO_TOPIC",
        "MAX_MODEL_AGE",
        "BBOX3D_TOPIC",
        "BBOX3D_SRC",
        "CAMERA_TOPIC",
        "RADARCUBE_TOPIC",
        "MODEL_OUTPUT_TOPIC",
        "MODEL_THRESHOLD",
        "MODEL_GRID_SIZE",
        "ENGINE",
        "LOGITS",
        "TRACK_EXTRA_LIFESPAN",
        "TRACK_IOU",
        "TRACK_UPDATE",
        "GRID_TOPIC",
        "GRID_SRC",
        "RANGE_BIN_LIMIT",
        "RANGE_BIN_WIDTH",
        "ANGLE_BIN_LIMIT",
        "ANGLE_BIN_WIDTH",
        "THRESHOLD",
        "BIN_DELAY",
        "BACKGROUND_INDEX",
        "MODE",
        "SYNC_WAIT",
        "MAX_TEMPORAL_DELTA",
        "MAX_GRID_DELTA",
        "MODEL_BUFFER_SIZE",
        "CAMERA_BUFFER_SIZE",
        "RADAR_TIME_OFFSET",
        "LIDAR_TIME_OFFSET",
        "STATS_INTERVAL",
        "CLASS_RADIUS",
    ];

    #[test]
    fn zenoh_config_queues_16_batches_for_point_clouds() {
        let args = Args::parse_from(["edgefirst-fusion"]);
        let size = Config::from(args)
            .get_json("transport/link/tx/queue/size")
            .unwrap();
        let size: serde_json::Value = serde_json::from_str(&size).unwrap();
        assert_eq!(size["data"], 16);
    }

    #[test]
    fn every_env_arg_is_either_scrubbable_or_explicitly_kept() {
        for arg in Args::command().get_arguments() {
            let Some(env) = arg.get_env() else { continue };
            let name = env.to_string_lossy().into_owned();
            let has_nonempty_default = arg
                .get_default_values()
                .first()
                .is_some_and(|d| !d.is_empty());
            if has_nonempty_default && !KEEP.contains(&name.as_str()) {
                assert!(
                    SCRUB_REVIEWED.contains(&name.as_str()),
                    "{name} has a non-empty default; decide whether empty is meaningful \
                     and add it to KEEP or SCRUB_REVIEWED"
                );
            }
        }
    }

    /// Fake environment lookup over a fixed table; never touches the process
    /// environment.
    fn lookup(env: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let table: HashMap<String, String> = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| table.get(name).cloned()
    }

    #[test]
    fn empty_env_vars_lists_only_empty_bound_vars() {
        let env = [
            ("MAX_MODEL_AGE", ""),
            ("THRESHOLD", ""),
            ("LOGITS", ""),
            ("MODEL_POLAR", ""),
            ("TRACK_IOU", "0.3"),
            ("NOT_A_FUSION_ARG", ""),
        ];
        let mut found = empty_env_vars::<Args>(&[], lookup(&env));
        found.sort();
        assert_eq!(
            found,
            ["LOGITS", "MAX_MODEL_AGE", "MODEL_POLAR", "THRESHOLD"]
        );
    }

    #[test]
    fn empty_env_vars_ignores_unset_and_nonempty() {
        let env = [("MAX_MODEL_AGE", "0.5"), ("ENGINE", "cpu")];
        assert!(empty_env_vars::<Args>(&[], lookup(&env)).is_empty());
        assert!(empty_env_vars::<Args>(&[], lookup(&[])).is_empty());
    }

    #[test]
    fn empty_env_vars_never_lists_unbound_names() {
        let env = [("NOT_A_FUSION_ARG", ""), ("PATH", "")];
        assert!(empty_env_vars::<Args>(&[], lookup(&env)).is_empty());
    }

    #[test]
    fn keep_excludes_empty_disable_sentinels() {
        let env = [
            ("LIDAR_OUTPUT_TOPIC", ""),
            ("RADAR_OUTPUT_TOPIC", ""),
            ("VISION_MODEL_TOPIC", ""),
            ("MODEL_INFO_TOPIC", ""),
            ("RADAR_PCD_TOPIC", ""),
            ("BBOX3D_TOPIC", ""),
            ("MAX_MODEL_AGE", ""),
        ];
        let mut found = empty_env_vars::<Args>(KEEP, lookup(&env));
        found.sort();
        for kept in KEEP {
            assert!(!found.contains(&(*kept).to_owned()), "{kept} must be kept");
        }
        assert_eq!(found, ["BBOX3D_TOPIC", "MAX_MODEL_AGE"]);

        // Without the allowlist the same sentinels would be scrubbed.
        let unkept = empty_env_vars::<Args>(&[], lookup(&env));
        for kept in KEEP {
            assert!(unkept.contains(&(*kept).to_owned()), "{kept} is env-bound");
        }
    }

    fn parse_cli() -> Args {
        Args::parse_from([
            "edgefirst-fusion",
            "--mode",
            "peer",
            "--lidar-output-topic",
            "fusion/lidar",
            "--radar-output-topic",
            "fusion/radar",
            "--info-topic",
            "camera/info",
            "--vision-model-topic",
            "model/output",
            "--model-info-topic",
            "model/info",
            "--bbox3d-topic",
            "fusion/boxes3d",
            "--radarcube-topic",
            "radar/cube",
            "--model-output-topic",
            "fusion/model_output",
            "--grid-topic",
            "fusion/occupancy",
            "--camera-topic",
            "camera/frame",
        ])
    }

    #[test]
    fn zenoh_config_sets_namespace() {
        let ns = zenoh_namespace();
        assert!(!ns.is_empty(), "namespace should be non-empty");
        assert!(!ns.contains('/'), "namespace must not contain '/'");
        let rendered = Config::from(parse_cli()).to_string();
        assert!(
            rendered.contains(&ns),
            "config should include namespace {ns}: {rendered}"
        );
    }

    #[test]
    fn cli_topics_have_no_rt_prefix() {
        let args = parse_cli();
        assert_eq!(args.lidar_output_topic, "fusion/lidar");
        assert_eq!(args.radar_output_topic, "fusion/radar");
        assert_eq!(args.info_topic, "camera/info");
        assert_eq!(args.vision_model_topic, "model/output");
        assert_eq!(args.model_info_topic, "model/info");
        assert_eq!(args.bbox3d_topic, "fusion/boxes3d");
        assert_eq!(args.radarcube_topic, "radar/cube");
        assert_eq!(args.model_output_topic, "fusion/model_output");
        assert_eq!(args.grid_topic, "fusion/occupancy");
        assert_eq!(args.camera_topic, "camera/frame");
        assert_eq!(args.radar_pcd_topic, "radar/clusters");
        assert_eq!(args.bbox3d_src, PCDSource::Radar);
    }

    fn args_from(extra: &[&str]) -> Args {
        let mut argv = vec!["edgefirst-fusion"];
        argv.extend(extra);
        let mut args = Args::parse_from(argv);
        args.normalize();
        args
    }

    #[test]
    fn pairing_defaults() {
        let args = args_from(&[]);
        assert_eq!(args.sync_wait, 0.05);
        assert_eq!(args.max_temporal_delta, 0.1);
        assert_eq!(args.model_buffer_size, 16);
        assert_eq!(args.camera_buffer_size, 8);
        assert_eq!(args.radar_time_offset, 0.0);
        assert_eq!(args.lidar_time_offset, 0.0);
        assert_eq!(args.stats_interval, 10.0);
        assert_eq!(args.max_temporal_delta_ns(), 100_000_000);
        assert_eq!(args.max_grid_delta, 0.3);
        assert_eq!(args.max_grid_delta_ns(), 300_000_000);
    }

    #[test]
    fn out_of_range_pairing_args_are_rejected() {
        for extra in [
            ["--sync-wait", "10.5"],
            ["--sync-wait", "1e30"],
            ["--max-temporal-delta", "3601"],
            ["--max-grid-delta", "3601"],
            ["--max-grid-delta", "-0.1"],
            ["--stats-interval", "86401"],
            ["--radar-time-offset", "10.5"],
            ["--radar-time-offset", "-10.5"],
            ["--lidar-time-offset", "11"],
            ["--lidar-time-offset", "-1e30"],
        ] {
            let args = args_from(&extra);
            assert!(args.validate_pipeline().is_err(), "{extra:?} accepted");
        }
        let args = args_from(&[
            "--sync-wait",
            "10",
            "--max-temporal-delta",
            "3600",
            "--max-grid-delta",
            "0",
            "--stats-interval",
            "86400",
            "--radar-time-offset",
            "-10",
            "--lidar-time-offset",
            "10",
        ]);
        assert!(args.validate_pipeline().is_ok());
        assert_eq!(args.max_grid_delta_ns(), 0);
    }

    fn radii(text: &str) -> Vec<(String, f32)> {
        parse_class_radius(text).unwrap_or_else(|e| panic!("{text:?}: {e}"))
    }

    fn pairs(expected: &[(&str, f32)]) -> Vec<(String, f32)> {
        expected.iter().map(|(l, r)| ((*l).into(), *r)).collect()
    }

    #[test]
    fn class_radius_accepts_label_and_metres_pairs() {
        let cases: [(&str, &[(&str, f32)]); 17] = [
            ("person=0.5", &[("person", 0.5)]),
            (
                "Person = 0.4 , chair=0.6",
                &[("Person", 0.4), ("chair", 0.6)],
            ),
            ("", &[("person", 0.5)]),
            ("  ", &[("person", 0.5)]),
            ("none", &[]),
            (" NONE ", &[]),
            ("chair=0.6", &[("chair", 0.6)]),
            ("traffic light=1.0", &[("traffic light", 1.0)]),
            ("person=0.1", &[("person", 0.1)]),
            ("person=3.0", &[("person", 3.0)]),
            ("person=1", &[("person", 1.0)]),
            ("person=2.25", &[("person", 2.25)]),
            (
                "\t person\t=\t0.5 ,\tchair = 1\t",
                &[("person", 0.5), ("chair", 1.0)],
            ),
            (" \t", &[("person", 0.5)]),
            ("\u{a0}person=0.5", &[("\u{a0}person", 0.5)]),
            ("person=0.09999999999999999999", &[("person", 0.1)]),
            ("person=3.00000000000000000001", &[("person", 3.0)]),
        ];
        for (text, expected) in cases {
            assert_eq!(radii(text), pairs(expected), "{text:?}");
        }
    }

    #[test]
    fn malformed_class_radius_stops_startup_naming_the_entry() {
        let cases = [
            ("person=0.05", "person=0.05"),
            ("person=0.0999999999", "person=0.0999999999"),
            ("person=3.1", "person=3.1"),
            ("person=3.0000000001", "person=3.0000000001"),
            ("person=0.5,PERSON=0.4", "PERSON=0.4"),
            ("person", "person"),
            ("person=0.5,", ""),
            (",person=0.5", ""),
            ("person=0.5,,chair=1", ""),
            ("=0.5", "=0.5"),
            ("person=", "person="),
            ("person=abc", "person=abc"),
            ("person=+0.5", "person=+0.5"),
            ("person=-0.5", "person=-0.5"),
            ("person=5e-1", "person=5e-1"),
            ("person=0.5m", "person=0.5m"),
            ("person=0.5=1", "person=0.5=1"),
            ("a=b=0.5", "a=b=0.5"),
            ("person=0.5\u{a0}", "person=0.5\u{a0}"),
            ("person=0.5\n", "person=0.5\n"),
            ("\u{a0}", "\u{a0}"),
            ("none\u{feff}", "none\u{feff}"),
            ("person=0.0999999999999999", "person=0.0999999999999999"),
            ("person=.5", "person=.5"),
            ("person=1.", "person=1."),
            ("person=nan", "person=nan"),
            ("person=inf", "person=inf"),
            ("chair=0.6, person=9", "person=9"),
            ("none,person=0.5", "none"),
        ];
        for (text, entry) in cases {
            let args = args_from(&["--class-radius", text]);
            let error = args.validate_pipeline().expect_err(text);
            assert!(
                error.contains("CLASS_RADIUS") && error.contains(&format!("{entry:?}")),
                "{text:?}: {error}"
            );
        }
    }

    #[test]
    fn class_radius_default_and_off() {
        for argv in [&[][..], &["--class-radius", ""]] {
            let args = args_from(argv);
            assert!(args.validate_pipeline().is_ok());
            assert_eq!(radii(&args.class_radius), pairs(&[("person", 0.5)]));
        }
        let args = args_from(&["--class-radius", "none"]);
        assert!(args.validate_pipeline().is_ok());
        assert!(radii(&args.class_radius).is_empty());
    }

    #[test]
    fn seconds_to_ns_saturates() {
        assert_eq!(seconds_to_ns(f32::MAX), u64::MAX);
        assert_eq!(seconds_to_ns(-1.0), 0);
        assert_eq!(seconds_to_ns(3600.0), 3_600_000_000_000);
    }

    #[test]
    fn negative_offsets_parse_and_negative_wait_is_rejected() {
        let args = args_from(&["--lidar-time-offset", "-0.025"]);
        assert_eq!(args.lidar_time_offset, -0.025);
        let args = args_from(&["--sync-wait", "-1"]);
        assert!(args.validate_pipeline().is_err());
    }

    #[test]
    fn non_finite_pairing_args_are_rejected() {
        for extra in [
            ["--sync-wait", "inf"],
            ["--max-temporal-delta", "inf"],
            ["--max-grid-delta", "NaN"],
            ["--stats-interval", "NaN"],
            ["--radar-time-offset", "-inf"],
            ["--lidar-time-offset", "NaN"],
        ] {
            let args = args_from(&extra);
            assert!(args.validate_pipeline().is_err(), "{extra:?} accepted");
        }
    }

    #[test]
    fn validate_rejects_idle_pipeline() {
        let args = args_from(&["--radar-pcd-topic", ""]);
        assert!(args.validate_pipeline().is_err());
        assert!(!args.bbox3d_enabled());
    }

    #[test]
    fn validate_accepts_stock_radar_defaults() {
        let args = args_from(&[]);
        assert!(args.validate_pipeline().is_ok());
        assert_eq!(args.radar_pcd_topic, "radar/clusters");
        assert!(args.bbox3d_enabled());
        assert!(!args.grid_enabled());
    }

    #[test]
    fn bbox3d_omitted_when_src_topic_disagree() {
        let args = args_from(&["--bbox3d-src", "lidar", "--lidar-pcd-topic", ""]);
        assert!(!args.bbox3d_enabled());
        let args = args_from(&["--bbox3d-src", "disabled"]);
        assert!(!args.bbox3d_enabled());
    }

    #[test]
    fn fusion_default_assignments_have_no_spaces_around_eq() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fusion.default");
        let text = std::fs::read_to_string(path).expect("fusion.default");
        let assignment = regex_lite_or_manual_assignment_lines(&text);
        assert!(
            !assignment.is_empty(),
            "fusion.default should contain KEY=\"value\" assignments"
        );
        for (line_no, line) in assignment {
            assert!(
                line.contains("=\""),
                "line {line_no}: expected KEY=\"value\", got {line}"
            );
            assert!(
                !line.contains(" =") && !line.contains("= "),
                "line {line_no}: spaces around '=': {line}"
            );
        }
    }

    fn regex_lite_or_manual_assignment_lines(text: &str) -> Vec<(usize, &str)> {
        text.lines()
            .enumerate()
            .filter_map(|(i, line)| {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    return None;
                }
                Some((i + 1, trimmed))
            })
            .collect()
    }
}
