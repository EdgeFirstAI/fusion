// Copyright 2025 Au-Zone Technologies Inc.
// SPDX-License-Identifier: Apache-2.0

//! Rolling scan, pairing and latency statistics, logged at `--stats-interval`.

use std::{collections::VecDeque, time::Duration};

const WINDOW: usize = 256;

/// Rolling window of signed nanosecond samples summarised as median, and 95th
/// percentile and maximum of the magnitude.
#[derive(Debug)]
pub struct DelayStats {
    name: &'static str,
    values: VecDeque<i64>,
}

impl DelayStats {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            values: VecDeque::with_capacity(WINDOW),
        }
    }

    pub fn record_ns(&mut self, v: i64) {
        if self.values.len() == WINDOW {
            self.values.pop_front();
        }
        self.values.push_back(v);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// `name p50=…ms p95=…ms max=…ms`, where p95 (nearest rank) and max are
    /// taken over the absolute values.
    pub fn summary(&self) -> Option<String> {
        if self.values.is_empty() {
            return None;
        }
        let mut sorted: Vec<i64> = self.values.iter().copied().collect();
        sorted.sort_unstable();
        let p50 = sorted[sorted.len() / 2];
        let mut magnitudes: Vec<u64> = sorted.iter().map(|v| v.unsigned_abs()).collect();
        magnitudes.sort_unstable();
        let p95 = magnitudes[(magnitudes.len() * 95).div_ceil(100) - 1];
        let max = magnitudes[magnitudes.len() - 1];
        Some(format!(
            "{} p50={:.1}ms p95={:.1}ms max={:.1}ms",
            self.name,
            p50 as f64 * 1e-6,
            p95 as f64 * 1e-6,
            max as f64 * 1e-6
        ))
    }
}

fn duration_ns(d: Duration) -> i64 {
    i64::try_from(d.as_nanos()).unwrap_or(i64::MAX)
}

/// Per-thread scan and pairing counters. A point-cloud thread counts its
/// scans, and `model/output` selections and grid selections separately; the
/// fusion-model thread counts radar-cube and camera-frame pairing and stale
/// conversions.
#[derive(Debug)]
pub struct PairStats {
    cube_camera: bool,
    pub paired: u64,
    pub too_far: u64,
    pub missing: u64,
    /// Camera frames converted later than the camera buffer pool guarantees.
    pub stale: u64,
    pub grid_too_far: u64,
    pub grid_missing: u64,
    /// Point clouds taken from the subscriber: the sum of `skipped`,
    /// `published` and `failed`.
    pub received: u64,
    /// Point clouds discarded because a newer one was waiting.
    pub skipped: u64,
    /// Point clouds processed without an error.
    pub published: u64,
    /// Point clouds that could not be read or whose output could not be
    /// published.
    pub failed: u64,
    /// Too-far warning already logged; re-armed after each stats interval
    /// that counted a too-far pairing.
    pub warned_too_far: bool,
    pub warned_grid_too_far: bool,
    /// Pairing stamp difference (input − target).
    pub delta_ns: DelayStats,
    /// Grid stamp − point-cloud stamp.
    pub grid_delta_ns: DelayStats,
    /// Time spent waiting for a bracketing sample.
    pub waited_ns: DelayStats,
    /// Time from taking a point cloud to the end of its processing, less the
    /// wait recorded by `record_wait`.
    pub work_ns: DelayStats,
    /// Time labelling the objects of classes with a radius, for the point
    /// clouds that had one.
    pub radius_ns: DelayStats,
    /// Wait recorded since the last `record_work`.
    scan_wait: Duration,
    /// Receive wall time − point-cloud stamp.
    pub latency_ns: DelayStats,
}

impl PairStats {
    fn new(cube_camera: bool) -> Self {
        Self {
            cube_camera,
            paired: 0,
            too_far: 0,
            missing: 0,
            stale: 0,
            grid_too_far: 0,
            grid_missing: 0,
            received: 0,
            skipped: 0,
            published: 0,
            failed: 0,
            warned_too_far: false,
            warned_grid_too_far: false,
            delta_ns: DelayStats::new("delta"),
            grid_delta_ns: DelayStats::new("grid_delta"),
            waited_ns: DelayStats::new("wait"),
            work_ns: DelayStats::new("work"),
            radius_ns: DelayStats::new("radius"),
            scan_wait: Duration::ZERO,
            latency_ns: DelayStats::new("latency"),
        }
    }

    /// Point cloud paired with `model/output` and the fusion grid.
    pub fn point_cloud() -> Self {
        Self::new(false)
    }

    /// Radar cube paired with a converted camera frame.
    pub fn cube_camera() -> Self {
        Self::new(true)
    }

    /// Record time the current point cloud spent waiting for a sample.
    pub fn record_wait(&mut self, wait: Duration) {
        self.waited_ns.record_ns(duration_ns(wait));
        self.scan_wait += wait;
    }

    /// Record the work on the current point cloud, which took `elapsed`
    /// including its waits.
    pub fn record_work(&mut self, elapsed: Duration) {
        let wait = std::mem::take(&mut self.scan_wait);
        self.work_ns
            .record_ns(duration_ns(elapsed.saturating_sub(wait)));
    }

    /// Record the time spent labelling the objects of classes with a radius.
    pub fn record_radius(&mut self, elapsed: Duration) {
        self.radius_ns.record_ns(duration_ns(elapsed));
    }

    fn line(&self, label: &str) -> String {
        let mut line = format!(
            "[{label}] paired={} too_far={} missing={}",
            self.paired, self.too_far, self.missing
        );
        if self.cube_camera {
            line += &format!(" stale={}", self.stale);
        } else {
            line += &format!(
                " grid_too_far={} grid_missing={} received={} skipped={} published={} failed={}",
                self.grid_too_far,
                self.grid_missing,
                self.received,
                self.skipped,
                self.published,
                self.failed
            );
        }
        let delays = [
            &self.delta_ns,
            &self.grid_delta_ns,
            &self.waited_ns,
            &self.latency_ns,
            &self.work_ns,
            &self.radius_ns,
        ];
        for summary in delays.iter().filter_map(|s| s.summary()) {
            line.push(' ');
            line += &summary;
        }
        line
    }

    /// Log counters and delay summaries, then start a new window.
    pub fn log_and_reset(&mut self, label: &str) {
        log::info!("{}", self.line(label));
        if self.too_far > 0 {
            self.warned_too_far = false;
        }
        if self.grid_too_far > 0 {
            self.warned_grid_too_far = false;
        }
        self.paired = 0;
        self.too_far = 0;
        self.missing = 0;
        self.stale = 0;
        self.grid_too_far = 0;
        self.grid_missing = 0;
        self.received = 0;
        self.skipped = 0;
        self.published = 0;
        self.failed = 0;
        self.delta_ns.clear();
        self.grid_delta_ns.clear();
        self.waited_ns.clear();
        self.latency_ns.clear();
        self.work_ns.clear();
        self.radius_ns.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_stats_median_and_max() {
        let mut s = DelayStats::new("delta");
        for v in [5_000_000i64, -1_000_000, 3_000_000] {
            s.record_ns(v);
        }
        let line = s.summary().unwrap();
        assert!(line.contains("delta"));
        assert!(line.contains("p50=3.0ms"), "{line}");
        assert!(line.contains("max=5.0ms"), "{line}");
    }

    fn summary_of_ms(values: impl IntoIterator<Item = i64>) -> Option<String> {
        let mut s = DelayStats::new("x");
        for ms in values {
            s.record_ns(ms * 1_000_000);
        }
        s.summary()
    }

    #[test]
    fn delay_stats_95th_percentile() {
        let cases: [(Vec<i64>, Option<&str>); 8] = [
            (vec![], None),
            (vec![7], Some("x p50=7.0ms p95=7.0ms max=7.0ms")),
            (vec![9, 1], Some("x p50=9.0ms p95=9.0ms max=9.0ms")),
            (
                (1..=20).rev().collect(),
                Some("x p50=11.0ms p95=19.0ms max=20.0ms"),
            ),
            (
                (1..=21).collect(),
                Some("x p50=11.0ms p95=20.0ms max=21.0ms"),
            ),
            (
                (1..=100).collect(),
                Some("x p50=51.0ms p95=95.0ms max=100.0ms"),
            ),
            (
                (1..=1000).collect(),
                Some("x p50=873.0ms p95=988.0ms max=1000.0ms"),
            ),
            (
                (-100..=-1).collect(),
                Some("x p50=-50.0ms p95=95.0ms max=100.0ms"),
            ),
        ];
        for (values, expected) in cases {
            let n = values.len();
            assert_eq!(summary_of_ms(values).as_deref(), expected, "{n} samples");
        }
    }

    #[test]
    fn work_excludes_the_wait_of_the_same_scan() {
        let mut s = PairStats::point_cloud();
        s.record_wait(Duration::from_millis(30));
        s.record_work(Duration::from_millis(80));
        assert_eq!(
            s.work_ns.summary().unwrap(),
            "work p50=50.0ms p95=50.0ms max=50.0ms"
        );
        s.work_ns.clear();
        s.record_work(Duration::from_millis(40));
        assert_eq!(
            s.work_ns.summary().unwrap(),
            "work p50=40.0ms p95=40.0ms max=40.0ms"
        );
    }

    #[test]
    fn empty_stats_have_no_summary() {
        assert!(DelayStats::new("x").summary().is_none());
    }

    #[test]
    fn window_is_bounded() {
        let mut s = DelayStats::new("x");
        for i in 0..1000 {
            s.record_ns(i);
        }
        assert_eq!(s.len(), 256);
    }

    #[test]
    fn log_and_reset_clears_interval_counters() {
        let mut s = PairStats {
            paired: 3,
            too_far: 2,
            missing: 1,
            grid_too_far: 4,
            grid_missing: 5,
            warned_too_far: true,
            warned_grid_too_far: true,
            received: 9,
            skipped: 3,
            published: 4,
            failed: 2,
            ..PairStats::point_cloud()
        };
        s.delta_ns.record_ns(1);
        s.grid_delta_ns.record_ns(1);
        s.record_wait(Duration::from_millis(1));
        s.record_work(Duration::from_millis(2));
        s.record_radius(Duration::from_millis(1));
        s.log_and_reset("test");
        assert_eq!((s.paired, s.too_far, s.missing), (0, 0, 0));
        assert_eq!((s.grid_too_far, s.grid_missing), (0, 0));
        assert!(!s.warned_too_far && !s.warned_grid_too_far);
        assert!(s.delta_ns.summary().is_none());
        assert!(s.grid_delta_ns.summary().is_none());
        assert_eq!((s.received, s.skipped), (0, 0));
        assert_eq!((s.published, s.failed), (0, 0));
        assert!(s.waited_ns.summary().is_none());
        assert!(s.work_ns.summary().is_none());
        assert!(s.radius_ns.summary().is_none());
    }

    #[test]
    fn warnings_rearm_only_after_an_interval_with_skips() {
        let mut s = PairStats::point_cloud();
        s.too_far = 1;
        s.warned_too_far = true;
        s.warned_grid_too_far = true;
        s.log_and_reset("test");
        assert!(!s.warned_too_far);
        assert!(s.warned_grid_too_far, "no grid skip in the interval");
    }

    #[test]
    fn point_cloud_line_has_grid_counters() {
        let mut s = PairStats::point_cloud();
        s.grid_too_far = 2;
        s.grid_missing = 3;
        s.grid_delta_ns.record_ns(-144_000_000);
        (s.received, s.skipped, s.published, s.failed) = (9, 3, 4, 2);
        s.record_work(Duration::from_millis(40));
        let line = s.line("fusion/radar");
        assert!(
            line.starts_with(
                "[fusion/radar] paired=0 too_far=0 missing=0 grid_too_far=2 grid_missing=3 \
                 received=9 skipped=3 published=4 failed=2 "
            ),
            "{line}"
        );
        assert!(line.contains("grid_delta p50=-144.0ms"), "{line}");
        assert!(
            line.ends_with("work p50=40.0ms p95=40.0ms max=40.0ms"),
            "{line}"
        );
        assert!(!line.contains("stale"), "{line}");
        s.record_radius(Duration::from_micros(1500));
        let line = s.line("fusion/lidar");
        assert!(
            line.ends_with("radius p50=1.5ms p95=1.5ms max=1.5ms"),
            "{line}"
        );
    }

    #[test]
    fn cube_camera_line_has_stale() {
        let mut s = PairStats::cube_camera();
        s.stale = 1;
        let line = s.line("fusion/model cube↔camera");
        assert!(
            line.ends_with("paired=0 too_far=0 missing=0 stale=1"),
            "{line}"
        );
    }
}
