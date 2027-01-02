# EdgeFirst Fusion

**Multi-modal sensor fusion with ML inference, object tracking, and occupancy grid generation for edge AI platforms**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.94%2B-orange.svg)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20ARM64%20%7C%20x86__64-lightgrey.svg)]()
[![Build Status](https://github.com/EdgeFirstAI/fusion/actions/workflows/build.yml/badge.svg)](https://github.com/EdgeFirstAI/fusion/actions/workflows/build.yml)
[![Test Status](https://github.com/EdgeFirstAI/fusion/actions/workflows/test.yml/badge.svg)](https://github.com/EdgeFirstAI/fusion/actions/workflows/test.yml)

---

## Overview

EdgeFirst Fusion is a real-time sensor fusion service designed for edge AI perception systems. It combines data from cameras, radar, and LiDAR sensors to perform late fusion classification, ML-based occupancy grid prediction, and multi-object tracking. The service publishes ROS2-compatible messages over Zenoh for seamless integration with robotics and vision ecosystems.

**Key Features:**

- **Late Fusion** - Projects radar/LiDAR points onto camera segmentation masks for per-point classification
- **ML Inference** - Runs TFLite models for radar-camera fusion occupancy grids
- **Object Tracking** - ByteTrack-based multi-object tracker with Kalman filtering
- **Occupancy Grids** - Generates polar or cartesian occupancy grids from sensor data
- **3D Bounding Boxes** - Produces 3D bounding boxes from clustered point clouds
- **Zero-Copy DMA** - Direct memory access for low-latency camera frame processing
- **Hardware Acceleration** - NXP G2D for image format conversion, NPU for ML inference
- **Production Ready** - Tracy profiling, journald logging, configurable Zenoh transport

---

## EdgeFirst Perception Ecosystem

EdgeFirst Fusion is the **sensor fusion layer** of the EdgeFirst Perception Middleware — a modular software stack for edge AI vision systems.

### Architecture Context

```mermaid
graph LR
    subgraph "Sensor Inputs"
        Camera["Camera Service"]
        Radar["Radar Publisher"]
        LiDAR["LiDAR Publisher"]
    end

    subgraph "EdgeFirst Perception Middleware"
        Zenoh["Zenoh Messaging<br/>(ROS2 CDR)"]
    end

    subgraph "Fusion Processing"
        Fusion["Fusion Service<br/>(THIS REPO)"]
    end

    subgraph "Outputs"
        PCD["Classified<br/>Point Clouds"]
        Grid["Occupancy<br/>Grids"]
        BBox["3D Bounding<br/>Boxes"]
        Model["Model<br/>Predictions"]
    end

    Camera --> Zenoh
    Radar --> Zenoh
    LiDAR --> Zenoh

    Zenoh --> Fusion

    Fusion --> PCD
    Fusion --> Grid
    Fusion --> BBox
    Fusion --> Model

    style Fusion fill:#f96,stroke:#333,stroke-width:3px
```

**What Fusion Does:**

- **Subscribes** to camera frames, radar/LiDAR point clouds, and segmentation masks
- **Projects** 3D sensor points onto 2D camera masks using calibration transforms
- **Classifies** each point based on the vision model's segmentation output
- **Runs** ML models on radar cubes and camera frames for occupancy prediction
- **Tracks** objects across frames with Kalman-filtered ByteTrack
- **Publishes** enriched point clouds, occupancy grids, and 3D bounding boxes

**Learn More:** [EdgeFirst Perception Documentation](https://doc.edgefirst.ai/latest/perception)

---

## Quick Start

### Prerequisites

**Hardware:**

- NXP i.MX8M Plus based platform (Maivin, Raivin) or compatible ARM64 device
- Sensors: Camera + Radar and/or LiDAR
- Minimum: 2GB RAM, quad-core ARM Cortex-A53

**Software:**

- Linux kernel 5.10+ with V4L2 support
- Rust 1.94 or later (for building from source)
- EdgeFirst Camera, Radar, and/or LiDAR publisher services running
- OR: Pre-built binaries from [GitHub Releases](https://github.com/EdgeFirstAI/fusion/releases)

### Installation

**Option 1: Pre-built Binary (Recommended)**

```bash
# Download latest release for ARM64
wget https://github.com/EdgeFirstAI/fusion/releases/latest/download/edgefirst-fusion-linux-aarch64

# Make executable
chmod +x edgefirst-fusion-linux-aarch64

# Run with a fusion model
./edgefirst-fusion-linux-aarch64 --model model.tflite --track
```

**Option 2: Build from Source**

```bash
# Clone repository
git clone https://github.com/EdgeFirstAI/fusion.git
cd fusion

# Build release binary
cargo build --release

# Run
./target/release/edgefirst-fusion --model model.tflite --track
```

### Basic Usage

**Radar-Camera Fusion with Tracking:**

```bash
edgefirst-fusion \
  --model model.tflite \
  --engine npu \
  --track \
  --radar-pcd-topic radar/clusters \
  --grid-src radar
```

**LiDAR-Camera Fusion:**

```bash
edgefirst-fusion \
  --lidar-pcd-topic lidar/clusters \
  --bbox3d-src lidar \
  --grid-src lidar
```

**Custom Topics:**

```bash
edgefirst-fusion \
  --radar-pcd-topic radar/clusters \
  --lidar-pcd-topic lidar/clusters \
  --camera-topic camera/frame \
  --vision-model-topic model/output \
  --model model.tflite
```

---

## Configuration

### Command-Line Options

```bash
edgefirst-fusion --help
```

**Sensor Input Topics:**

- `--radar-pcd-topic <TOPIC>` - Radar point cloud input (default: `radar/clusters`). Set to empty (`""`) to disable. Unset uses the default; empty is not the same as unset.
- `--lidar-pcd-topic <TOPIC>` - LiDAR point cloud input (default: empty/disabled)
- `--camera-topic <TOPIC>` - CameraFrame input (default: `camera/frame`)
- `--radarcube-topic <TOPIC>` - Radar cube input (default: `radar/cube`)
- `--vision-model-topic <TOPIC>` - Unified vision model output (default: `model/output`). Set to empty (`""`) to disable.
- `--model-info-topic <TOPIC>` - Model info for label resolution (default: `model/info`). Set to empty (`""`) to disable.
- `--info-topic <TOPIC>` - Camera info input (default: `camera/info`)

**Output Topics:**

- `--radar-output-topic <TOPIC>` - Enriched radar point cloud (default: `fusion/radar`). Set to empty (`""`) to disable publishing.
- `--lidar-output-topic <TOPIC>` - Enriched LiDAR point cloud, including each input point's `reflect` (default: `fusion/lidar`). Set to empty (`""`) to disable publishing. See [Enriched Point Cloud Fields](ARCHITECTURE.md#enriched-point-cloud-fields) for the 21-byte point layout, 17 bytes with a fusion model.
- `--grid-topic <TOPIC>` - Occupancy grid output (default: `fusion/occupancy`)
- `--bbox3d-topic <TOPIC>` - 3D bounding boxes output (default: `fusion/boxes3d`; declared only when `--bbox3d-src` names an enabled PCD topic)
- `--model-output-topic <TOPIC>` - Model predictions output (default: `fusion/model_output`)

**ML Model Configuration:**

- `--model <PATH>` - Path to fusion model (TFLite `.tflite`)
- `--model-decoder <PATH>` - Path to model decoder (optional)
- `--engine <ENGINE>` - Inference engine: `npu`, `cpu` (default: `npu`)
- `--model-threshold <FLOAT>` - Detection threshold (default: `0.5`)
- `--model-grid-size <W> <H>` - Grid cell real-world size in meters (default: `1 1`)
- `--model-polar` - Use polar coordinate model grid
- `--logits` - Apply sigmoid to model output (default: `true`)

**Vision & Instance Detection:**

- `--max-model-age <SECS>` - Warn when the newest model output was received more than this long ago (default: `0.5`, 0 = disabled). A liveness check on receive time; it does not affect pairing.
- `--background-index <INT>` - Semantic-segmentation background class (`-1` = last channel, default)
- `--class-radius <LABEL=METRES,...>` - Radius around each detected object within which LiDAR points take its class (default: `person=0.5`). See [Class Radius](#class-radius)

**Temporal Pairing:**

See [Timestamps and Temporal Alignment](ARCHITECTURE.md#timestamps-and-temporal-alignment) for how these are used. Values outside these ranges are rejected at startup: `SYNC_WAIT` 0-10, `MAX_TEMPORAL_DELTA` and `MAX_GRID_DELTA` 0-3600, `STATS_INTERVAL` 0-86400, the time offsets -10 to 10, and the buffer sizes >= 1.

- `--sync-wait <SECS>` - Longest wait for a model output (or camera frame) stamped at or after the pairing target before using the nearest one available (default: `0.05`)
- `--max-temporal-delta <SECS>` - Largest stamp difference allowed between a point cloud and the model output it is fused with, and between a radar cube and its camera frame. Larger differences skip that input. `0` disables the check and always uses the nearest (default: `0.1`)
- `--max-grid-delta <SECS>` - Largest stamp difference allowed between a point cloud and the fusion-model grid it is fused with. The grid is paired on the point-cloud stamp without waiting, and is ready later than the point cloud, so the nearest grid lags by the model latency (about 145 ms on a Maivin). `0` disables the check (default: `0.3`)
- `--model-buffer-size <N>` - Model outputs buffered for stamp pairing (default: `16`)
- `--camera-buffer-size <N>` - Converted camera frames buffered for radar-cube pairing. A cube arrives 110-150 ms after its stamp, so its frame is several frames back (default: `8`)
- `--radar-time-offset <SECS>` - Added to the radar point-cloud stamp to form the `model/output` pairing target. May be negative (default: `0.0`)
- `--lidar-time-offset <SECS>` - Added to the LiDAR point-cloud stamp (start of sweep) to form the `model/output` pairing target. May be negative (default: `0.0`)
- `--stats-interval <SECS>` - Seconds between statistics log lines, 0 = disabled (default: `10.0`). Each point-cloud line counts the scans received, skipped, published and failed, and gives the median, 95th percentile and maximum of the pairing, wait, latency, work and class-radius times. See [Statistics](ARCHITECTURE.md#statistics) for every field

#### Class Radius

A detection box or mask also covers the wall and floor behind an object. For each class listed in `CLASS_RADIUS`, `fusion/lidar` labels the points of the object itself: those within the radius of its centre, including the ones the detection narrowly missed. The setting decides which points get a class label and nothing else.

| Value | Meaning |
|-------|---------|
| `person=0.5` | People, 0.5 m (the default, also used when the value is empty) |
| `Person=0.4, chair=0.6` | People 0.4 m, chairs 0.6 m |
| `chair=0.6` | Chairs 0.6 m. People have no radius |
| `none` | Off |

Labels are those of the model, in any letter case. One that is not among the model's first 255 labels is ignored with a warning. Until the labels arrive on `model/info`, and always when `MODEL_INFO_TOPIC` is empty or the model lists no labels, no class has a radius and every point a detection covers is labelled; the log says so when it starts and when it ends. Metres are a plain decimal number from 0.1 to 3.0. A malformed entry, a repeated label or a number out of range stops the service at startup with a message naming the entry. Classes that are not listed have no radius.

Leaving out the floor and filling in missed points need the `base_link` to `base_footprint` transform that the navigation costmap publishes on `tf`, and the LiDAR's own transform on `tf_static`. Without either, labels are only trimmed to the radius, and can include some floor.

That transform must be right. The costmap builds it from its `MOUNTING_HEIGHT`, which must be the height of `base_link` above the floor, and from its levelling. When it places the floor 0.10 m or more too low at the object, floor points beside the object can take its class. That is a `MOUNTING_HEIGHT` 0.10 m too large, or a level error or rising ramp of 2.3° for an object 2.5 m away and 1° at 6 m. When it places the floor too high, as with a `MOUNTING_HEIGHT` that is too small, the object's lowest points are left out.

Missed points are filled in only next to the ones the detection found, so the nearest part of something that touches the object can take its class too, up to about 0.2 m, unless another detection already labelled it. See [Class Radius](ARCHITECTURE.md#class-radius) for the rule.

**Tracking Configuration:**

- `--track` - Enable ByteTrack object tracking
- `--track-extra-lifespan <SECS>` - Track persistence after disappearing (default: `0.5`)
- `--track-iou <FLOAT>` - IoU threshold for track association (default: `0.1`)
- `--track-update <FLOAT>` - Kalman filter update factor, 0.0-1.0 (default: `0.4`)

**Occupancy Grid Configuration:**

- `--grid-src <radar|lidar|disabled>` - Occupancy grid source (default: `radar`)
- `--bbox3d-src <radar|lidar|disabled>` - 3D bounding box source (default: `radar`)
- `--range-bin-limit <MIN> <MAX>` - Range bin limits in meters (default: `0 16`)
- `--range-bin-width <FLOAT>` - Range bin width in meters (default: `1.0`)
- `--angle-bin-limit <MIN> <MAX>` - Angle bin limits in degrees (default: `-55 55`)
- `--angle-bin-width <FLOAT>` - Angle bin width in degrees (default: `6.875`)
- `--threshold <N>` - Occupancy bin count threshold in unclustered mode (default: `1`)
- `--bin-delay <N>` - Frames a bin must stay valid/invalid before it is drawn or removed (default: `3`)

**Zenoh Configuration:**

- `--mode <peer|client|router>` - Zenoh participant mode (default: `peer`)
- `--connect <ENDPOINT>` - Connect to Zenoh router
- `--listen <ENDPOINT>` - Listen for Zenoh connections
- `--no-multicast-scouting` - Disable multicast discovery

**Debugging:**

- `--tracy` - Enable Tracy profiler broadcast

### Environment Variables

All command-line flags can be set via environment variables (uppercase, underscore-separated):

```bash
export MODEL=/path/to/model.tflite
export ENGINE=npu
export TRACK=true

edgefirst-fusion  # Uses environment configuration
```

systemd `EnvironmentFile=` (for example `/etc/default/fusion`) must use `KEY="value"` with **no spaces** around `=`. The shipped [`fusion.default`](fusion.default) template follows that format. At least one of `MODEL`, `RADAR_PCD_TOPIC`, or `LIDAR_PCD_TOPIC` must be set or the process exits 1 (previously it exited 0 with no work). `Restart=always` will still retry until the platform unit adds `RestartPreventExitStatus=1`.

---

## Platform Support

### Tested Platforms

| Platform | Architecture | Status | Notes |
|----------|--------------|--------|-------|
| Maivin + Raivin | ARM64 (i.MX8M Plus) | Fully Supported | Primary target, NPU + G2D acceleration |
| NXP i.MX8M Plus EVK | ARM64 | Supported | Hardware acceleration available |
| Generic ARM64 Linux | ARM64 | Partial | CPU-only inference, no G2D |
| x86_64 Linux | x86_64 | Development Only | CPU inference, software image conversion |

### Sensor Compatibility

**Radar:** Any sensor publishing `sensor_msgs/PointCloud2` to Zenoh (e.g., SmartMicro DRVEGRD series)

**LiDAR:** Any sensor publishing `sensor_msgs/PointCloud2` to Zenoh (e.g., Ouster OS1)

**Camera:** EdgeFirst Camera service providing CameraFrame tensors and segmentation masks

---

## Development

### Building from Source

```bash
# Clone repository
git clone https://github.com/EdgeFirstAI/fusion.git
cd fusion

# Build with all features
cargo build --release

# Run tests
cargo test

# Generate documentation
cargo doc --no-deps --open
```

### Project Structure

```
fusion/
├── src/
│   ├── main.rs          # Main loop, Zenoh pub/sub, thread coordination
│   ├── args.rs           # CLI argument parsing (clap derive)
│   ├── image.rs          # CameraFrame import, G2D image conversion
│   ├── fusion_model.rs   # ML model thread (TFLite inference)
│   ├── tflite_model.rs   # TFLite model loading and inference
│   ├── mask.rs            # Segmentation mask processing, flood fill
│   ├── pcd.rs             # Point cloud parsing and serialization
│   ├── radius.rs         # Class labels within a radius of each object
│   ├── radius_scenes.rs  # Ray-cast scenes that test the class radius
│   ├── transform.rs       # 3D-to-2D projection, coordinate transforms
│   ├── simd.rs           # NEON SIMD kernels (aarch64) with scalar fallback
│   ├── tracker.rs         # ByteTrack multi-object tracker
│   └── kalman.rs          # Kalman filter for state estimation
├── tflitec-sys/           # TensorFlow Lite C API FFI bindings
├── Cargo.toml             # Project dependencies
└── README.md              # This file
```

**See also:**

- [ARCHITECTURE.md](ARCHITECTURE.md) - Detailed architecture and design decisions
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines and development workflow
- [SECURITY.md](SECURITY.md) - Security policy and vulnerability reporting

---

## Troubleshooting

### Common Issues

**Problem: "No Camera Info" or "No Mask" warnings**

```bash
# Ensure camera and vision model services are running
# Check that the camera publishes CameraInfo
zenoh-cli query "camera/info"

# Check that the vision model publishes model output
zenoh-cli query "model/output"
```

**Problem: "Did not find transform from base_link" warning**

```bash
# Ensure tf_static transforms are published for your sensor frame IDs
# Fusion waits 2 seconds at startup for transforms
zenoh-cli query "tf_static"
```

**Problem: Model inference not running**

```bash
# Check that the model file exists and is readable
ls -la /path/to/model.tflite

# Try CPU engine if NPU is not available
edgefirst-fusion --model model.tflite --engine cpu

# Check for TFLite library
ldconfig -p | grep tensorflow
```

**Problem: Low processing rate**

```bash
# Enable Tracy profiling to identify bottlenecks
edgefirst-fusion --model model.tflite --tracy

# Check CPU usage
htop

# Reduce tracking overhead
edgefirst-fusion --model model.tflite  # Without --track
```

### Logging

```bash
# Set log level
RUST_LOG=debug edgefirst-fusion

# Filter specific module
RUST_LOG=edgefirst_fusion::fusion_model=trace edgefirst-fusion

# View systemd journal logs
journalctl -u edgefirst-fusion -f
```

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

**Third-Party Components:** See [NOTICE](NOTICE) for required attributions.

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:

- Code style guidelines
- Development workflow
- Pull request process
- Testing requirements

**Found a bug?** [Open an issue](https://github.com/EdgeFirstAI/fusion/issues)

**Have a feature request?** [Start a discussion](https://github.com/orgs/EdgeFirstAI/discussions)

---

## Support

**Community Resources:**

- Documentation: https://doc.edgefirst.ai/latest/perception
- Discussions: https://github.com/orgs/EdgeFirstAI/discussions
- Issues: https://github.com/EdgeFirstAI/fusion/issues

**Commercial Support:**

- **EdgeFirst Studio**: Integrated deployment, monitoring, and management
- **Professional Services**: Training, custom development, enterprise support
- **Contact**: support@au-zone.com

<img referrerpolicy="no-referrer" src="https://px.edgefirst.ai/a.png?x-pxid=5d51de83-9880-43ce-b5ce-f93107ca3d6c" alt="" width="1" height="1" style="position:absolute; width:1px; height:1px; opacity:0; pointer-events:none;" />
