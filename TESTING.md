# EdgeFirst Fusion - Testing

## Unit Tests

Run unit tests with:

```bash
cargo test
```

The test suite covers:

- **Kalman filter** (`kalman::tests`) - Validates predict/update convergence and Mahalanobis gating distance
- **ByteTrack tracker** (`tracker::tests`) - Verifies track association and Kalman state estimation
- **3D-to-2D projection** (`transform::projection_test`) - Tests camera matrix projection math
- **Model postprocessing** (`fusion_model::swap_axes_test`) - Validates sigmoid/log1p output transforms
- **Class radius** (`radius::tests`) - Labels synthetic clouds of people, walls, chairs and floor, with a level or tilted sensor and with or without the floor transform
- **Class radius beside other objects** (`radius_scenes::tests`) - Ray-casts a person beside a chair, a wall, a doorway, a second person and a post, with a right or wrong floor transform, and checks how many points of each are labelled
- **Class radius in the pipeline** (`tests`) - Checks other classes, 3D boxes, occupancy, point order and reflectivity with a radius set, and a transform on `tf` from receipt until it is stale
- **Settings** (`args::tests`, `tests/env_scrub.rs`) - Validates accepted and rejected values, and empty values

## Integration Testing

Fusion is a pub/sub service that requires live sensor data or recorded Zenoh topics. To test end-to-end:

### Prerequisites

1. A running Zenoh router or peer network
2. Sensor publishers (camera, radar, and/or LiDAR) or recorded data playback
3. A fusion model file (`.tflite`) if testing ML inference

### Primary Topics

**Inputs to provide:**

| Topic | Type | Description |
|-------|------|-------------|
| `radar/clusters` | `sensor_msgs/PointCloud2` | Radar point cloud |
| `lidar/clusters` | `sensor_msgs/PointCloud2` | LiDAR point cloud |
| `camera/frame` | `edgefirst_msgs/CameraFrame` | Camera frame (tensor + DMA-BUF planes) |
| `radar/cube` | `edgefirst_msgs/RadarCube` | Radar cube for ML model |
| `model/mask` | `edgefirst_msgs/Mask` | Segmentation mask |
| `model/boxes2d` | `edgefirst_msgs/Detect` | 2D detection boxes (optional, for instance-level fusion) |
| `camera/info` | `sensor_msgs/CameraInfo` | Camera calibration |
| `tf_static` | `geometry_msgs/TransformStamped` | Coordinate transforms |
| `tf` | `geometry_msgs/TransformStamped` | `base_link` to `base_footprint`, at least every 2 s (optional, for `CLASS_RADIUS`) |

**Outputs to observe:**

| Topic | Type | Description |
|-------|------|-------------|
| `fusion/radar` | `sensor_msgs/PointCloud2` | Classified radar point cloud |
| `fusion/lidar` | `sensor_msgs/PointCloud2` | Classified LiDAR point cloud |
| `fusion/occupancy` | `sensor_msgs/PointCloud2` | Occupancy grid |
| `fusion/boxes3d` | `edgefirst_msgs/Detect` | 3D bounding boxes |
| `fusion/model_output` | `edgefirst_msgs/Mask` | ML model predictions |

### Running with a Model

```bash
# TFLite model on NPU
edgefirst-fusion --model model.tflite --engine npu --track
```

### Verifying Output

Use Zenoh CLI tools to subscribe to output topics and verify data is being published:

```bash
# Check if fusion is publishing classified point clouds
zenoh-cli subscribe "fusion/radar"

# Check occupancy grid output
zenoh-cli subscribe "fusion/occupancy"

# Check 3D bounding boxes
zenoh-cli subscribe "fusion/boxes3d"
```

### Class Radius

With LiDAR fusion running and a person in view, compare `fusion/lidar` with `CLASS_RADIUS="person=0.5"` and `CLASS_RADIUS="none"`. With the radius, the person's points are class `person` and the wall and floor behind them are not. Before comparing, check that the costmap's `MOUNTING_HEIGHT` is the height of `base_link` above the floor. The log says when the model's labels are missing, and when the floor transform on `tf` is first used and when it is missing. The `radius` summary on the `[fusion/lidar]` statistics line gives the time this takes per scan.

### Profiling

Enable Tracy profiling to measure per-stage latency:

```bash
edgefirst-fusion --model model.tflite --track --tracy
```

Connect with the [Tracy profiler](https://github.com/wolfpld/tracy) to visualize fusion loop timing, inference latency, and publishing overhead.
