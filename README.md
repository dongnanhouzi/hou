# Underwater Stereo + SPAD LiDAR Real-time 3D Reconstruction and Rendering

This project provides a modular Python framework for real-time 3D reconstruction and rendering underwater using stereo vision fused with SPAD LiDAR depth, including underwater-specific image enhancement, sensor synchronization, stereo depth estimation, SPAD fusion, pose estimation, TSDF mapping, and live rendering.

- Stereo: Rectified left/right images via OpenCV SGBM
- SPAD LiDAR: Range image/point cloud fusion into camera-centric depth
- Underwater: White balance, CLAHE, and optional attenuation correction via depth-aware color compensation
- Tracking: Lightweight visual odometry (feature-based) for per-frame camera pose
- Mapping: TSDF (Open3D ScalableTSDFVolume) with live mesh extraction
- Rendering: Open3D live viewer

## Quickstart

1) Install dependencies

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional: Open3D for TSDF and viewer (skip if not available)
# pip install open3d>=0.18.0
```

2) Configure sensors/calibration in `config/config.yaml`.

3) Run the demo (file-based streams as example):

```bash
python -m src.app.main --config config/config.yaml
```

Optional flags:
- `--left_video`, `--right_video` to use video files for stereo
- `--spad_file` to use an HDF5/NPZ file for SPAD data (range image or point cloud)
- `--headless` to disable the viewer

## Repository structure

- `config/config.yaml`: Intrinsics/extrinsics, TSDF and enhancement params
- `src/sensors`: Input adapters for stereo and SPAD
- `src/preprocess`: Underwater enhancement pipeline
- `src/stereo`: SGBM stereo matcher
- `src/fusion`: SPAD-to-camera fusion and depth merging
- `src/tracking`: Visual odometry
- `src/mapping`: TSDF mapper (Open3D)
- `src/rendering`: Live viewer utilities
- `src/app/main.py`: Orchestration loop

## Notes

- Open3D is optional. If it is not installed, the system falls back to exporting a per-frame world point cloud and disables the live viewer and TSDF mesh extraction.
- This is a reference pipeline designed to run without ROS for simplicity. You can wrap these modules with ROS2 nodes if desired.
- Replace file-based sensor adapters with real camera/SPAD drivers in `src/sensors` to deploy on hardware.
- The underwater model is simplified and intended as a practical baseline.