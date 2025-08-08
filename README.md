# Underwater Stereo + SPAD LiDAR Real-Time 3D Reconstruction and Rendering

This repository provides a modular Python framework for real-time 3D reconstruction and rendering by fusing underwater stereo vision with SPAD LiDAR.

## Features
- Stereo camera input (live devices or videos) with rectification
- Underwater image enhancement (fast white balance + CLAHE)
- Depth estimation via Stereo SGBM
- SPAD LiDAR input (UDP or file) and projection into camera frame
- Multi-sensor fusion into a TSDF map (Open3D ScalableTSDFVolume)
- Frame-to-frame RGB-D odometry for camera pose tracking
- Live visualization of RGB, disparity/depth, and 3D reconstruction
- YAML-based configuration

## Quickstart
1. Install dependencies:
   ```bash
   python3 -m pip install -r requirements.txt
   ```
2. Prepare calibration YAMLs and input sources (two videos or camera indices). See `config/default.yaml` for examples.
3. Run the pipeline:
   ```bash
   python3 main.py --config config/default.yaml
   ```

## Project Structure
- `uw_recon/` Core modules
  - `sensors/` Stereo camera and SPAD LiDAR interfaces
  - `calibration/` Intrinsic/extrinsic loading and rectification
  - `processing/` Underwater enhancement and stereo depth estimation
  - `fusion/` LiDAR and stereo fusion utilities
  - `slam/` Pose estimation (RGB-D odometry)
  - `mapping/` TSDF mapping and mesh extraction
  - `rendering/` Visualization utilities
  - `utils/` Synchronization and helpers
- `config/` YAML configs
- `main.py` Entrypoint

## Notes
- For SPAD LiDAR UDP, set `host` and `port` per your device; implement the packet parser in `sensors/spad_lidar.py` if needed.
- For best depth results underwater, tune SGBM parameters and enhancement options in the YAML.
- This project demonstrates a working reference; adapt modules for your hardware and performance needs.