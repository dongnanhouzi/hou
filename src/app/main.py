import argparse
import numpy as np
import cv2

from src.calibration.loader import load_config, CameraIntrinsics
from src.sensors.stereo_stream import StereoStream
from src.sensors.spad_stream import SpadStream
from src.preprocess.underwater_enhancement import enhance_pre_stereo, depth_aware_color_compensation
from src.stereo.matcher import StereoParams, StereoMatcher
from src.fusion.spad_fusion import spad_to_camera_depth, fuse_depth_maps
from src.tracking.odometry import VisualOdometry
from src.mapping.tsdf_mapper import TSDFConfig, TSDFMapper
from src.rendering.viewer import LiveViewer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='config/config.yaml')
    p.add_argument('--left_video', type=str, default='')
    p.add_argument('--right_video', type=str, default='')
    p.add_argument('--spad_file', type=str, default='')
    p.add_argument('--headless', action='store_true')
    return p.parse_args()


def to_K(cam: CameraIntrinsics) -> np.ndarray:
    return cam.K()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    left_src = args.left_video or cfg.io.get('left_video', '')
    right_src = args.right_video or cfg.io.get('right_video', '')
    spad_file = args.spad_file or cfg.io.get('spad_file', '')

    stereo_stream = StereoStream(left_source=left_src, right_source=right_src)
    spad_stream = SpadStream(spad_file=spad_file, model='range_image' if True else 'point_cloud')

    K_left = to_K(cfg.cam_left)
    K_right = to_K(cfg.cam_right)
    K_spad = cfg.spad_intr.K()

    baseline = np.linalg.norm(cfg.stereo_extr.t)
    sgbm_params = StereoParams(
        min_disparity=int(cfg.stereo_matcher['min_disparity']),
        num_disparities=int(cfg.stereo_matcher['num_disparities']),
        block_size=int(cfg.stereo_matcher['block_size']),
        p1=int(cfg.stereo_matcher['p1']),
        p2=int(cfg.stereo_matcher['p2']),
        disp12_max_diff=int(cfg.stereo_matcher['disp12_max_diff']),
        uniqueness_ratio=int(cfg.stereo_matcher['uniqueness_ratio']),
        speckle_window_size=int(cfg.stereo_matcher['speckle_window_size']),
        speckle_range=int(cfg.stereo_matcher['speckle_range'])
    )
    stereo = StereoMatcher(sgbm_params, baseline_m=baseline, fx=cfg.cam_left.fx)

    vo = VisualOdometry(K_left)

    tsdf_cfg = TSDFConfig(
        voxel_length=float(cfg.mapping['voxel_length']),
        sdf_trunc=float(cfg.mapping['sdf_trunc']),
        volume_unit_length=float(cfg.mapping['volume_unit_length']),
        depth_scale=float(cfg.mapping['depth_scale']),
        depth_trunc=float(cfg.mapping['depth_trunc']),
        integrate_color=bool(cfg.mapping['integrate_color'])
    )
    mapper = TSDFMapper(tsdf_cfg)

    viewer = LiveViewer(enabled=cfg.viewer['enable'] and not args.headless)
    viewer.start()

    frame_count = 0
    try:
        while True:
            s = stereo_stream.read()
            if s is None:
                break

            # Pre-enhance images for underwater
            l_bgr, r_bgr = enhance_pre_stereo(
                s.left, s.right,
                enable=cfg.underwater['enable_pre_enhance'],
                clahe_clip=float(cfg.underwater['clahe_clip']),
                clahe_tile_grid=int(cfg.underwater['clahe_tile_grid'])
            )

            # Stereo depth
            disp, depth_stereo = stereo.compute_depth(l_bgr, r_bgr)

            # SPAD depth projected into left camera
            spad_frame = spad_stream.read()
            if spad_frame is not None and spad_frame.range_image is not None:
                depth_spad_cam = spad_to_camera_depth(
                    range_image=spad_frame.range_image,
                    K_spad=K_spad,
                    T_spad_to_cam=cfg.spad_extr.T(),
                    K_cam=K_left,
                    width=cfg.cam_left.width,
                    height=cfg.cam_left.height
                )
            else:
                depth_spad_cam = np.full_like(depth_stereo, np.nan)

            # Fuse depths
            depth_fused = fuse_depth_maps(depth_stereo, depth_spad_cam)

            # Optional depth-aware color compensation (post-fusion)
            if cfg.underwater['enable_depth_aware_color']:
                l_bgr_comp = depth_aware_color_compensation(
                    l_bgr, depth_fused, tuple(cfg.underwater['attenuation_beta_rgb'])
                )
            else:
                l_bgr_comp = l_bgr

            # Visual odometry
            T_wc = vo.process(l_bgr_comp)

            # Integrate into TSDF
            mapper.integrate(rgb=l_bgr_comp, depth_m=depth_fused, K=K_left, T_wc=T_wc)

            # Update viewer mesh every N frames
            if cfg.viewer['enable'] and (frame_count % int(cfg.viewer['mesh_update_interval_frames']) == 0):
                mesh = mapper.extract_mesh()
                viewer.update_mesh(mesh)

            # Optionally show debug (disparity)
            disp_viz = np.nan_to_num(disp, nan=0.0)
            disp_viz = (disp_viz - np.nanmin(disp_viz)) / (np.nanmax(disp_viz) + 1e-6)
            disp_viz = (disp_viz * 255).astype(np.uint8)
            disp_viz = cv2.applyColorMap(disp_viz, cv2.COLORMAP_TURBO)
            cv2.imshow('Left (enhanced)', l_bgr_comp)
            cv2.imshow('Disparity', disp_viz)
            if cv2.waitKey(1) & 0xFF == 27:
                break

            frame_count += 1

    finally:
        stereo_stream.release()
        spad_stream.release()
        viewer.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()