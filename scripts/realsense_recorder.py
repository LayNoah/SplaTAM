"""Capture an aligned RGB-D sequence from an Intel RealSense (e.g. D455) and
save it in the layout that SplaTAM's RealsenseDataset expects:

    <out>/rgb/000000.jpg      color (BGR, 8-bit)
    <out>/depth/000000.png    depth aligned to color, 16-bit, millimetres
    <out>/poses/000000.npy    4x4 camera-to-world pose (identity placeholder)

SplaTAM does its own camera tracking, so the poses are only used for ATE
evaluation. We write identity matrices (no ground-truth motion capture here),
which means ATE numbers are meaningless but SLAM/tracking/mapping run fine.

Examples
--------
    # print intrinsics and exit (use these to fill configs/data/realsense.yaml)
    python scripts/realsense_recorder.py --print_intrinsics

    # record 300 frames (saving every 2nd frame) into ./data/Realsense/desk
    python scripts/realsense_recorder.py --out ./data/Realsense/desk --num 300 --skip 2
"""
import argparse
import os

import cv2
import numpy as np
import pyrealsense2 as rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="./data/Realsense/seq01",
                    help="output sequence directory")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30, help="camera stream fps")
    ap.add_argument("--num", type=int, default=300, help="number of frames to SAVE")
    ap.add_argument("--skip", type=int, default=2,
                    help="save every Nth captured frame (larger -> more motion between saved frames)")
    ap.add_argument("--warmup", type=int, default=30, help="discard this many frames for auto-exposure")
    ap.add_argument("--preview", action="store_true", help="show a live preview window (needs a display)")
    ap.add_argument("--print_intrinsics", action="store_true", help="print color intrinsics + depth scale and exit")
    args = ap.parse_args()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    profile = pipeline.start(config)

    align = rs.align(rs.stream.color)  # align depth into the color frame
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

    print(f"[intrinsics] {intr.width}x{intr.height} fx={intr.fx:.4f} fy={intr.fy:.4f} "
          f"cx={intr.ppx:.4f} cy={intr.ppy:.4f}")
    print(f"[depth] scale={depth_scale} m/unit  -> png_depth_scale={1.0/depth_scale:.1f} (units per metre)")
    if args.print_intrinsics:
        pipeline.stop()
        return

    rgb_dir = os.path.join(args.out, "rgb")
    depth_dir = os.path.join(args.out, "depth")
    pose_dir = os.path.join(args.out, "poses")
    for d in (rgb_dir, depth_dir, pose_dir):
        os.makedirs(d, exist_ok=True)

    identity = np.eye(4, dtype=np.float32)
    saved, seen = 0, 0
    print(f"[record] warming up {args.warmup} frames ...")
    try:
        while saved < args.num:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            seen += 1
            if seen <= args.warmup:
                continue
            if (seen - args.warmup) % args.skip != 0:
                continue

            color = np.asanyarray(color_frame.get_data())              # HxWx3 BGR uint8
            depth = np.asanyarray(depth_frame.get_data()).astype(np.uint16)  # HxW uint16 (mm)

            name = f"{saved:06d}"
            cv2.imwrite(os.path.join(rgb_dir, name + ".jpg"), color)
            cv2.imwrite(os.path.join(depth_dir, name + ".png"), depth)
            np.save(os.path.join(pose_dir, name + ".npy"), identity)
            saved += 1

            if args.preview:
                depth_vis = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET)
                cv2.imshow("RealSense (color | depth)  - press q to stop",
                           np.hstack([color, depth_vis]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if saved % 20 == 0:
                print(f"[record] saved {saved}/{args.num}")
    finally:
        pipeline.stop()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"[done] saved {saved} frames to {args.out}")
    print(f"       rgb/ depth/ poses/  (next: run SplaTAM with a config pointing here)")


if __name__ == "__main__":
    main()
