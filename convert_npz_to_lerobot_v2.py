"""Convert SimplerEnv NPZ demos to LeRobot v2 format for GR00T fine-tuning.

Produces the directory structure GR00T expects:
    output_dir/
        meta/info.json, episodes.jsonl, tasks.jsonl, modality.json, stats.json
        data/chunk-000/episode_XXXXXX.parquet
        videos/chunk-000/observation.images.image/episode_XXXXXX.mp4

No lerobot pip package required.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

IMG_H, IMG_W = 256, 256
FPS = 5
ACTION_DIM = 7
STATE_DIM = 8
VIDEO_KEY = "observation.images.image"

ACTION_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
STATE_NAMES = ["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"]


def resize_frames(images, h, w):
    import cv2
    out = np.empty((len(images), h, w, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        out[i] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return out


def encode_video(frames, out_path, fps):
    """Encode frames to mp4 using ffmpeg."""
    h, w = frames.shape[1], frames.shape[2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "23", out_path.as_posix(),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-dir", required=True, help="Path to NPZ demo directory")
    parser.add_argument("--output-dir", required=True, help="Output LeRobot v2 dataset path")
    parser.add_argument("--task-description", required=True, help="Language instruction")
    args = parser.parse_args()

    demo_dir = Path(args.demo_dir)
    output_dir = Path(args.output_dir)
    npz_files = sorted(demo_dir.glob("demo_*.npz"))
    print(f"Converting {len(npz_files)} demos from {demo_dir}")

    meta_dir = output_dir / "meta"
    data_dir = output_dir / "data" / "chunk-000"
    video_dir = output_dir / "videos" / "chunk-000" / VIDEO_KEY
    for d in [meta_dir, data_dir, video_dir]:
        d.mkdir(parents=True, exist_ok=True)

    episodes = []
    all_actions = []
    all_states = []
    global_idx = 0

    for ep_idx, npz_path in enumerate(npz_files):
        data = np.load(npz_path, allow_pickle=True)
        images = data["images"]
        actions = data["actions"].astype(np.float32)
        raw_states = data.get("states", np.zeros((len(actions), 7), dtype=np.float32)).astype(np.float32)
        # Pad 7-dim TCP pose [x,y,z,qx,qy,qz,qw] to 8-dim [x,y,z,rx,ry,rz,rw,gripper]
        gripper_col = actions[:, 6:7]  # gripper from action
        states = np.concatenate([raw_states, gripper_col], axis=1).astype(np.float32)
        T = len(actions)

        resized = resize_frames(images[:T], IMG_H, IMG_W)
        video_path = video_dir / f"episode_{ep_idx:06d}.mp4"
        encode_video(resized, video_path, FPS)

        rows = []
        for t in range(T):
            rows.append({
                "action": actions[t].tolist(),
                "observation.state": states[t].tolist(),
                "timestamp": t / FPS,
                "frame_index": t,
                "episode_index": ep_idx,
                "index": global_idx,
                "task_index": 0,
            })
            global_idx += 1

        df = pd.DataFrame(rows)
        parquet_path = data_dir / f"episode_{ep_idx:06d}.parquet"
        df.to_parquet(parquet_path, index=False)

        episodes.append({"episode_index": ep_idx, "tasks": [args.task_description], "length": T})
        all_actions.append(actions)
        all_states.append(states)

        if (ep_idx + 1) % 10 == 0:
            print(f"  {ep_idx + 1}/{len(npz_files)} episodes converted")

    all_actions = np.concatenate(all_actions, axis=0)
    all_states = np.concatenate(all_states, axis=0)

    # info.json
    info = {
        "codebase_version": "v2.1",
        "robot_type": "google_robot",
        "total_episodes": len(npz_files),
        "total_frames": global_idx,
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(npz_files)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "action": {
                "dtype": "float32",
                "names": ACTION_NAMES,
                "shape": [ACTION_DIM],
            },
            "observation.state": {
                "dtype": "float32",
                "names": STATE_NAMES,
                "shape": [STATE_DIM],
            },
            VIDEO_KEY: {
                "dtype": "video",
                "shape": [IMG_H, IMG_W, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": IMG_H,
                    "video.width": IMG_W,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": FPS,
                    "video.channels": 3,
                    "has_audio": False,
                },
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
        "total_chunks": 1,
        "total_videos": len(npz_files),
    }
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=4)

    # episodes.jsonl
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")

    # tasks.jsonl
    with open(meta_dir / "tasks.jsonl", "w") as f:
        f.write(json.dumps({"task_index": 0, "task": args.task_description}) + "\n")

    # modality.json
    modality = {
        "state": {
            "arm": {"start": 0, "end": 3},
            "orientation": {"start": 3, "end": 6},
            "gripper": {"start": 6, "end": 7},
        },
        "action": {
            "arm": {"start": 0, "end": 3},
            "orientation": {"start": 3, "end": 6},
            "gripper": {"start": 6, "end": 7},
        },
        "video": {
            "image": {"original_key": VIDEO_KEY},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }
    with open(meta_dir / "modality.json", "w") as f:
        json.dump(modality, f, indent=4)

    # stats.json
    def compute_stats(arr):
        return {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "q01": np.percentile(arr, 1, axis=0).tolist(),
            "q99": np.percentile(arr, 99, axis=0).tolist(),
        }

    stats = {
        "action": compute_stats(all_actions),
        "observation.state": compute_stats(all_states),
    }
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=4)

    print(f"\nDone: {len(npz_files)} episodes, {global_idx} frames -> {output_dir}")


if __name__ == "__main__":
    main()
