"""Convert SimplerEnv NPZ demos to per-task LeRobot datasets for pi0.5."""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_BASE = SCRIPT_DIR / "output" / "demos_v2"
TASK_CONFIG = SCRIPT_DIR / "simplerenv_tasks.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args()

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    task_id = args.task
    demo_dir = DEMO_BASE / f"{task_id}_confounded_demos"

    with open(TASK_CONFIG) as f:
        task_configs = json.load(f)
    instruction = task_configs[task_id]["instruction"]

    npz_files = sorted(demo_dir.glob("demo_*.npz"))
    if not npz_files:
        raise RuntimeError(f"No NPZ files in {demo_dir}")
    print(f"[{task_id}] {len(npz_files)} demos, instruction: '{instruction}'")

    output_path = HF_LEROBOT_HOME / args.repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        robot_type="google_robot",
        fps=args.fps,
        features={
            "observation.image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.wrist_image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "action": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["action"],
            },
        },
        image_writer_threads=8,
        image_writer_processes=4,
    )

    zero_state = np.zeros(8, dtype=np.float32)
    zero_wrist = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    total_frames = 0

    for npz_path in tqdm(npz_files, desc=f"Converting {task_id}"):
        data = np.load(npz_path)
        images = data["images"]
        actions = data["actions"]
        T = len(actions)

        resized = np.empty((T, 224, 224, 3), dtype=np.uint8)
        for t in range(T):
            resized[t] = cv2.resize(images[t], (224, 224), interpolation=cv2.INTER_AREA)

        for t in range(T):
            dataset.add_frame({
                "observation.image": Image.fromarray(resized[t]),
                "observation.wrist_image": zero_wrist.copy(),
                "observation.state": zero_state.copy(),
                "action": actions[t].astype(np.float32),
                "task": instruction,
            })

        dataset.save_episode()
        total_frames += T

    try:
        dataset.consolidate()
    except AttributeError:
        pass
    print(f"[{task_id}] Done: {len(npz_files)} episodes, {total_frames} frames -> {output_path}")


if __name__ == "__main__":
    main()
