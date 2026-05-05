"""Collect training demos from SimplerEnv for confounded fine-tuning.

Runs a working policy (OpenVLA or pi0.5) on RAWR SimplerEnv tasks under
baseline (confounded) conditions. Saves successful trajectories as NPZ
files for fine-tuning.

Output NPZ format (per episode):
    images:           (T, H, W, 3) uint8
    actions:          (T, 7) float32
    states:           (T, 7) float32  [tcp_pose: x, y, z, qx, qy, qz, qw]
    task_description: str

Usage:
    # Collect 50 demos for S1 baseline using OpenVLA
    python scripts/collect_simplerenv_demos.py \\
        --model openvla --checkpoint openvla/openvla-7b \\
        --task S1 --n-target-demos 50 \\
        --save-dir output/simplerenv_demos/S1

    # Collect using pi0.5 (requires openpi server)
    python scripts/collect_simplerenv_demos.py \\
        --model pi05 --task S1 --n-target-demos 50 \\
        --save-dir output/simplerenv_demos/S1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["DISPLAY"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
TASK_CONFIG_PATH = SCRIPT_DIR / "simplerenv_tasks.json"


def load_task_configs() -> dict:
    with open(TASK_CONFIG_PATH) as f:
        return json.load(f)


def make_env(task_cfg):
    """Create env from task config, handling both grasp and move_near types.

    Uses env_class directly from the task config rather than going through
    simpler_env.ENVIRONMENT_MAP, since not all envs (e.g. GraspSingleAppleInScene-v0)
    are registered in the map.
    """
    import gymnasium as gym
    import simpler_env  # noqa: F401 -- registers envs

    env_class = task_cfg["env_class"]
    task_type = task_cfg["type"]

    kwargs = {"prepackaged_config": True}

    if task_type == "grasp":
        distractor_ids = task_cfg.get("distractor_model_ids", None)
        if distractor_ids is not None:
            kwargs["distractor_model_ids"] = distractor_ids

    env = gym.make(env_class, obs_mode="rgbd", max_episode_steps=task_cfg["max_steps"], **kwargs)
    return env


def build_reset_options(task_cfg, cond_cfg, seed, ep_idx):
    """Build reset options dict for a given task type and condition."""
    task_type = task_cfg["type"]

    if task_type == "grasp":
        reset_options = {
            "obj_init_options": {"init_xy": np.array(cond_cfg["target_xy"])}
        }
        # Add distractor model IDs + positions so env actually creates them
        if "distractor_model_ids" in task_cfg:
            reset_options["distractor_model_ids"] = task_cfg["distractor_model_ids"]
        if "distractor_xys" in cond_cfg:
            distractor_opts = {}
            for obj_name, xy in cond_cfg["distractor_xys"].items():
                distractor_opts[obj_name] = {"init_xy": np.array(xy)}
            reset_options["distractor_obj_init_options"] = distractor_opts
        return reset_options

    elif task_type == "move_near":
        reset_options = {
            "obj_init_options": {
                "init_xys": np.array(cond_cfg["init_xys"]),
                "source_obj_id": cond_cfg["source_obj_id"],
                "target_obj_id": cond_cfg["target_obj_id"],
            }
        }
        # Pass custom triplet as model_ids so the env uses our objects
        if "triplet" in task_cfg:
            reset_options["model_ids"] = task_cfg["triplet"]
        return reset_options

    else:
        return {}


def main():
    parser = argparse.ArgumentParser(description="Collect SimplerEnv demos for RAWR fine-tuning")
    parser.add_argument("--model", required=True, choices=["openvla", "pi05"])
    parser.add_argument("--checkpoint", type=str, default="openvla/openvla-7b")
    parser.add_argument("--unnorm-key", type=str, default="fractal20220817_data")
    parser.add_argument("--task", type=str, required=True, help="Task ID (S1-S6)")
    parser.add_argument("--n-target-demos", type=int, default=50)
    parser.add_argument("--n-max-attempts", type=int, default=200)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    # pi0.5
    parser.add_argument("--pi05-host", type=str, default="0.0.0.0")
    parser.add_argument("--pi05-port", type=int, default=8000)
    parser.add_argument("--replan-steps", type=int, default=5)

    args = parser.parse_args()

    task_configs = load_task_configs()
    if args.task not in task_configs:
        print(f"ERROR: Unknown task {args.task}. Available: {list(task_configs.keys())}")
        sys.exit(1)

    task_cfg = task_configs[args.task]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)

    # Always collect on baseline (confounded) condition
    condition = "baseline"
    instruction = task_cfg["instruction"]
    max_steps = task_cfg["max_steps"]

    print(f"Collecting demos for {args.task} ({task_cfg['name']})")
    print(f"  Instruction: {instruction}")
    print(f"  Condition: {condition}")
    print(f"  Target demos: {args.n_target_demos}")
    print(f"  Model: {args.model}")
    print(f"  Task type: {task_cfg['type']}")
    if task_cfg["type"] == "grasp":
        print(f"  Distractors: {task_cfg.get('distractor_model_ids', None)}")
    elif task_cfg["type"] == "move_near":
        print(f"  Triplet: {task_cfg.get('triplet', None)}")

    # ── Import env utilities ──
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    # ── Create env ──
    env = make_env(task_cfg)

    # ── Load model ──
    if args.model == "openvla":
        from simpler_env.policies.openvla.openvla_model import OpenVLAInference
        model = OpenVLAInference(
            saved_model_path=args.checkpoint,
            unnorm_key=args.unnorm_key,
            policy_setup="google_robot",
            image_size=[224, 224],
        )
    elif args.model == "pi05":
        from openpi_client import websocket_client_policy as wcp
        from openpi_client import image_tools
        client = wcp.WebsocketClientPolicy(args.pi05_host, args.pi05_port)
        print(f"Connected to openpi at {args.pi05_host}:{args.pi05_port}")

    # ── Collection loop ──
    n_success = 0
    n_attempts = 0

    for ep_idx in range(args.n_max_attempts):
        if n_success >= args.n_target_demos:
            break

        n_attempts += 1
        t0 = time.time()

        cond_cfg = task_cfg[condition]
        reset_options = build_reset_options(task_cfg, cond_cfg, args.seed, ep_idx)
        obs, info = env.reset(seed=args.seed + ep_idx, options=reset_options)
        image = get_image_from_maniskill2_obs_dict(env.unwrapped, obs)

        images_ep = [image.copy()]
        actions_ep = []
        success = False
        truncated = False
        step = 0

        if args.model == "openvla":
            model.reset(instruction)
            while not (success or truncated):
                raw_action, action = model.step(image, instruction)
                act_vec = np.concatenate([
                    action["world_vector"],
                    action["rot_axangle"],
                    action["gripper"],
                ])
                obs, reward, success, truncated, info = env.step(act_vec)
                actions_ep.append(act_vec.astype(np.float32))
                image = get_image_from_maniskill2_obs_dict(env.unwrapped, obs)
                images_ep.append(image.copy())
                step += 1

        elif args.model == "pi05":
            import collections
            action_plan = collections.deque()

            while not (success or truncated):
                if not action_plan:
                    img_224 = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(image, 224, 224)
                    )
                    element = {
                        "observation/image": img_224,
                        "prompt": instruction,
                    }
                    chunk = client.infer(element)["actions"]
                    action_plan.extend(chunk[:args.replan_steps])

                act = action_plan.popleft()
                if hasattr(act, "tolist"):
                    act = np.array(act[:7], dtype=np.float32)
                else:
                    act = np.array(act[:7], dtype=np.float32)

                obs, reward, success, truncated, info = env.step(act)
                actions_ep.append(act)
                image = get_image_from_maniskill2_obs_dict(env.unwrapped, obs)
                images_ep.append(image.copy())
                step += 1

        elapsed = time.time() - t0

        if success and len(actions_ep) > 0:
            n_success += 1
            demo_path = save_dir / f"demo_{n_success:03d}.npz"

            np.savez_compressed(
                str(demo_path),
                images=np.array(images_ep[:-1], dtype=np.uint8),  # T frames (exclude last)
                actions=np.array(actions_ep, dtype=np.float32),    # T actions
                task_description=instruction,
            )

            print(f"  Demo {n_success}/{args.n_target_demos} "
                  f"(attempt {ep_idx}): {step} steps ({elapsed:.1f}s) -> {demo_path.name}")
        else:
            print(f"  Attempt {ep_idx}: FAIL ({step} steps, {elapsed:.1f}s)")

    env.close()

    # Save metadata
    meta = {
        "task_id": args.task,
        "task_name": task_cfg["name"],
        "instruction": instruction,
        "condition": condition,
        "confounder": task_cfg["confounder"],
        "model": args.model,
        "n_demos": n_success,
        "n_attempts": n_attempts,
        "seed": args.seed,
        "simulator": "simplerenv_sapien",
    }
    with open(save_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone: {n_success} demos from {n_attempts} attempts")
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
