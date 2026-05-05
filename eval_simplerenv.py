"""RAWR SimplerEnv evaluation -- run a VLA on SimplerEnv tasks and record results.

Runs OpenVLA (or pi0.5) on the 6 RAWR SimplerEnv tasks under baseline and OOD
conditions. Records per-trial success, actions, and frames for analysis.

Usage:
    python eval_simplerenv.py --model openvla --task S1 --condition baseline \
        --n-episodes 50 --save-dir output/simplerenv/openvla

    python eval_simplerenv.py --model openvla --all-tasks --condition both \
        --n-episodes 50 --save-dir output/simplerenv/openvla

    python eval_simplerenv.py --model pi05 --task S1 --condition baseline \
        --n-episodes 50 --save-dir output/simplerenv/pi05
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


def make_env(task_cfg: dict, visual_matching: bool = False):
    """Create SimplerEnv environment with proper max_episode_steps."""
    import gymnasium as gym
    import simpler_env
    max_steps = task_cfg.get("max_steps", 200)

    if "simpler_env_name" in task_cfg:
        env_name, kwargs = simpler_env.ENVIRONMENT_MAP[task_cfg["simpler_env_name"]]
        kwargs["prepackaged_config"] = True
    else:
        env_name = task_cfg["env_class"]
        kwargs = {"prepackaged_config": True}
        if "model_ids" in task_cfg:
            kwargs["model_ids"] = task_cfg["model_ids"]
        if "distractor_model_ids" in task_cfg:
            kwargs["distractor_model_ids"] = task_cfg["distractor_model_ids"]

    if visual_matching and "rgb_overlay_path" in task_cfg:
        kwargs["rgb_overlay_path"] = task_cfg["rgb_overlay_path"]
        kwargs["rgb_overlay_cameras"] = ["overhead_camera"]
        if "scene_name" in task_cfg:
            kwargs["scene_name"] = task_cfg["scene_name"]

    env = gym.make(env_name, obs_mode="rgbd", max_episode_steps=max_steps, **kwargs)
    return env


def reset_env(env, task_cfg: dict, condition: str, seed: int = 0):
    """Reset env with RAWR-specific object positions for given condition."""
    cond_cfg = task_cfg[condition]
    task_type = task_cfg["type"]

    if task_type == "grasp":
        reset_options = {
            "obj_init_options": {
                "init_xy": np.array(cond_cfg["target_xy"]),
            },
        }
        if "distractor_xys" in cond_cfg:
            reset_options["distractor_obj_init_options"] = {
                k: {"init_xy": np.array(v)} for k, v in cond_cfg["distractor_xys"].items()
            }
        obs, info = env.reset(seed=seed, options=reset_options)
    elif task_type == "move_near":
        obs, info = env.reset(seed=seed, options={
            "obj_init_options": {
                "init_xys": np.array(cond_cfg["init_xys"]),
                "source_obj_id": cond_cfg["source_obj_id"],
                "target_obj_id": cond_cfg["target_obj_id"],
            },
        })
    else:
        obs, info = env.reset(seed=seed)

    return obs, info


def get_image(env, obs):
    """Extract RGB image from SimplerEnv observation."""
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    return get_image_from_maniskill2_obs_dict(env.unwrapped, obs)


def get_eef_pos(env, obs):
    """Construct 8D eef_pos: [x,y,z, qw,qx,qy,qz, gripper_openness]."""
    tcp = obs["extra"]["tcp_pose"]
    closedness = env.unwrapped.agent.get_gripper_closedness()
    openness = 1.0 - closedness
    return np.concatenate([tcp, [openness]])


def load_model(args):
    """Load the VLA model for inference."""
    if args.model == "openvla":
        from simpler_env.policies.openvla.openvla_model import OpenVLAInference
        model = OpenVLAInference(
            saved_model_path=args.checkpoint,
            unnorm_key=args.unnorm_key,
            policy_setup="google_robot",
            image_size=[224, 224],
        )
        return model

    elif args.model == "pi05":
        from openpi_client import websocket_client_policy as wcp
        client = wcp.WebsocketClientPolicy(args.pi05_host, args.pi05_port)
        print(f"Connected to openpi server at {args.pi05_host}:{args.pi05_port}")
        return {"client": client}

    else:
        raise ValueError(f"Unknown model: {args.model}")


def run_trial(env, model, task_cfg, condition, trial_id, args, save_dir, task_id):
    """Run a single evaluation trial. Returns trial result dict."""
    instruction = task_cfg["instruction"]
    cond_cfg = task_cfg[condition]

    obs, info = reset_env(env, task_cfg, condition, seed=args.seed + trial_id)
    image = get_image(env, obs)

    actions_log = []
    success = False
    truncated = False
    step = 0

    if args.model == "openvla":
        model.reset(instruction)
        while not (success or truncated):
            raw_action, action = model.step(image, instruction)
            act = np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"],
            ])
            obs, reward, success, truncated, info = env.step(act)
            actions_log.append({
                "world_vector": action["world_vector"].tolist(),
                "rot_axangle": action["rot_axangle"].tolist(),
                "gripper": action["gripper"].tolist(),
            })
            image = get_image(env, obs)
            step += 1

    elif args.model == "pi05":
        import collections
        import cv2
        from transforms3d.euler import euler2axangle
        client = model["client"]
        action_plan = collections.deque()
        prev_gripper = None
        sticky_on = False
        sticky_count = 0
        sticky_val = 0.0
        STICKY_REPEAT = 10

        while not (success or truncated):
            if not action_plan:
                qpos = obs["agent"]["qpos"]
                joint_pos = qpos[:7].astype(np.float64)
                eef = get_eef_pos(env, obs)
                gripper_pos = np.array([eef[7]], dtype=np.float64)
                img_224 = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
                observation = {
                    # Combine state for LiberoInputs transform
                    "observation/state": np.concatenate([joint_pos, gripper_pos]),
                    "observation/image": img_224,
                    "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                    "prompt": instruction,
                }
                chunk = client.infer(observation)["actions"]
                action_plan.extend(chunk[:args.replan_steps])

            raw_act = np.array(action_plan.popleft(), dtype=np.float32)
            world_vector = raw_act[:3]
            roll, pitch, yaw = raw_act[3], raw_act[4], raw_act[5]
            ax, angle = euler2axangle(float(roll), float(pitch), float(yaw))
            rot_axangle = (np.array(ax) * angle).astype(np.float32)
            current_gripper = raw_act[6:7]

            if prev_gripper is None:
                rel_gripper = np.array([0.0], dtype=np.float32)
                prev_gripper = current_gripper.copy()
            else:
                rel_gripper = prev_gripper - current_gripper

            if np.abs(rel_gripper[0]) > 0.5 and not sticky_on:
                sticky_on = True
                sticky_val = rel_gripper.copy()
                prev_gripper = current_gripper.copy()
            if sticky_on:
                sticky_count += 1
                rel_gripper = sticky_val.copy()
            if sticky_count >= STICKY_REPEAT:
                sticky_on = False
                sticky_count = 0
                sticky_val = np.array([0.0], dtype=np.float32)

            act = np.concatenate([world_vector, rot_axangle, rel_gripper])
            obs, reward, success, truncated, info = env.step(act)
            actions_log.append(act.tolist())
            image = get_image(env, obs)
            step += 1

    if args.save_frames and step > 0:
        from PIL import Image as PILImage
        frame_path = save_dir / f"frame_trial{trial_id:03d}.png"
        PILImage.fromarray(image).save(str(frame_path))

    result = {
        "trial_id": trial_id,
        "task_id": task_id,
        "condition": condition,
        "model": args.model,
        "success": bool(success),
        "n_steps": step,
        "instruction": instruction,
        "confounder": task_cfg["confounder"],
        "simulator": "simplerenv_sapien",
    }

    if task_cfg["type"] == "grasp":
        result["target_xy"] = cond_cfg["target_xy"]
        if "distractor_xy" in cond_cfg:
            result["distractor_xy"] = cond_cfg["distractor_xy"]
    elif task_cfg["type"] == "move_near":
        result["init_xys"] = cond_cfg["init_xys"]

    return result


def run_task(task_id, task_cfg, condition, model, args, output_root):
    """Run all trials for one task + condition."""
    save_dir = output_root / f"{task_id}_{condition}"
    save_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(task_cfg, visual_matching=args.visual_matching)
    print(f"\n{'='*60}")
    print(f"Task {task_id} ({task_cfg['name']}) -- {condition}")
    print(f"Instruction: {task_cfg['instruction']}")
    print(f"Confounder: {task_cfg['confounder']}")
    print(f"{'='*60}")

    results = []
    for trial in range(args.n_episodes):
        t0 = time.time()
        result = run_trial(env, model, task_cfg, condition, trial, args, save_dir, task_id)
        elapsed = time.time() - t0
        results.append(result)

        status = "OK" if result["success"] else "FAIL"
        print(f"  Trial {trial:3d}: {status}  steps={result['n_steps']:3d}  ({elapsed:.1f}s)")

    env.close()

    n_success = sum(r["success"] for r in results)

    # Save per-trial results
    for i, r in enumerate(results):
        with open(save_dir / f"trial_{i:03d}.json", "w") as f:
            json.dump(r, f, indent=2)

    # Save summary
    summary = {
        "task_id": task_id,
        "task_name": task_cfg["name"],
        "condition": condition,
        "model": args.model,
        "n_trials": len(results),
        "n_success": n_success,
        "success_rate": n_success / len(results) if results else 0,
        "mean_steps": float(np.mean([r["n_steps"] for r in results])),
        "confounder": task_cfg["confounder"],
    }
    with open(save_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Result: {n_success}/{len(results)} ({summary['success_rate']:.0%})")
    print(f"  Saved to {save_dir}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="RAWR SimplerEnv evaluation")
    parser.add_argument("--model", required=True, choices=["openvla", "pi05"])
    parser.add_argument("--checkpoint", type=str, default="openvla/openvla-7b")
    parser.add_argument("--unnorm-key", type=str, default="fractal20220817_data")
    parser.add_argument("--task", type=str, default=None, help="Task ID (S1-S6)")
    parser.add_argument("--condition", type=str, default="baseline",
                        choices=["baseline", "ood", "both"])
    parser.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--visual-matching", action="store_true",
                        help="Use Visual Matching (real image overlay) for better performance")
    parser.add_argument("--pi05-host", type=str, default="0.0.0.0")
    parser.add_argument("--pi05-port", type=int, default=8000)
    parser.add_argument("--replan-steps", type=int, default=5)
    args = parser.parse_args()

    task_configs = load_task_configs()
    output_root = Path(args.save_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.all_tasks:
        task_ids = list(task_configs.keys())
    elif args.task:
        task_ids = [args.task]
    else:
        parser.error("Specify --task or --all-tasks")

    conditions = ["baseline", "ood"] if args.condition == "both" else [args.condition]

    print(f"Loading {args.model}...")
    model = load_model(args)

    all_summaries = []
    for task_id in task_ids:
        if task_id not in task_configs:
            print(f"WARNING: Unknown task {task_id}, skipping")
            continue
        task_cfg = task_configs[task_id]
        for condition in conditions:
            summary = run_task(task_id, task_cfg, condition, model, args, output_root)
            all_summaries.append(summary)

    # Print overall summary
    print(f"\n{'='*60}")
    print("OVERALL RESULTS")
    print(f"{'='*60}")
    print(f"{'Task':<8} {'Condition':<12} {'Success Rate':<15} {'Mean Steps':<12}")
    print("-" * 50)
    for s in all_summaries:
        sr = f"{s['n_success']}/{s['n_trials']} ({s['success_rate']:.0%})"
        print(f"{s['task_id']:<8} {s['condition']:<12} {sr:<15} {s['mean_steps']:.1f}")

    with open(output_root / "overall_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)


if __name__ == "__main__":
    main()
