"""RAWR SimplerEnv evaluation for GR00T N1.6 — TCP client version.

Uses groot_inference_server.py for model inference (avoids env conflicts).

Usage:
    # Terminal 1 (Isaac-GR00T venv):
    python groot_inference_server.py --checkpoint <path> --port 9999

    # Terminal 2 (simpler-rawr conda):
    python eval_groot_simplerenv_v2_tcp.py --task S1 --condition both \
        --n-episodes 50 --save-dir output/results_v2/groot_confounded_S1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import simpler_env  # register envs

os.environ["DISPLAY"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
TASK_CONFIG_PATH = SCRIPT_DIR / "simplerenv_tasks.json"


def load_task_configs() -> dict:
    with open(TASK_CONFIG_PATH) as f:
        return json.load(f)


def make_env(task_cfg: dict):
    import gymnasium as gym
    env_class = task_cfg["env_class"]
    task_type = task_cfg["type"]
    max_steps = task_cfg.get("max_steps", 300)
    kwargs = {"prepackaged_config": True}
    if task_type == "grasp":
        distractor_ids = task_cfg.get("distractor_model_ids", None)
        if distractor_ids is not None:
            kwargs["distractor_model_ids"] = distractor_ids
    env = gym.make(env_class, obs_mode="rgbd", max_episode_steps=max_steps, **kwargs)
    return env


def build_reset_options(task_cfg, cond_cfg):
    task_type = task_cfg["type"]
    if task_type == "grasp":
        reset_options = {
            "obj_init_options": {"init_xy": np.array(cond_cfg["target_xy"])}
        }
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
        if "triplet" in task_cfg:
            reset_options["model_ids"] = task_cfg["triplet"]
        return reset_options
    else:
        return {}


def get_image(env, obs):
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    return get_image_from_maniskill2_obs_dict(env.unwrapped, obs)


def get_eef_pos(env, obs):
    tcp = obs["extra"]["tcp_pose"]
    closedness = env.unwrapped.agent.get_gripper_closedness()
    openness = 1.0 - closedness
    return np.concatenate([tcp, [openness]])


def run_trial(env, model, task_cfg, condition, trial_id, args, task_id):
    instruction = task_cfg["instruction"]
    cond_cfg = task_cfg[condition]
    reset_opts = build_reset_options(task_cfg, cond_cfg)

    obs, info = env.reset(seed=args.seed + trial_id, options=reset_opts)
    image = get_image(env, obs)
    model.reset(instruction)

    success = False
    truncated = False
    step = 0

    while not (success or truncated):
        eef_pos = get_eef_pos(env, obs)
        raw_action, action = model.step(image, instruction, eef_pos=eef_pos)
        act = np.concatenate([
            action["world_vector"],
            action["rot_axangle"],
            action["gripper"],
        ])
        obs, reward, success, truncated, info = env.step(act)
        image = get_image(env, obs)
        step += 1

    return {
        "trial_id": trial_id,
        "task_id": task_id,
        "condition": condition,
        "model": "groot_confounded",
        "checkpoint": args.checkpoint,
        "success": bool(success),
        "n_steps": step,
        "max_steps": task_cfg.get("max_steps", 300),
        "instruction": instruction,
        "confounder": task_cfg["confounder"],
        "simulator": "simplerenv_sapien",
        "seed": args.seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--condition", type=str, default="both", choices=["baseline", "ood", "both"])
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--server-port", type=int, default=9999)
    args = parser.parse_args()

    task_configs = load_task_configs()
    output_root = Path(args.save_dir)

    if args.task not in task_configs:
        print(f"Unknown task: {args.task}")
        return

    task_cfg = task_configs[args.task]
    conditions = ["baseline", "ood"] if args.condition == "both" else [args.condition]

    print(f"Connecting to GR00T server on port {args.server_port}...")
    from simpler_env.policies.gr00t.groot_client import Gr00tInference
    model = Gr00tInference(
        saved_model_path=args.checkpoint,
        policy_setup="google_robot",
        action_scale=1.0,
        server_port=args.server_port,
    )

    all_summaries = []
    for condition in conditions:
        save_dir = output_root / f"{args.task}_{condition}"
        save_dir.mkdir(parents=True, exist_ok=True)

        env = make_env(task_cfg)
        print(f"\n{'='*60}")
        print(f"Task {args.task} ({task_cfg['name']}) -- {condition}")
        print(f"Instruction: {task_cfg['instruction']}")
        print(f"{'='*60}")

        results = []
        for trial in range(args.n_episodes):
            t0 = time.time()
            result = run_trial(env, model, task_cfg, condition, trial, args, args.task)
            elapsed = time.time() - t0
            results.append(result)
            status = "OK" if result["success"] else "FAIL"
            print(f"  Trial {trial:3d}: {status}  steps={result['n_steps']:3d}  ({elapsed:.1f}s)")

        env.close()

        n_success = sum(r["success"] for r in results)
        for i, r in enumerate(results):
            with open(save_dir / f"trial_{i:03d}.json", "w") as f:
                json.dump(r, f, indent=2)

        summary = {
            "task_id": args.task,
            "task_name": task_cfg["name"],
            "condition": condition,
            "model": "groot_confounded",
            "checkpoint": args.checkpoint,
            "n_trials": len(results),
            "n_success": n_success,
            "success_rate": n_success / len(results) if results else 0,
            "mean_steps": float(np.mean([r["n_steps"] for r in results])),
            "confounder": task_cfg["confounder"],
        }
        with open(save_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n  Result: {n_success}/{len(results)} ({summary['success_rate']:.0%})")
        all_summaries.append(summary)

    print(f"\n{'='*60}")
    print("OVERALL")
    for s in all_summaries:
        print(f"  {s['task_id']} {s['condition']}: {s['n_success']}/{s['n_trials']} ({s['success_rate']:.0%})")

    with open(output_root / "overall_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)

    model.close()


if __name__ == "__main__":
    main()
