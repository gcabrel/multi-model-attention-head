"""Collect scripted demos for SimplerEnv RAWR tasks (baseline positions only).

S1-S4: Grasp tasks — scripted grasp policy
S5-S6: MoveNear tasks — scripted grasp + carry + place policy

Saves NPZ per successful demo: images (T,H,W,3), actions (T,7), task_description
"""
import numpy as np
import json
import os
import sys
import argparse
os.environ["DISPLAY"] = ""

import gymnasium as gym
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict


# ========== Utilities ==========

def get_tcp(obs):
    return obs["extra"]["tcp_pose"][:3].copy()

def step_env(env, obs, action_pos, gripper, cam="overhead_camera"):
    image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=cam)
    action = np.array([action_pos[0], action_pos[1], action_pos[2], 0, 0, 0, gripper], dtype=np.float32)
    obs_new, _, done, truncated, info = env.step(action)
    return obs_new, image, action, done or truncated, info

def move_xy(env, obs, tx, ty, gripper, max_steps, step_size=0.04):
    traj = []; info = {}
    for _ in range(max_steps):
        tcp = get_tcp(obs)
        ex = tx - tcp[0]; ey = ty - tcp[1]
        if np.sqrt(ex**2 + ey**2) < 0.006: break
        ax = -np.clip(ex * 2.0, -step_size, step_size)
        ay = -np.clip(ey * 2.0, -step_size, step_size)
        obs, img, act, term, info = step_env(env, obs, np.array([ax, ay, 0.0]), gripper)
        traj.append((img.copy(), act.copy()))
        if term: return obs, traj, info, True
    return obs, traj, info, False

def move_z(env, obs, tz, gripper, max_steps, step_size=0.03, threshold=0.006):
    traj = []; info = {}
    for _ in range(max_steps):
        tcp = get_tcp(obs)
        ez = tz - tcp[2]
        if abs(ez) < threshold: break
        az = np.clip(ez * 2.0, -step_size, step_size)
        obs, img, act, term, info = step_env(env, obs, np.array([0.0, 0.0, az]), gripper)
        traj.append((img.copy(), act.copy()))
        if term: return obs, traj, info, True
    return obs, traj, info, False

def close_and_lift(env, obs, target_xy, trajectory, step, max_steps, close_steps=20, target_z=0.900):
    info = {}
    hold_xy = target_xy.copy()
    for i in range(close_steps):
        if step >= max_steps: break
        tcp = get_tcp(obs)
        ex = hold_xy[0] - tcp[0]; ey = hold_xy[1] - tcp[1]; ez = target_z - tcp[2]
        ax = -np.clip(ex * 3.0, -0.05, 0.05)
        ay = -np.clip(ey * 3.0, -0.05, 0.05)
        az =  np.clip(ez * 3.0, -0.05, 0.05)
        obs, img, act, term, info = step_env(env, obs, np.array([ax, ay, az]), 1.0)
        trajectory.append((img.copy(), act.copy())); step += 1
        if term: return obs, trajectory, step, info
    obs, t, info, _ = move_z(env, obs, 1.15, 1.0, 80, step_size=0.04)
    trajectory.extend(t); step += len(t)
    for _ in range(20):
        if step >= max_steps: break
        obs, img, act, term, info = step_env(env, obs, np.array([0.0,0.0,0.0]), 1.0)
        trajectory.append((img.copy(), act.copy())); step += 1
        if term: break
    return obs, trajectory, step, info


# ========== Grasp Policy (S1-S4) ==========

def scripted_grasp(env, obs, target_xy, max_steps=280):
    trajectory = []; step = 0; info = {}
    obs, t, info, early = move_xy(env, obs, target_xy[0], target_xy[1], -1.0, 40)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    obs, t, info, early = move_z(env, obs, 0.945, -1.0, 25, step_size=0.03)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    obs, t, info, early = move_xy(env, obs, target_xy[0], target_xy[1], -1.0, 15, step_size=0.03)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    obs, trajectory, step, info = close_and_lift(env, obs, target_xy, trajectory, step, max_steps)
    if info.get("success", False):
        return trajectory, True
    if step < max_steps - 80:
        for _ in range(10):
            if step >= max_steps: break
            obs, img, act, term, info = step_env(env, obs, np.array([0.0,0.0,0.0]), -1.0)
            trajectory.append((img.copy(), act.copy())); step += 1
            if term: return trajectory, info.get("success", False)
        obj_xy = env.unwrapped.obj.get_pose().p[:2]
        obs, t, info, early = move_z(env, obs, 0.960, -1.0, 20, step_size=0.03)
        trajectory.extend(t); step += len(t)
        if early: return trajectory, info.get("success", False)
        obs, t, info, early = move_xy(env, obs, obj_xy[0], obj_xy[1], -1.0, 20, step_size=0.03)
        trajectory.extend(t); step += len(t)
        if early: return trajectory, info.get("success", False)
        obs, trajectory, step, info = close_and_lift(env, obs, obj_xy, trajectory, step, max_steps)
    return trajectory, info.get("success", False)


# ========== MoveNear Policy (S5-S6) ==========

def scripted_move_near(env, obs, source_xy, goal_xy, max_steps=280):
    """Grasp source object, carry to near goal, place down."""
    trajectory = []; step = 0; info = {}
    
    # Phase A: Grasp the source object (same as grasp policy)
    obs, t, info, early = move_xy(env, obs, source_xy[0], source_xy[1], -1.0, 40)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    obs, t, info, early = move_z(env, obs, 0.945, -1.0, 25, step_size=0.03)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    obs, t, info, early = move_xy(env, obs, source_xy[0], source_xy[1], -1.0, 15, step_size=0.03)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    
    # Close gripper
    hold_xy = source_xy.copy()
    for i in range(20):
        if step >= max_steps: break
        tcp = get_tcp(obs)
        ex = hold_xy[0] - tcp[0]; ey = hold_xy[1] - tcp[1]; ez = 0.900 - tcp[2]
        ax = -np.clip(ex * 3.0, -0.05, 0.05)
        ay = -np.clip(ey * 3.0, -0.05, 0.05)
        az =  np.clip(ez * 3.0, -0.05, 0.05)
        obs, img, act, term, info = step_env(env, obs, np.array([ax, ay, az]), 1.0)
        trajectory.append((img.copy(), act.copy())); step += 1
        if term: return trajectory, info.get("success", False)
    
    # Lift source
    obs, t, info, early = move_z(env, obs, 1.15, 1.0, 60, step_size=0.04)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    
    # Phase B: Carry to near goal (move xy while holding)
    # Target: place ~8cm from the goal object
    place_xy = goal_xy.copy()
    obs, t, info, early = move_xy(env, obs, place_xy[0], place_xy[1], 1.0, 40)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    
    # Phase C: Lower and release
    obs, t, info, early = move_z(env, obs, 0.945, 1.0, 30, step_size=0.03)
    trajectory.extend(t); step += len(t)
    if early: return trajectory, info.get("success", False)
    
    # Open gripper to release
    for _ in range(15):
        if step >= max_steps: break
        obs, img, act, term, info = step_env(env, obs, np.array([0.0, 0.0, 0.0]), -1.0)
        trajectory.append((img.copy(), act.copy())); step += 1
        if term: break
    
    # Lift away
    obs, t, info, early = move_z(env, obs, 1.10, -1.0, 30, step_size=0.04)
    trajectory.extend(t); step += len(t)
    
    # Wait for success check
    for _ in range(20):
        if step >= max_steps: break
        obs, img, act, term, info = step_env(env, obs, np.array([0.0, 0.0, 0.0]), -1.0)
        trajectory.append((img.copy(), act.copy())); step += 1
        if term: break
    
    return trajectory, info.get("success", False)


# ========== Main Collection ==========

def collect_task(task_id, task_cfg, n_demos=50, save_dir="output/demos", max_attempts=100):
    os.makedirs(f"{save_dir}/{task_id}_confounded_demos", exist_ok=True)
    
    task_type = task_cfg["type"]
    bl = task_cfg["baseline"]
    
    if task_type == "grasp":
        grasp_kwargs = dict(
            obs_mode="rgbd", max_episode_steps=task_cfg["max_steps"],
            prepackaged_config=True, distractor_model_ids=task_cfg["distractor_model_ids"]
        )
        if "model_ids" in task_cfg:
            grasp_kwargs["model_ids"] = task_cfg["model_ids"]
        env = gym.make(task_cfg["env_class"], **grasp_kwargs)
    else:
        env = gym.make(
            task_cfg["env_class"], obs_mode="rgbd", max_episode_steps=task_cfg["max_steps"],
            prepackaged_config=True
        )
    
    n_success = 0
    all_actions = []
    
    for attempt in range(max_attempts):
        if n_success >= n_demos:
            break
        
        seed = 1000 + attempt
        
        if task_type == "grasp":
            reset_opts = {
                "obj_init_options": {"init_xy": np.array(bl["target_xy"])},
                "distractor_obj_init_options": {
                    k: {"init_xy": np.array(v)} for k, v in bl["distractor_xys"].items()
                },
            }
            obs, info = env.reset(seed=seed, options=reset_opts)
            obj_xy = env.unwrapped.obj.get_pose().p[:2]
            trajectory, success = scripted_grasp(env, obs, obj_xy)
        else:
            # MoveNear: set episode_id to 0, seed controls init
            obs, info = env.reset(seed=seed, options={
                "model_ids": task_cfg["triplet"],
                "obj_init_options": {
                    "init_xys": [np.array(xy) for xy in bl["init_xys"]],
                    "source_obj_id": bl["source_obj_id"],
                    "target_obj_id": bl["target_obj_id"],
                },
            })
            source_xy = env.unwrapped.episode_source_obj.get_pose().p[:2]
            goal_xy = env.unwrapped.episode_target_obj.get_pose().p[:2]
            trajectory, success = scripted_move_near(env, obs, source_xy, goal_xy)
        
        if success and len(trajectory) > 0:
            images = np.stack([t[0] for t in trajectory])
            actions = np.stack([t[1] for t in trajectory])
            
            save_path = f"{save_dir}/{task_id}_confounded_demos/demo_{n_success:04d}.npz"
            np.savez_compressed(save_path,
                images=images,
                actions=actions,
                task_description=task_cfg["instruction"],
            )
            all_actions.append(actions)
            n_success += 1
            
            if n_success % 10 == 0:
                print(f"  {task_id}: {n_success}/{n_demos} demos collected ({attempt+1} attempts)", flush=True)
        
        if attempt % 20 == 19:
            print(f"  {task_id}: {n_success}/{n_demos} demos after {attempt+1} attempts", flush=True)
    
    env.close()
    
    # Save action statistics for unnormalization
    if all_actions:
        all_act = np.concatenate(all_actions, axis=0)
        stats = {
            "q01": np.percentile(all_act, 1, axis=0).tolist(),
            "q99": np.percentile(all_act, 99, axis=0).tolist(),
            "mean": np.mean(all_act, axis=0).tolist(),
            "std": np.std(all_act, axis=0).tolist(),
        }
        with open(f"{save_dir}/{task_id}_confounded_demos/action_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
    
    print(f"  {task_id}: DONE — {n_success}/{n_demos} demos in {attempt+1} attempts")
    return n_success


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["S1", "S2", "S3", "S4", "S5", "S6"])
    parser.add_argument("--n-demos", type=int, default=50)
    parser.add_argument("--save-dir", default="output/demos")
    parser.add_argument("--max-attempts", type=int, default=100)
    args = parser.parse_args()
    
    with open("simplerenv_tasks.json") as f:
        tasks = json.load(f)
    
    print("=" * 60)
    print(f"SCRIPTED DEMO COLLECTION — {args.n_demos} demos per task")
    print(f"Tasks: {args.tasks}")
    print("=" * 60)
    
    for task_id in args.tasks:
        if task_id not in tasks:
            print(f"Unknown task: {task_id}")
            continue
        print(f"\n--- {task_id}: {tasks[task_id]['instruction']} ({tasks[task_id]['type']}) ---")
        collect_task(task_id, tasks[task_id], args.n_demos, args.save_dir, args.max_attempts)
    
    print("\n" + "=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)
