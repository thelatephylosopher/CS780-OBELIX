#!/usr/bin/env python3
"""
Parallel Q-Learning Training for OBELIX Phase 3 (Level 3 - Moving + Blinking Box).
Spawns multiple workers to achieve 1000+ episodes within the 60-minute window.
"""

import argparse
import os
import pickle
import time
import zipfile
import multiprocessing as mp
from collections import defaultdict

import numpy as np
from obelix import OBELIX

# ─── Constants ────────────────────────────────────────────────────────────────
ACTIONS = ("L45", "L22", "FW", "R22", "R45")
NUM_ACTIONS = len(ACTIONS)

ALPHA        = 0.12
GAMMA        = 0.995
EPS_START    = 1.0
EPS_END      = 0.02
MAX_STEPS    = 2000
DIFFICULTY   = 3
SCALING      = 5
ARENA_SIZE   = 500

CHECKPOINT_FILE   = "training_state_level3_fresh.pkl"
SUBMISSION_AGENT  = "agent.py"
LOG_INTERVAL      = 20
NUM_WORKERS       = 6   # Use 6 cores for parallel training

# ─── Helpers ──────────────────────────────────────────────────────────────────

def obs_to_key(obs):
    key = 0
    for b in obs.astype(int):
        key = (key << 1) | int(b)
    return key


def save_portable_q(q_table, path):
    q_dict = {}
    for k, v in q_table.items():
        if isinstance(v, np.ndarray):
            q_dict[int(k)] = v.tolist()
        else:
            q_dict[int(k)] = list(v)
    with open(path, "wb") as f:
        pickle.dump(q_dict, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return None
    with open(CHECKPOINT_FILE, "rb") as f:
        state = pickle.load(f)
    print(f"♻️   Resuming from checkpoint: {state['total_episodes']} episodes done")
    return state


# ─── Worker Function ─────────────────────────────────────────────────────────

def worker_task(worker_id, q_no_walls, q_with_walls, time_budget, start_eps_walls, seed_base):
    try:
        print(f"👷  Worker {worker_id} started (Budget: {time_budget/60:.1f}m)", flush=True)
        rng = np.random.default_rng(seed_base + worker_id)
        env = OBELIX(
            scaling_factor=SCALING, arena_size=ARENA_SIZE, max_steps=MAX_STEPS,
            wall_obstacles=True, difficulty=DIFFICULTY, seed=seed_base + worker_id,
        )
        
        qw = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        for k, v in q_with_walls.items():
            qw[k] = np.array(v, dtype=np.float64)
            
        reward_history = []
        t0 = time.time()
        ep = 0
        total_eps_for_decay = 5000
        eps_step = (EPS_START - EPS_END) / max(1, int(total_eps_for_decay * 0.85))

        while (time.time() - t0) < time_budget:
            ep += 1
            global_ep = start_eps_walls + ep
            epsilon = max(EPS_END, EPS_START - eps_step * global_ep)

            obs = env.reset(seed=seed_base + worker_id + global_ep)
            state = obs_to_key(obs)
            done = False
            while not done:
                a = int(rng.integers(0, NUM_ACTIONS)) if rng.random() < epsilon else int(np.argmax(qw[state]))
                obs_next, reward, done = env.step(ACTIONS[a], render=False)
                ns = obs_to_key(obs_next)
                best_next = float(np.max(qw[ns]))
                td = float(reward) + GAMMA * best_next * (1.0 - float(done)) - qw[state][a]
                qw[state][a] += ALPHA * td
                state = ns

            if ep % LOG_INTERVAL == 0:
                print(f"  Worker {worker_id} | Ep {ep:4d} | states={len(qw)}", flush=True)

        tmp_file = f"worker_{worker_id}_qtable.pkl"
        with open(tmp_file, "wb") as f:
            pickle.dump(dict(qw), f)
        print(f"✅  Worker {worker_id} done: {ep} episodes (Saved to {tmp_file})", flush=True)
    except Exception as e:
        print(f"❌  Worker {worker_id} CRASHED: {e}", flush=True)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=1.0)
    args = parser.parse_args()

    session_seconds = args.hours * 3600
    ckpt = load_checkpoint()
    
    if ckpt is None:
        print("❌ No checkpoint found! Run import_kaggle.py first.", flush=True)
        return

    q_no_walls = dict(ckpt["q_no_walls"])
    q_with_walls = dict(ckpt["q_with_walls"])
    start_eps_walls = ckpt["phase_episodes"]["walls"]
    
    print(f"\n{'='*60}", flush=True)
    print(f"  LEVEL 3 PARALLEL | Workers: {NUM_WORKERS} | Budget: {args.hours:.2f}h", flush=True)
    print(f"{'='*60}\n", flush=True)

    processes = []
    seed_base = int(time.time())
    for i in range(NUM_WORKERS):
        p = mp.Process(target=worker_task, args=(i, q_no_walls, q_with_walls, session_seconds, start_eps_walls, seed_base))
        p.start()
        processes.append(p)

    print(f"🚀  All {NUM_WORKERS} workers launched. Waiting for completion...", flush=True)
    for p in processes:
        p.join()

    print("\n🏗️  Merging Parallel Results...", flush=True)
    final_qw = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
    counts = defaultdict(int)
    
    for i in range(NUM_WORKERS):
        tmp_file = f"worker_{i}_qtable.pkl"
        if os.path.exists(tmp_file):
            with open(tmp_file, "rb") as f:
                worker_data = pickle.load(f)
            for k, v in worker_data.items():
                final_qw[k] += np.array(v)
                counts[k] += 1
            os.remove(tmp_file)
        else:
            print(f"⚠️  Missing worker_{i}_qtable.pkl!", flush=True)
            
    merged_qw_dict = {}
    for k, v in final_qw.items():
        if counts[k] > 0:
            merged_qw_dict[int(k)] = (v / (counts[k] + 1)).tolist()
        else:
            merged_qw_dict[int(k)] = v.tolist()

    # ── Final Save ──
    combined_merged = q_no_walls.copy()
    for k, v in merged_qw_dict.items():
        if k in combined_merged:
            combined_merged[k] = ((np.array(combined_merged[k]) + np.array(v)) / 2.0).tolist()
        else:
            combined_merged[k] = v

    zip_name = f"submission_level3_parallel_session1.zip"
    save_portable_q(combined_merged, "q_table.pkl")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SUBMISSION_AGENT, "agent_template.py")
        zf.write("q_table.pkl", "q_table.pkl")
    
    print(f"\n🏆  PARALLEL TRAINING COMPLETE", flush=True)
    print(f"📦  Final Submission: {zip_name} ({len(combined_merged)} states)", flush=True)


if __name__ == "__main__":
    main()
