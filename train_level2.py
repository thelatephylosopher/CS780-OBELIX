#!/usr/bin/env python3
"""
Continuable Q-Learning Training for OBELIX Phase 2 (Level 2 - Blinking Box).

Key difference from Level 1: difficulty=2 (box blinks on/off).
Seeds from Level 1 Q-table for a head start.

Features:
  - Saves full training state to checkpoint; resumes automatically.
  - Stops after configurable time limit.
  - Produces submission zip at end of each session.
  - Auto-emails the zip if email_watcher.py is running.

Usage:
  python3 -u train_level2.py --hours 3
  python3 -u train_level2.py --hours 5   # longer session
"""

import argparse
import os
import pickle
import time
import zipfile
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
MAX_STEPS    = 1500     # Longer than L1 since blinking wastes steps
DIFFICULTY   = 2        # Level 2: blinking box
SCALING      = 5
ARENA_SIZE   = 500

CHECKPOINT_FILE   = "training_state_level2.pkl"
LEVEL1_QTABLE     = "q_table.pkl"          # seed from Level 1
SUBMISSION_AGENT  = "agent.py"
LOG_INTERVAL      = 50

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


def load_level1_seed():
    """Load Level 1 Q-table to seed Level 2 training."""
    if not os.path.exists(LEVEL1_QTABLE):
        print("  ⚠️  No Level 1 Q-table found. Starting from scratch.")
        return {}
    with open(LEVEL1_QTABLE, "rb") as f:
        data = pickle.load(f)
    print(f"  🌱  Seeded from Level 1 Q-table: {len(data)} states")
    return data


def make_submission_zip(q_table, session_id):
    zip_name = f"submission_level2_session{session_id}.zip"
    q_path = "q_table.pkl"
    save_portable_q(q_table, q_path)
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SUBMISSION_AGENT, "agent_template.py")
        zf.write(q_path, "q_table.pkl")
    print(f"\n📦  Submission ready: {zip_name}")
    return zip_name


# ─── Checkpoint ──────────────────────────────────────────────────────────────

def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾  Checkpoint saved ({state['total_episodes']} episodes so far)")


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return None
    with open(CHECKPOINT_FILE, "rb") as f:
        state = pickle.load(f)
    print(f"♻️   Resuming from checkpoint: {state['total_episodes']} episodes done")
    return state


# ─── Core training ───────────────────────────────────────────────────────────

def train_phase(
    phase_name, wall_obstacles, q_table, rng,
    start_episode, time_budget_sec, eps_start_val, total_eps_for_decay,
):
    env = OBELIX(
        scaling_factor=SCALING, arena_size=ARENA_SIZE, max_steps=MAX_STEPS,
        wall_obstacles=wall_obstacles, difficulty=DIFFICULTY, seed=42,
    )

    eps_decay = int(total_eps_for_decay * 0.85)
    eps_step = (EPS_START - EPS_END) / max(1, eps_decay)

    reward_history = []
    t0 = time.time()
    ep = 0

    print(f"\n🚀  Phase: {phase_name} | Walls: {wall_obstacles} | Difficulty: {DIFFICULTY} | Budget: {time_budget_sec/60:.0f} min")

    while True:
        elapsed = time.time() - t0
        if elapsed >= time_budget_sec:
            break

        ep += 1
        global_ep = start_episode + ep
        epsilon = max(EPS_END, eps_start_val - eps_step * global_ep)

        obs = env.reset(seed=42 + global_ep)
        state = obs_to_key(obs)
        total_r = 0.0
        done = False

        while not done:
            if rng.random() < epsilon:
                a = int(rng.integers(0, NUM_ACTIONS))
            else:
                a = int(np.argmax(q_table[state]))

            obs_next, reward, done = env.step(ACTIONS[a], render=False)
            ns = obs_to_key(obs_next)
            r = float(reward)

            best_next = float(np.max(q_table[ns]))
            td = r + GAMMA * best_next * (1.0 - float(done)) - q_table[state][a]
            q_table[state][a] += ALPHA * td

            state = ns
            total_r += r

        reward_history.append(total_r)

        if ep % LOG_INTERVAL == 0:
            avg = np.mean(reward_history[-LOG_INTERVAL:])
            remaining = (time_budget_sec - (time.time() - t0)) / 60
            print(f"  Ep {global_ep:5d} | mean{LOG_INTERVAL}={avg:9.1f} | states={len(q_table):6d} | {remaining:.1f}m left")

    print(f"  ✅ {phase_name} done: {ep} episodes in {(time.time()-t0)/60:.1f} min")
    return q_table, rng, ep, epsilon, reward_history


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Level 2 Continuable Q-learning trainer")
    parser.add_argument("--hours", type=float, default=3.0)
    args = parser.parse_args()

    session_seconds = args.hours * 3600
    t_session_start = time.time()

    ckpt = load_checkpoint()
    if ckpt is not None:
        q_no_walls   = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        q_with_walls = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        for k, v in ckpt["q_no_walls"].items():
            q_no_walls[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v
        for k, v in ckpt["q_with_walls"].items():
            q_with_walls[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v
        total_episodes   = ckpt["total_episodes"]
        session_count    = ckpt["session_count"]
        phase_episodes   = ckpt.get("phase_episodes", {"no_walls": 0, "walls": 0})
        rng_state        = ckpt.get("rng_state", None)
        rng = np.random.default_rng()
        if rng_state is not None:
            rng.bit_generator.state = rng_state
        else:
            rng = np.random.default_rng(42)
    else:
        # Fresh start: seed from Level 1 Q-table
        seed_data = load_level1_seed()
        q_no_walls   = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        q_with_walls = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        # Copy Level 1 knowledge into BOTH Q-tables
        for k, v in seed_data.items():
            arr = np.array(v, dtype=np.float64) if isinstance(v, list) else v
            q_no_walls[k] = arr.copy()
            q_with_walls[k] = arr.copy()
        total_episodes = 0
        session_count  = 0
        phase_episodes = {"no_walls": 0, "walls": 0}
        rng = np.random.default_rng(42)

    session_count += 1
    print(f"\n{'='*60}")
    print(f"  LEVEL 2 SESSION {session_count} | Budget: {args.hours:.1f}h | Prior episodes: {total_episodes}")
    print(f"{'='*60}")

    remaining_budget = session_seconds - (time.time() - t_session_start)
    budget_no_walls  = remaining_budget * 0.55
    budget_walls     = remaining_budget * 0.45

    eps_val = max(EPS_END, EPS_START - (EPS_START - EPS_END) / max(1, 5000 * 0.85) * phase_episodes["no_walls"])
    q_no_walls, rng, done_eps1, _, _ = train_phase(
        "No Walls (Blink)", False, q_no_walls, rng,
        start_episode=phase_episodes["no_walls"],
        time_budget_sec=budget_no_walls,
        eps_start_val=eps_val,
        total_eps_for_decay=5000,
    )
    phase_episodes["no_walls"] += done_eps1
    total_episodes += done_eps1

    eps_val = max(EPS_END, EPS_START - (EPS_START - EPS_END) / max(1, 5000 * 0.85) * phase_episodes["walls"])
    q_with_walls, rng, done_eps2, _, _ = train_phase(
        "With Walls (Blink)", True, q_with_walls, rng,
        start_episode=phase_episodes["walls"],
        time_budget_sec=budget_walls,
        eps_start_val=eps_val,
        total_eps_for_decay=5000,
    )
    phase_episodes["walls"] += done_eps2
    total_episodes += done_eps2

    # Merge Q-tables
    merged = {}
    all_keys = set(q_no_walls.keys()) | set(q_with_walls.keys())
    for k in all_keys:
        v1 = q_no_walls.get(k)
        v2 = q_with_walls.get(k)
        if v1 is not None and v2 is not None:
            a1 = np.array(v1) if isinstance(v1, list) else v1
            a2 = np.array(v2) if isinstance(v2, list) else v2
            merged[k] = ((a1 + a2) / 2.0).tolist()
        elif v1 is not None:
            merged[k] = v1.tolist() if isinstance(v1, np.ndarray) else list(v1)
        else:
            merged[k] = v2.tolist() if isinstance(v2, np.ndarray) else list(v2)

    save_checkpoint({
        "q_no_walls": {int(k): (v.tolist() if isinstance(v, np.ndarray) else list(v))
                       for k, v in q_no_walls.items()},
        "q_with_walls": {int(k): (v.tolist() if isinstance(v, np.ndarray) else list(v))
                         for k, v in q_with_walls.items()},
        "total_episodes": total_episodes,
        "session_count": session_count,
        "phase_episodes": phase_episodes,
        "rng_state": rng.bit_generator.state,
    })

    zip_name = make_submission_zip(merged, session_count)

    elapsed_total = (time.time() - t_session_start) / 60
    print(f"\n{'='*60}")
    print(f"  LEVEL 2 SESSION {session_count} COMPLETE in {elapsed_total:.1f} min")
    print(f"  Total episodes trained: {total_episodes}")
    print(f"    No-walls: {phase_episodes['no_walls']}  |  Walls: {phase_episodes['walls']}")
    print(f"  Merged Q-table: {len(merged)} states")
    print(f"  Submission file: {zip_name}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
