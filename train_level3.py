#!/usr/bin/env python3
"""
Continuable Q-Learning Training for OBELIX Phase 3 (Level 3 - Moving + Blinking Box).

Features:
  - difficulty=3: Box blinks on/off AND moves with constant velocity.
  - Seeds from Level 2 Q-table (training_state_level2.pkl) for a head start.
  - Continuable training state (training_state_level3.pkl).
  - SESSION_HOURS configurable via argument.
  - Generates submission zip at end of each session.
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
MAX_STEPS    = 2000     # Level 3: longer episodes needed for moving box
DIFFICULTY   = 3        # Level 3: Moving + Blinking Box
SCALING      = 5
ARENA_SIZE   = 500

CHECKPOINT_FILE   = "training_state_level3.pkl"
LEVEL2_CKPT       = "training_state_level2.pkl"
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


def load_level2_seed():
    """Load Level 2 training state to seed Level 3 training."""
    if not os.path.exists(LEVEL2_CKPT):
        print("  ⚠️  No Level 2 checkpoint found. Starting from scratch.")
        return None, None
    with open(LEVEL2_CKPT, "rb") as f:
        ckpt = pickle.load(f)
    print(f"  🌱  Seeded from Level 2 checkpoint: {ckpt['total_episodes']} episodes")
    return ckpt["q_no_walls"], ckpt["q_with_walls"]


def make_submission_zip(q_table, session_id, is_fresh=False):
    prefix = "fresh" if is_fresh else "seeded"
    zip_name = f"submission_level3_{prefix}_session{session_id}.zip"
    q_path = "q_table.pkl"
    save_portable_q(q_table, q_path)
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SUBMISSION_AGENT, "agent_template.py")
        zf.write(q_path, "q_table.pkl")
    print(f"\n📦  Submission ready: {zip_name}")
    return zip_name


# ─── Checkpoint ──────────────────────────────────────────────────────────────

def save_checkpoint(state, is_fresh=False):
    prefix = "_fresh" if is_fresh else ""
    ckpt_file = CHECKPOINT_FILE.replace(".pkl", f"{prefix}.pkl")
    with open(ckpt_file, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾  Checkpoint saved ({state['total_episodes']} episodes so far)")


def load_checkpoint(is_fresh=False):
    prefix = "_fresh" if is_fresh else ""
    ckpt_file = CHECKPOINT_FILE.replace(".pkl", f"{prefix}.pkl")
    if not os.path.exists(ckpt_file):
        return None
    with open(ckpt_file, "rb") as f:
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

    print(f"\n🚀  Phase: {phase_name} | Walls: {wall_obstacles} | Difficulty: {DIFFICULTY} | Budget: {time_budget_sec/60:.1f} min")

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
    parser = argparse.ArgumentParser(description="Level 3 Continuable Q-learning trainer")
    parser.add_argument("--hours", type=float, default=0.75, help="Time limit for this session")
    parser.add_argument("--fresh", action="store_true", help="Start from zero instead of seeding/resuming seeded")
    parser.add_argument("--skip-phase1", action="store_true", help="Start directly with With-Walls Phase")
    args = parser.parse_args()

    session_seconds = args.hours * 3600
    t_session_start = time.time()

    ckpt = load_checkpoint(is_fresh=args.fresh)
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
        # Seeding or starting fresh
        q_no_walls   = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        q_with_walls = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        
        if args.fresh:
            print("  ⭐ Starting FRESH Level 3 training (no seeding).")
        else:
            q2_nw, q2_w = load_level2_seed()
            if q2_nw:
                for k, v in q2_nw.items():
                    q_no_walls[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v
            if q2_w:
                for k, v in q2_w.items():
                    q_with_walls[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v
        
        total_episodes = 0
        session_count  = 0
        phase_episodes = {"no_walls": 0, "walls": 0}
        rng = np.random.default_rng(42)

    session_count += 1
    prefix = "FRESH" if args.fresh else "SEEDED"
    print(f"\n{'='*60}")
    print(f"  LEVEL 3 {prefix} SESSION {session_count} | Budget: {args.hours:.2f}h | Prior episodes: {total_episodes}")
    print(f"{'='*60}")

    remaining_budget = session_seconds - (time.time() - t_session_start)

    # Phase 1: No Walls
    if not args.skip_phase1:
        budget_no_walls  = remaining_budget * 0.55
        eps_val = max(EPS_END, EPS_START - (EPS_START - EPS_END) / max(1, 5000 * 0.85) * phase_episodes["no_walls"])
        q_no_walls, rng, done_eps1, _, _ = train_phase(
            f"No Walls ({prefix})", False, q_no_walls, rng,
            start_episode=phase_episodes["no_walls"],
            time_budget_sec=budget_no_walls,
            eps_start_val=eps_val,
            total_eps_for_decay=5000,
        )
        phase_episodes["no_walls"] += done_eps1
        total_episodes += done_eps1
    else:
        print("  ⏩ Skipping Phase 1 (No Walls) per --skip-phase1.")

    # Phase 2: With Walls
    remaining_budget = session_seconds - (time.time() - t_session_start)
    budget_walls     = remaining_budget
    eps_val = max(EPS_END, EPS_START - (EPS_START - EPS_END) / max(1, 5000 * 0.85) * phase_episodes["walls"])
    q_with_walls, rng, done_eps2, _, _ = train_phase(
        f"With Walls ({prefix})", True, q_with_walls, rng,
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
    }, is_fresh=args.fresh)

    zip_name = make_submission_zip(merged, session_count, is_fresh=args.fresh)

    elapsed_total = (time.time() - t_session_start) / 60
    print(f"\n{'='*60}")
    print(f"  LEVEL 3 {prefix} SESSION {session_count} COMPLETE in {elapsed_total:.1f} min")
    print(f"  Total episodes trained: {total_episodes}")
    print(f"    No-walls: {phase_episodes['no_walls']}  |  Walls: {phase_episodes['walls']}")
    print(f"  Merged Q-table: {len(merged)} states")
    print(f"  Submission file: {zip_name}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
