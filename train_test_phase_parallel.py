#!/usr/bin/env python3
"""
Parallel Test Phase Training for OBELIX — 8 workers, all difficulties, walls only.

Each worker independently trains a Q-table (seeded from checkpoint) on a
rotating assignment of difficulty levels. After the time budget expires,
the main process merges all 8 worker Q-tables by averaging, producing
a higher-quality unified policy in ~1/8th the wall-clock time.

Usage:
    python3 -u train_test_phase_parallel.py --hours 6.0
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
MAX_STEPS    = 1000     # Matches Codabench test phase exactly
SCALING      = 5
ARENA_SIZE   = 500
WALL_OBSTACLES = True   # Always True — matches test phase
DIFFICULTIES = [0, 2, 3]
BOX_SPEED    = 2
NUM_WORKERS  = 8        # Use all 8 cores

CHECKPOINT_FILE  = "training_state_test_phase.pkl"
SUBMISSION_AGENT = "agent.py"
LOG_INTERVAL     = 50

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


def load_seed_qtable():
    """Load seed Q-table from the best available checkpoint."""
    # Priority: test-phase checkpoint > level3 > level2 > level1
    candidates = [
        ("training_state_test_phase.pkl", "q_table"),
        ("training_state_test_phase.pkl", "q_with_walls"),
        ("training_state_level3.pkl", "q_with_walls"),
        ("training_state_level2.pkl", "q_with_walls"),
        ("training_state.pkl", "q_with_walls"),
    ]
    for ckpt_file, key in candidates:
        if os.path.exists(ckpt_file):
            with open(ckpt_file, "rb") as f:
                ckpt = pickle.load(f)
            q_source = ckpt.get(key, {})
            if q_source:
                print(f"  🌱 Seeded from {ckpt_file}[{key}]: {len(q_source)} states", flush=True)
                return q_source, ckpt.get("total_episodes", 0)
    print("  ⚠️ No checkpoint found. Starting from scratch.", flush=True)
    return {}, 0


# ─── Worker Function ─────────────────────────────────────────────────────────

def worker_task(worker_id, seed_q_data, time_budget, total_prior_episodes, seed_base):
    """
    Each worker trains its own Q-table copy independently.
    Workers are assigned different difficulty patterns so the ensemble
    covers all levels well.
    """
    try:
        # Each worker starts with a COPY of the seed Q-table
        q = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        for k, v in seed_q_data.items():
            q[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else np.array(v, dtype=np.float64).copy()

        rng = np.random.default_rng(seed_base + worker_id * 1000)

        # Assign each worker a primary difficulty but cycle through all
        # Workers 0-2: start with D0, Workers 3-5: start with D2, Workers 6-7: start with D3
        if worker_id < 3:
            diff_order = [0, 2, 3]
        elif worker_id < 6:
            diff_order = [2, 3, 0]
        else:
            diff_order = [3, 0, 2]

        # Create environments
        envs = {}
        for d in DIFFICULTIES:
            envs[d] = OBELIX(
                scaling_factor=SCALING, arena_size=ARENA_SIZE, max_steps=MAX_STEPS,
                wall_obstacles=WALL_OBSTACLES, difficulty=d,
                box_speed=BOX_SPEED, seed=seed_base + worker_id,
            )

        total_eps_for_decay = 10000
        eps_step = (EPS_START - EPS_END) / max(1, int(total_eps_for_decay * 0.85))
        base_eps = max(EPS_END, EPS_START - eps_step * total_prior_episodes)

        t0 = time.time()
        ep = 0
        reward_totals = {d: [] for d in DIFFICULTIES}

        print(f"👷  Worker {worker_id} started | Diffs: {diff_order} | Budget: {time_budget/60:.1f}m | eps0={base_eps:.4f}", flush=True)

        while (time.time() - t0) < time_budget:
            ep += 1
            diff = diff_order[(ep - 1) % len(diff_order)]
            env = envs[diff]
            epsilon = max(EPS_END, base_eps - eps_step * ep)

            obs = env.reset(seed=seed_base + worker_id * 10000 + ep)
            state = obs_to_key(obs)
            total_r = 0.0
            done = False

            while not done:
                if rng.random() < epsilon:
                    a = int(rng.integers(0, NUM_ACTIONS))
                else:
                    a = int(np.argmax(q[state]))

                obs_next, reward, done = env.step(ACTIONS[a], render=False)
                ns = obs_to_key(obs_next)
                r = float(reward)

                best_next = float(np.max(q[ns]))
                td = r + GAMMA * best_next * (1.0 - float(done)) - q[state][a]
                q[state][a] += ALPHA * td

                state = ns
                total_r += r

            reward_totals[diff].append(total_r)

            if ep % LOG_INTERVAL == 0:
                remaining = (time_budget - (time.time() - t0)) / 60
                stats = []
                for d in DIFFICULTIES:
                    rh = reward_totals[d]
                    if len(rh) >= 3:
                        stats.append(f"D{d}={np.mean(rh[-20:]):8.1f}")
                    else:
                        stats.append(f"D{d}=     ---")
                print(f"  W{worker_id} | Ep {ep:5d} | eps={epsilon:.4f} | {' | '.join(stats)} | states={len(q):6d} | {remaining:.1f}m left", flush=True)

        # Save worker result
        tmp_file = f"worker_{worker_id}_qtable.pkl"
        result = {int(k): (v.tolist() if isinstance(v, np.ndarray) else list(v)) for k, v in q.items()}
        with open(tmp_file, "wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

        for d in DIFFICULTIES:
            rh = reward_totals[d]
            if rh:
                print(f"  W{worker_id} D{d}: {len(rh)} eps, last-20 mean={np.mean(rh[-20:]):.1f}", flush=True)
        print(f"✅  Worker {worker_id} done: {ep} total episodes | {len(result)} states | saved {tmp_file}", flush=True)

    except Exception as e:
        import traceback
        print(f"❌  Worker {worker_id} CRASHED: {e}", flush=True)
        traceback.print_exc()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parallel Test Phase Q-learning trainer")
    parser.add_argument("--hours", type=float, default=6.0, help="Time limit for this session")
    args = parser.parse_args()

    session_seconds = args.hours * 3600
    t_session_start = time.time()

    seed_q_data, total_prior_episodes = load_seed_qtable()

    print(f"\n{'='*70}", flush=True)
    print(f"  TEST PHASE PARALLEL | Workers: {NUM_WORKERS} | Budget: {args.hours:.2f}h", flush=True)
    print(f"  Config: max_steps={MAX_STEPS} | walls=ALWAYS | difficulties={DIFFICULTIES}", flush=True)
    print(f"  Prior episodes: {total_prior_episodes} | Seed states: {len(seed_q_data)}", flush=True)
    print(f"  Effective training: ~{args.hours * NUM_WORKERS:.0f} worker-hours", flush=True)
    print(f"{'='*70}\n", flush=True)

    # Launch workers
    seed_base = int(time.time())
    processes = []
    for i in range(NUM_WORKERS):
        p = mp.Process(
            target=worker_task,
            args=(i, seed_q_data, session_seconds - 60, total_prior_episodes, seed_base),
            # Reserve 60s for merging
        )
        p.start()
        processes.append(p)

    print(f"🚀  All {NUM_WORKERS} workers launched. Waiting for completion...\n", flush=True)
    for p in processes:
        p.join()

    # ── Merge Phase ──
    print(f"\n\n{'='*70}", flush=True)
    print("🏗️  MERGING {NUM_WORKERS} worker Q-tables...", flush=True)

    merged_q = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
    counts = defaultdict(int)
    workers_merged = 0

    for i in range(NUM_WORKERS):
        tmp_file = f"worker_{i}_qtable.pkl"
        if os.path.exists(tmp_file):
            with open(tmp_file, "rb") as f:
                worker_data = pickle.load(f)
            for k, v in worker_data.items():
                merged_q[k] += np.array(v, dtype=np.float64)
                counts[k] += 1
            os.remove(tmp_file)
            workers_merged += 1
            print(f"  ✓ Merged worker {i}: {len(worker_data)} states", flush=True)
        else:
            print(f"  ⚠️ Missing worker_{i}_qtable.pkl!", flush=True)

    # Average the Q-values
    final_q = {}
    for k, v in merged_q.items():
        final_q[int(k)] = (v / counts[k]).tolist()

    print(f"\n  Final merged Q-table: {len(final_q)} states from {workers_merged} workers", flush=True)

    # Save checkpoint for future sessions
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump({
            "q_table": final_q,
            "total_episodes": total_prior_episodes + len(final_q),  # approximate
            "session_count": 99,  # parallel session marker
            "rng_state": None,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾  Checkpoint saved to {CHECKPOINT_FILE}", flush=True)

    # Create submission
    save_portable_q(final_q, "q_table.pkl")
    zip_name = "submission_test_phase_parallel.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SUBMISSION_AGENT, "agent_template.py")
        zf.write("q_table.pkl", "q_table.pkl")

    elapsed = (time.time() - t_session_start) / 60
    print(f"\n{'='*70}", flush=True)
    print(f"  🏆 PARALLEL TRAINING COMPLETE in {elapsed:.1f} min", flush=True)
    print(f"  Workers: {workers_merged}/{NUM_WORKERS} succeeded", flush=True)
    print(f"  Effective training: ~{elapsed * workers_merged:.0f} worker-minutes", flush=True)
    print(f"  Q-table: {len(final_q)} states", flush=True)
    print(f"  📦 Submission: {zip_name}", flush=True)
    print(f"{'='*70}\n", flush=True)


if __name__ == "__main__":
    main()
