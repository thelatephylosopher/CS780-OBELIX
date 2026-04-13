#!/usr/bin/env python3
"""
Test Phase Training for OBELIX — Multi-Difficulty, Walls-Only.

Key differences from Level 3 training:
  - ALWAYS trains with wall_obstacles=True (matches Codabench test evaluator)
  - Trains across ALL 3 difficulty levels (0, 2, 3) in each session
  - Uses max_steps=1000 (matches Codabench evaluation)
  - Single unified Q-table (no separate no-walls/with-walls tables)
  - Continuable checkpoint: training_state_test_phase.pkl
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
MAX_STEPS    = 1000     # MUST match Codabench evaluation
SCALING      = 5
ARENA_SIZE   = 500
WALL_OBSTACLES = True   # ALWAYS True — matches test phase evaluation
DIFFICULTIES = [0, 2, 3]  # All three levels tested in Phase 4
BOX_SPEED    = 2

CHECKPOINT_FILE   = "training_state_test_phase.pkl"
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


def make_submission_zip(q_table, session_id):
    zip_name = f"submission_test_phase_session{session_id}.zip"
    q_path = "q_table.pkl"
    save_portable_q(q_table, q_path)
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SUBMISSION_AGENT, "agent_template.py")
        zf.write(q_path, "q_table.pkl")
    print(f"\n📦  Submission ready: {zip_name}")
    return zip_name


# ─── Checkpoint ───────────────────────────────────────────────────────────────

def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"💾  Checkpoint saved ({state['total_episodes']} episodes so far)")


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return None
    with open(CHECKPOINT_FILE, "rb") as f:
        state = pickle.load(f)
    print(f"♻️   Resuming from checkpoint: {state['total_episodes']} episodes, session {state['session_count']}")
    return state


def seed_from_existing():
    """Try to seed from any existing Q-table or training state."""
    # Try the best existing checkpoint first
    candidates = [
        "training_state_level3.pkl",
        "training_state_level2.pkl",
        "training_state.pkl",
    ]
    for ckpt_file in candidates:
        if os.path.exists(ckpt_file):
            with open(ckpt_file, "rb") as f:
                ckpt = pickle.load(f)
            # Prioritize with-walls table since we train with walls only
            q_source = ckpt.get("q_with_walls", ckpt.get("q_no_walls", {}))
            if q_source:
                print(f"  🌱 Seeded from {ckpt_file}: {len(q_source)} states")
                return q_source
    return None


# ─── Core training ───────────────────────────────────────────────────────────

def train_multi_difficulty(
    q_table, rng, total_episodes, time_budget_sec, eps_start_override=None,
):
    """
    Train across all difficulty levels with walls, cycling through them.
    This produces a single unified Q-table that handles all scenarios.
    """
    # Pre-create environments for each difficulty
    envs = {}
    for diff in DIFFICULTIES:
        envs[diff] = OBELIX(
            scaling_factor=SCALING, arena_size=ARENA_SIZE, max_steps=MAX_STEPS,
            wall_obstacles=WALL_OBSTACLES, difficulty=diff,
            box_speed=BOX_SPEED, seed=42,
        )

    total_eps_for_decay = 10000
    eps_decay = int(total_eps_for_decay * 0.85)
    eps_step = (EPS_START - EPS_END) / max(1, eps_decay)

    if eps_start_override is not None:
        current_eps = eps_start_override
    else:
        current_eps = max(EPS_END, EPS_START - eps_step * total_episodes)

    reward_history = {d: [] for d in DIFFICULTIES}
    t0 = time.time()
    ep = 0
    checkpoint_interval = 200  # Save checkpoint every 200 episodes

    print(f"\n🚀  Training | Difficulties: {DIFFICULTIES} | Walls: Always | Budget: {time_budget_sec/60:.1f} min")
    print(f"    Starting epsilon: {current_eps:.4f} | Total prior episodes: {total_episodes}")

    while True:
        elapsed = time.time() - t0
        if elapsed >= time_budget_sec:
            break

        ep += 1
        global_ep = total_episodes + ep

        # Cycle through difficulties: 0, 2, 3, 0, 2, 3, ...
        diff = DIFFICULTIES[(ep - 1) % len(DIFFICULTIES)]
        env = envs[diff]

        epsilon = max(EPS_END, current_eps - eps_step * ep)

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

        reward_history[diff].append(total_r)

        if ep % LOG_INTERVAL == 0:
            remaining = (time_budget_sec - (time.time() - t0)) / 60
            stats = []
            for d in DIFFICULTIES:
                rh = reward_history[d]
                if len(rh) >= 5:
                    avg = np.mean(rh[-20:])
                    stats.append(f"D{d}={avg:8.1f}")
                else:
                    stats.append(f"D{d}=  (wait)")
            print(f"  Ep {global_ep:5d} | eps={epsilon:.4f} | {' | '.join(stats)} | states={len(q_table):6d} | {remaining:.1f}m left")

        # Periodic checkpoint
        if ep % checkpoint_interval == 0:
            save_checkpoint({
                "q_table": {int(k): (v.tolist() if isinstance(v, np.ndarray) else list(v))
                            for k, v in q_table.items()},
                "total_episodes": total_episodes + ep,
                "session_count": 0,  # will be overwritten by main
                "rng_state": rng.bit_generator.state,
            })

    final_ep = total_episodes + ep
    elapsed_min = (time.time() - t0) / 60
    print(f"\n  ✅ Training done: {ep} episodes in {elapsed_min:.1f} min")
    for d in DIFFICULTIES:
        rh = reward_history[d]
        if rh:
            print(f"     Difficulty {d}: {len(rh)} episodes, last-20 mean = {np.mean(rh[-20:]):.1f}")

    return q_table, rng, final_ep


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test Phase Q-learning trainer")
    parser.add_argument("--hours", type=float, default=2.0, help="Time limit for this session")
    parser.add_argument("--no-seed", action="store_true", help="Don't seed from existing checkpoints")
    args = parser.parse_args()

    session_seconds = args.hours * 3600
    t_session_start = time.time()

    ckpt = load_checkpoint()
    if ckpt is not None:
        q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        for k, v in ckpt["q_table"].items():
            q_table[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v
        total_episodes = ckpt["total_episodes"]
        session_count = ckpt["session_count"]
        rng_state = ckpt.get("rng_state", None)
        rng = np.random.default_rng()
        if rng_state is not None:
            rng.bit_generator.state = rng_state
        else:
            rng = np.random.default_rng(42)
        print(f"  Loaded {len(q_table)} states from test-phase checkpoint")
    else:
        q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
        total_episodes = 0
        session_count = 0
        rng = np.random.default_rng(42)

        # Seed from existing training
        if not args.no_seed:
            seed_data = seed_from_existing()
            if seed_data:
                for k, v in seed_data.items():
                    q_table[k] = np.array(v, dtype=np.float64) if isinstance(v, list) else v

    session_count += 1
    print(f"\n{'='*60}")
    print(f"  TEST PHASE SESSION {session_count} | Budget: {args.hours:.2f}h | Prior episodes: {total_episodes}")
    print(f"  Config: max_steps={MAX_STEPS} | walls=ALWAYS | difficulties={DIFFICULTIES}")
    print(f"{'='*60}")

    remaining = session_seconds - (time.time() - t_session_start)

    q_table, rng, total_episodes = train_multi_difficulty(
        q_table, rng, total_episodes,
        time_budget_sec=remaining,
    )

    # Save final checkpoint
    save_checkpoint({
        "q_table": {int(k): (v.tolist() if isinstance(v, np.ndarray) else list(v))
                    for k, v in q_table.items()},
        "total_episodes": total_episodes,
        "session_count": session_count,
        "rng_state": rng.bit_generator.state,
    })

    # Convert to portable Q-table for submission
    merged = {}
    for k, v in q_table.items():
        merged[int(k)] = v.tolist() if isinstance(v, np.ndarray) else list(v)

    zip_name = make_submission_zip(merged, session_count)

    elapsed_total = (time.time() - t_session_start) / 60
    print(f"\n{'='*60}")
    print(f"  TEST PHASE SESSION {session_count} COMPLETE in {elapsed_total:.1f} min")
    print(f"  Total episodes trained: {total_episodes}")
    print(f"  Q-table: {len(merged)} states")
    print(f"  Submission file: {zip_name}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
