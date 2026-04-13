"""
Quick Baseline Training for OBELIX (Phase 1 – Static Box).

Lightweight version of train_agent.py designed to run fast on a laptop CPU.
  - 500 episodes (instead of 5000)
  - 1000 max steps (instead of 2000)
  - Faster epsilon decay

Run:
    python train_quick.py

After this finishes, test with:
    python evaluate.py --agent_file agent.py --runs 10 --seed 0 --max_steps 1000 --difficulty 0
"""

import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np

from obelix import OBELIX

# ---------------------------------------------------------------------------
ACTIONS = ("L45", "L22", "FW", "R22", "R45")
NUM_ACTIONS = len(ACTIONS)


def obs_to_key(obs: np.ndarray) -> int:
    bits = obs.astype(int)
    key = 0
    for b in bits:
        key = (key << 1) | int(b)
    return key


# ---------------------------------------------------------------------------

def main():
    # --- Quick baseline hyperparams ---
    EPISODES = 500
    MAX_STEPS = 1000
    ALPHA = 0.15           # slightly higher LR for faster learning
    GAMMA = 0.99
    EPS_START = 1.0
    EPS_END = 0.10
    EPS_DECAY_EPS = 400    # decay over 400 episodes
    SEED = 42
    SAVE_PATH = "q_table.pkl"

    q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
    rng = np.random.default_rng(SEED)

    env = OBELIX(
        scaling_factor=5,
        arena_size=500,
        max_steps=MAX_STEPS,
        wall_obstacles=False,
        difficulty=0,
        box_speed=2,
        seed=SEED,
    )

    eps_step = (EPS_START - EPS_END) / max(1, EPS_DECAY_EPS)

    print(f"Quick baseline: {EPISODES} episodes x {MAX_STEPS} steps")
    print(f"alpha={ALPHA}  gamma={GAMMA}  eps={EPS_START}->{EPS_END}")
    print("-" * 60)

    reward_history = []
    t0 = time.time()

    for ep in range(1, EPISODES + 1):
        obs = env.reset(seed=SEED + ep)
        state = obs_to_key(obs)
        epsilon = max(EPS_END, EPS_START - eps_step * (ep - 1))

        total_reward = 0.0
        done = False

        while not done:
            # epsilon-greedy
            if rng.random() < epsilon:
                a = int(rng.integers(0, NUM_ACTIONS))
            else:
                a = int(np.argmax(q_table[state]))

            obs_next, reward, done = env.step(ACTIONS[a], render=False)
            ns = obs_to_key(obs_next)
            r = float(reward)
            total_reward += r

            # Q-learning update
            best_next = float(np.max(q_table[ns]))
            td = r + GAMMA * best_next * (1.0 - float(done)) - q_table[state][a]
            q_table[state][a] += ALPHA * td

            state = ns

        reward_history.append(total_reward)

        if ep % 50 == 0:
            w = reward_history[-50:]
            elapsed = time.time() - t0
            eps_per_sec = ep / elapsed
            eta = (EPISODES - ep) / eps_per_sec
            print(
                f"Ep {ep:4d}/{EPISODES}  eps={epsilon:.3f}  "
                f"mean50={np.mean(w):8.1f}  "
                f"states={len(q_table):5d}  "
                f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s left]"
            )

    # Save as list for portability
    q_dict = {int(k): v.tolist() for k, v in q_table.items()}
    with open(SAVE_PATH, "wb") as f:
        pickle.dump(q_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.time() - t0
    print("-" * 60)
    print(f"Done in {elapsed:.1f}s  |  States: {len(q_table)}  |  Saved: {SAVE_PATH}")
    print(f"Final 50-ep mean reward: {np.mean(reward_history[-50:]):.1f}")


if __name__ == "__main__":
    main()
