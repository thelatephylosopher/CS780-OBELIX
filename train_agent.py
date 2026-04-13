"""
Tabular Q-Learning Training Script for OBELIX (Phase 1 – Static Box).

Trains a Q-table over the 18-bit binary observation space (2^18 states)
using epsilon-greedy Q-learning.

Usage:
    python train_agent.py --episodes 5000 --max_steps 2000
    python train_agent.py --episodes 5000 --max_steps 2000 --wall_obstacles

Saves the trained Q-table to q_table.pkl.
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

from obelix import OBELIX

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
NUM_ACTIONS = len(ACTIONS)


def obs_to_key(obs: np.ndarray) -> int:
    """Convert the 18-bit binary observation to a unique integer key."""
    bits = obs.astype(int)
    key = 0
    for b in bits:
        key = (key << 1) | int(b)
    return key


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    episodes: int = 5000,
    max_steps: int = 2000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_episodes: int = 4000,
    scaling_factor: int = 5,
    arena_size: int = 500,
    wall_obstacles: bool = False,
    difficulty: int = 0,
    box_speed: int = 2,
    save_path: str = "q_table.pkl",
    seed: int = 42,
):
    """Train a tabular Q-learning agent on the OBELIX environment."""

    # Q-table as a dictionary: key -> array of shape (NUM_ACTIONS,)
    q_table: dict = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))

    rng = np.random.default_rng(seed)

    env = OBELIX(
        scaling_factor=scaling_factor,
        arena_size=arena_size,
        max_steps=max_steps,
        wall_obstacles=wall_obstacles,
        difficulty=difficulty,
        box_speed=box_speed,
        seed=seed,
    )

    # Epsilon schedule: linear decay
    epsilon_step = (epsilon_start - epsilon_end) / max(1, epsilon_decay_episodes)

    reward_history = []
    best_mean = -float("inf")

    print(f"Training for {episodes} episodes  |  max_steps={max_steps}  |  "
          f"wall_obstacles={wall_obstacles}  |  difficulty={difficulty}")
    print(f"alpha={alpha}  gamma={gamma}  eps={epsilon_start}->{epsilon_end} over {epsilon_decay_episodes} eps")
    print("-" * 70)

    for ep in range(1, episodes + 1):
        ep_seed = seed + ep
        obs = env.reset(seed=ep_seed)
        state = obs_to_key(obs)

        epsilon = max(epsilon_end, epsilon_start - epsilon_step * (ep - 1))

        total_reward = 0.0
        done = False
        step_count = 0

        while not done:
            # Epsilon-greedy action selection
            if rng.random() < epsilon:
                action_idx = int(rng.integers(0, NUM_ACTIONS))
            else:
                action_idx = int(np.argmax(q_table[state]))

            action = ACTIONS[action_idx]

            # Take step
            obs_next, reward, done = env.step(action, render=False)
            next_state = obs_to_key(obs_next)

            reward_float = float(reward)
            total_reward += reward_float

            # Q-learning update
            best_next = float(np.max(q_table[next_state]))
            td_target = reward_float + gamma * best_next * (1.0 - float(done))
            td_error = td_target - q_table[state][action_idx]
            q_table[state][action_idx] += alpha * td_error

            state = next_state
            step_count += 1

            if step_count >= max_steps:
                break

        reward_history.append(total_reward)

        # Logging
        if ep % 100 == 0:
            window = reward_history[-100:]
            mean_r = np.mean(window)
            std_r = np.std(window)
            if mean_r > best_mean:
                best_mean = mean_r
            print(
                f"Episode {ep:5d}/{episodes}  |  eps={epsilon:.4f}  |  "
                f"mean_100={mean_r:9.1f}  std_100={std_r:8.1f}  |  "
                f"best_mean_100={best_mean:9.1f}  |  Q-states={len(q_table)}"
            )

    # Save Q-table as a regular dict of lists for portability (NumPy version compatibility)
    q_dict = {int(k): v.tolist() for k, v in q_table.items()}
    with open(save_path, "wb") as f:
        pickle.dump(q_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("-" * 70)
    print(f"Training complete. Q-table saved to {save_path}")
    print(f"Total unique states visited: {len(q_dict)}")
    print(f"Final 100-episode mean reward: {np.mean(reward_history[-100:]):.1f}")

    return q_dict, reward_history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train tabular Q-learning for OBELIX")
    parser.add_argument("--episodes", type=int, default=5000, help="Number of training episodes")
    parser.add_argument("--max_steps", type=int, default=2000, help="Max steps per episode")
    parser.add_argument("--alpha", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Starting epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.05, help="Final epsilon")
    parser.add_argument("--epsilon_decay_episodes", type=int, default=4000, help="Episodes over which to decay epsilon")
    parser.add_argument("--scaling_factor", type=int, default=5)
    parser.add_argument("--arena_size", type=int, default=500)
    parser.add_argument("--wall_obstacles", action="store_true")
    parser.add_argument("--difficulty", type=int, default=0)
    parser.add_argument("--box_speed", type=int, default=2)
    parser.add_argument("--save_path", type=str, default="q_table.pkl")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train(
        episodes=args.episodes,
        max_steps=args.max_steps,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_episodes=args.epsilon_decay_episodes,
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        wall_obstacles=args.wall_obstacles,
        difficulty=args.difficulty,
        box_speed=args.box_speed,
        save_path=args.save_path,
        seed=args.seed,
    )
