"""
Submission agent for OBELIX – Tabular Q-Learning (Phase 1).

Loads a pre-trained Q-table from q_table.pkl and selects actions greedily.
Falls back to a sensor-reactive heuristic for unseen states.

The evaluator will import this file and call `policy(obs, rng)`.
"""

import os
import pickle
from typing import Dict, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")
NUM_ACTIONS = len(ACTIONS)

# ---------------------------------------------------------------------------
# Q-table loading  (lazy, loaded once on first call)
# ---------------------------------------------------------------------------

_Q_TABLE: Optional[Dict[int, np.ndarray]] = None


def _load_q_table() -> Dict[int, np.ndarray]:
    """Load the Q-table from the pickle file in the same directory."""
    global _Q_TABLE
    if _Q_TABLE is not None:
        return _Q_TABLE

    submission_dir = os.path.dirname(os.path.abspath(__file__))
    q_path = os.path.join(submission_dir, "q_table.pkl")

    if not os.path.exists(q_path):
        print(f"[WARN] Q-table not found at {q_path}; using heuristic only.")
        _Q_TABLE = {}
        return _Q_TABLE

    with open(q_path, "rb") as f:
        _Q_TABLE = pickle.load(f)

    print(f"[INFO] Loaded Q-table with {len(_Q_TABLE)} states from {q_path}")
    return _Q_TABLE


def obs_to_key(obs: np.ndarray) -> int:
    """Convert the 18-bit binary observation to a unique integer key."""
    bits = obs.astype(int)
    key = 0
    for b in bits:
        key = (key << 1) | int(b)
    return key


# ---------------------------------------------------------------------------
# Heuristic fallback for unseen states
# ---------------------------------------------------------------------------

def _heuristic_action(obs: np.ndarray, rng: np.random.Generator) -> str:
    """
    Simple sensor-reactive fallback used when the Q-table has no entry.

    Strategy:
      - If attached to box (obs[17] == 1): move forward to push to boundary.
        If stuck, turn to try to get un-stuck.
      - If IR sensor fires (obs[16] == 1): move forward to reach the box.
      - If any forward sensor fires: move forward.
      - If left sensors fire: turn left.
      - If right sensors fire: turn right.
      - Otherwise: random exploration biased forward.
    """
    attached = int(obs[17])
    ir = int(obs[16])
    stuck = attached  # obs[17] doubles as stuck when in push mode? No, obs[17] is attachment

    # Sonar layout:  indices 0-3 = left (near/far pairs), 4-11 = forward (near/far pairs), 12-15 = right (near/far pairs)
    left_sensors = obs[0:4]
    forward_sensors = obs[4:12]
    right_sensors = obs[12:16]

    left_active = np.any(left_sensors > 0)
    forward_active = np.any(forward_sensors > 0)
    right_active = np.any(right_sensors > 0)

    if ir:
        # Box is right in front – go forward
        return "FW"

    if forward_active:
        return "FW"

    if left_active and not right_active:
        return "L22"

    if right_active and not left_active:
        return "R22"

    if left_active and right_active:
        return "FW"

    # Nothing detected – random exploration biased forward
    probs = np.array([0.10, 0.15, 0.50, 0.15, 0.10], dtype=float)
    return ACTIONS[int(rng.choice(NUM_ACTIONS, p=probs))]


# ---------------------------------------------------------------------------
# Policy (public interface – called by the evaluator)
# ---------------------------------------------------------------------------

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Return one action for the current observation."""
    q_table = _load_q_table()
    state = obs_to_key(obs)

    if state in q_table:
        q_values = q_table[state]
        return ACTIONS[int(np.argmax(q_values))]
    else:
        # Unseen state – use heuristic
        return _heuristic_action(obs, rng)
