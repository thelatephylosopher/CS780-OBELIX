"""
Submission agent for OBELIX – Tabular Q-Learning (Test Phase).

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

# Persistent state for the heuristic to break oscillation loops.
_heuristic_turn_direction: Optional[str] = None
_heuristic_turn_steps: int = 0

def _heuristic_action(obs: np.ndarray, rng: np.random.Generator) -> str:
    """
    Sensor-reactive fallback used when the Q-table has no entry for a state.

    Observation layout (18 bits):
      obs[0:8]  = sonar NEAR bits (8 sensors: LL, LR, FL, FLC, FRC, FR, RL, RR)
      obs[8:16] = sonar FAR  bits (same 8 sensors)
      obs[16]   = IR sensor (box directly ahead, very close)
      obs[17]   = stuck_flag (robot stuck against wall/boundary)

    Sonar sensor positions by index:
      0,1 = left side (near), 8,9 = left side (far)
      2,3,4,5 = forward (near), 10,11,12,13 = forward (far)
      6,7 = right side (near), 14,15 = right side (far)

    CRITICAL: When stuck_flag=1 and forward sensors are active, the robot
    is pushing against a wall (possibly with the box). It MUST turn away
    to avoid the catastrophic -200 penalty per step.
    """
    global _heuristic_turn_direction, _heuristic_turn_steps

    stuck = int(obs[17])
    ir = int(obs[16])

    # Sonar groupings
    left_near = np.any(obs[0:2] > 0)
    forward_near = np.any(obs[2:6] > 0)
    right_near = np.any(obs[6:8] > 0)

    left_far = np.any(obs[8:10] > 0)
    forward_far = np.any(obs[10:14] > 0)
    right_far = np.any(obs[14:16] > 0)

    left_active = left_near or left_far
    forward_active = forward_near or forward_far or ir
    right_active = right_near or right_far

    # ── STUCK HANDLING (highest priority) ──
    # stuck_flag=1 means the robot is pressed against a wall or boundary.
    # Every step while stuck = -200 penalty. We MUST turn away aggressively.
    if stuck:
        # If we're in a committed turn sequence, continue it
        if _heuristic_turn_steps > 0:
            _heuristic_turn_steps -= 1
            return _heuristic_turn_direction

        # Choose turn direction based on sensor hints
        left_weight = int(left_near) * 2 + int(left_far)
        right_weight = int(right_near) * 2 + int(right_far)

        if left_weight > right_weight:
            # More stuff on left → turn right (away from left wall)
            turn = "R45"
        elif right_weight > left_weight:
            # More stuff on right → turn left (away from right wall)
            turn = "L45"
        else:
            # No directional hint → pick a random direction and commit
            turn = rng.choice(["L45", "R45"])

        # Commit to 2-3 turns in this direction to actually clear the wall
        _heuristic_turn_direction = turn
        _heuristic_turn_steps = int(rng.integers(1, 4))
        _heuristic_turn_steps -= 1
        return turn

    # Reset turn commitment when not stuck
    _heuristic_turn_steps = 0
    _heuristic_turn_direction = None

    # ── NORMAL SENSOR-REACTIVE POLICY ──

    if ir:
        # Box detected by IR (very close and centered) → move forward to attach
        return "FW"

    if forward_near:
        # Something close in front → move forward
        return "FW"

    if forward_far:
        # Something far in front → move forward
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
