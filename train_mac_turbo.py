import numpy as np
import pickle
import time
import os
from collections import defaultdict
from obelix import OBELIX

# Configuration for 1.5 - 2 hour run on Mac
TOTAL_EPISODES = 3000  # 1500 without walls, 1500 with walls
MAX_STEPS = 1200       # Reduced from 2000 to double training speed
SAVE_PATH = "q_table_mac_turbo.pkl"
LOG_INTERVAL = 50

ACTIONS = ('L45', 'L22', 'FW', 'R22', 'R45')
NUM_ACTIONS = len(ACTIONS)

def obs_to_key(obs):
    bits = obs.astype(int)
    key = 0
    for b in bits:
        key = (key << 1) | int(b)
    return key

def save_q(q_table, path):
    # Save as list for portability
    q_dict = {int(k): v.tolist() for k, v in q_table.items()}
    with open(path, "wb") as f:
        pickle.dump(q_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

def train(episodes, wall_obstacles, start_q=None):
    if start_q:
        q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64), start_q)
    else:
        q_table = defaultdict(lambda: np.zeros(NUM_ACTIONS, dtype=np.float64))
    
    rng = np.random.default_rng(42)
    env = OBELIX(scaling_factor=5, arena_size=500, max_steps=MAX_STEPS,
                wall_obstacles=wall_obstacles, difficulty=0, seed=42)
    
    eps_start, eps_end = 1.0, 0.05
    eps_decay = int(episodes * 0.8)
    eps_step = (eps_start - eps_end) / max(1, eps_decay)
    
    reward_history = []
    t0 = time.time()
    
    print(f"Starting Training: {episodes} eps | Walls: {wall_obstacles} | MaxSteps: {MAX_STEPS}")
    
    for ep in range(1, episodes + 1):
        obs = env.reset(seed=42 + ep)
        state = obs_to_key(obs)
        epsilon = max(eps_end, eps_start - eps_step * ep)
        total_r = 0
        done = False
        
        while not done:
            if rng.random() < epsilon:
                a = int(rng.integers(0, NUM_ACTIONS))
            else:
                a = int(np.argmax(q_table[state]))
            
            obs_next, reward, done = env.step(ACTIONS[a], render=False)
            ns = obs_to_key(obs_next)
            
            # Q-learning update
            best_next = float(np.max(q_table[ns]))
            td = float(reward) + 0.99 * best_next * (1.0 - float(done)) - q_table[state][a]
            q_table[state][a] += 0.15 * td
            
            state = ns
            total_r += float(reward)
            
        reward_history.append(total_r)
        
        if ep % LOG_INTERVAL == 0:
            avg = np.mean(reward_history[-LOG_INTERVAL:])
            elapsed = time.time() - t0
            eta = (episodes - ep) * (elapsed / ep)
            print(f"Ep {ep:4d}/{episodes} | Avg100: {avg:8.1f} | States: {len(q_table)} | ETA: {eta/60:4.1f}m")
            # Intermediate save
            save_q(q_table, f"checkpoint_mac_{'walls' if wall_obstacles else 'no_walls'}.pkl")

    return q_table

if __name__ == "__main__":
    print("=== MAC TURBO TRAINING STARTED ===")
    t_start = time.time()
    
    # Phase 1: No Walls
    qn = train(1500, False)
    save_q(qn, "q_table_no_walls_mac.pkl")
    
    # Phase 2: With Walls
    qw = train(1500, True)
    save_q(qw, "q_table_walls_mac.pkl")
    
    # Merge
    merged = {}
    for k in set(qn.keys()) | set(qw.keys()):
        if k in qn and k in qw:
            merged[k] = ((np.array(qn[k]) + np.array(qw[k])) / 2.0).tolist()
        elif k in qn:
            merged[k] = qn[k]
        else:
            merged[k] = qw[k]
            
    save_q(merged, SAVE_PATH)
    total_time = (time.time() - t_start) / 60
    print(f"=== MAC TURBO COMPLETE in {total_time:.1f}m ===")
    print(f"Final Q-table saved to: {SAVE_PATH}")
