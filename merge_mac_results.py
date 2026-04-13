import pickle
import numpy as np

def merge():
    print("Loading component Q-tables...")
    with open("q_table_no_walls_mac.pkl", "rb") as f:
        qn = pickle.load(f)
    with open("q_table_walls_mac.pkl", "rb") as f:
        qw = pickle.load(f)
    
    print(f"Merging {len(qn)} no-wall states and {len(qw)} wall states...")
    merged = {}
    all_keys = set(qn.keys()) | set(qw.keys())
    
    for k in all_keys:
        # Note: qn and qw items are already lists of 5 floats from save_q
        if k in qn and k in qw:
            merged[k] = ((np.array(qn[k]) + np.array(qw[k])) / 2.0).tolist()
        elif k in qn:
            merged[k] = qn[k]
        else:
            merged[k] = qw[k]
            
    save_path = "q_table_mac_turbo.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(merged, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    print(f"DONE! Final merged table saved to {save_path} with {len(merged)} states.")

if __name__ == "__main__":
    merge()
