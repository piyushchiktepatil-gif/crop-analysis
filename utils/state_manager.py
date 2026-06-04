"""
Persistent state management for the Crop Recommendation project.
Saves and loads arbitrary dictionaries to/from pickle files.
"""

import os
import pickle


def save_state(updates: dict, path: str = "state/project_state.pkl") -> None:
    """
    Merge *updates* into the existing saved state and write back to disk.
    Creates the parent directory and file if they do not exist.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if os.path.exists(path):
        with open(path, "rb") as f:
            state = pickle.load(f)
    else:
        state = {}

    state.update(updates)

    with open(path, "wb") as f:
        pickle.dump(state, f)

    size_kb = os.path.getsize(path) / 1024
    print(f"  [SAVE] {len(updates)} key(s) saved --> {path}  ({size_kb:.1f} KB)")
    print(f"         Total keys in state: {list(state.keys())}")


def load_state(path: str = "state/project_state.pkl") -> dict:
    """
    Load the full project state from disk and return as a dictionary.
    Prints all available keys for quick inspection.
    """
    if not os.path.exists(path):
        print(f"  [WARN] State file not found: {path}")
        return {}

    with open(path, "rb") as f:
        state = pickle.load(f)

    print(f"  [LOAD] Loaded {len(state)} key(s) from {path}")
    print(f"         Available keys: {list(state.keys())}")
    return state
