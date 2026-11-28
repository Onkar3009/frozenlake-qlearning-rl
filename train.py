"""Train the default deterministic agent and save its policy and evaluation metrics."""
import json
import numpy as np
from src.rl_pipeline import MODELS, compare

if __name__ == "__main__":
    q,metrics = compare()
    MODELS.mkdir(exist_ok=True)
    np.save(MODELS/"q_table.npy",q)
    (MODELS/"rl_metrics.json").write_text(json.dumps(metrics))
    print("Trained success rate:",metrics["trained_success"])
