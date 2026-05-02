"""
Train the MLPCommGate from labeled rollout data.

Pipeline
--------
  1. Load all labeled rollout JSONs from a directory.
  2. Build dataset: (state_vec, target_class, weight=|reward|).
     Positive reward → keep actual_action as target.
     Negative reward → target is "suppress" (should have stayed silent).
  3. Train a small PyTorch MLP.
  4. Export weights to .npz for zero-dependency deployment via MLPCommGate.load().

Usage
-----
  python -m learning.train \\
      --rollouts ./rollout_data \\
      --output   ./learning/comm_gate_weights \\
      [--hidden 64] [--lr 1e-3] [--epochs 300] [--batch 32]

Evaluation
----------
  Prints per-epoch loss and accuracy.
  Saves a confusion matrix to <output>_eval.json after training.
"""

import argparse
import json
import os

import numpy as np

DETAIL_LEVELS = ["suppress", "mention", "coords", "full"]
DETAIL_IDX    = {v: i for i, v in enumerate(DETAIL_LEVELS)}


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_dataset(
    rollout_dir: str,
    min_abs_reward: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (X, y, weights) where:
      X:       (N, 12)  float32 state vectors
      y:       (N,)     int32   target class [0=suppress, 1=mention, 2=coords, 3=full]
      weights: (N,)     float32 |reward| for weighted loss
    """
    X_list, y_list, w_list = [], [], []

    for fname in sorted(os.listdir(rollout_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(rollout_dir, fname)
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            print(f"[Train] Skip {fname}: {e}")
            continue

        for ev in data.get("events", []):
            r = ev.get("reward")
            if r is None or abs(r) < min_abs_reward:
                continue

            sv = ev.get("state_vec")
            if not sv or len(sv) != 12:
                continue

            # Target class
            if r >= 0:
                target = DETAIL_IDX.get(ev.get("actual_action", "full"), 3)
            else:
                target = 0   # suppress — this broadcast was harmful

            X_list.append(sv)
            y_list.append(target)
            w_list.append(abs(r))

    if not X_list:
        raise ValueError(f"No usable training events found in {rollout_dir}. "
                         "Run missions with --collect-data first, then reward_labeler.py.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list,  dtype=np.int64)
    w = np.array(w_list,  dtype=np.float32)
    # Normalize weights to [0,1] for stability
    w = w / (w.max() + 1e-8)

    print(f"[Train] Dataset: {len(X)} samples from {rollout_dir}")
    _print_class_dist(y, w)
    return X, y, w


def _print_class_dist(y: np.ndarray, w: np.ndarray) -> None:
    for i, name in enumerate(DETAIL_LEVELS):
        mask = y == i
        print(f"  {name:10s}: {mask.sum():4d} samples  "
              f"avg_weight={w[mask].mean():.3f}" if mask.sum() > 0
              else f"  {name:10s}:    0 samples")


# ── Model definition (PyTorch) ─────────────────────────────────────────────────

def _build_model(state_dim: int = 12, hidden: int = 64):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(state_dim, hidden),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, 4),
    )


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    rollout_dir: str,
    output_path: str,
    hidden:      int   = 64,
    lr:          float = 1e-3,
    epochs:      int   = 300,
    batch_size:  int   = 32,
    val_split:   float = 0.15,
) -> None:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    X, y, w = load_dataset(rollout_dir)
    n = len(X)

    # Train/val split
    rng    = np.random.default_rng(0)
    idx    = rng.permutation(n)
    n_val  = max(1, int(n * val_split))
    val_i, train_i = idx[:n_val], idx[n_val:]

    X_tr, y_tr, w_tr = X[train_i], y[train_i], w[train_i]
    X_va, y_va       = X[val_i],   y[val_i]

    model     = _build_model(state_dim=X.shape[1], hidden=hidden)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_val_acc = 0.0
    best_state   = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm       = np.random.permutation(len(X_tr))
        total_loss = 0.0

        for start in range(0, len(X_tr), batch_size):
            b    = perm[start : start + batch_size]
            xb   = torch.tensor(X_tr[b])
            yb   = torch.tensor(y_tr[b])
            wb   = torch.tensor(w_tr[b])

            optimizer.zero_grad()
            logits = model(xb)
            loss   = (criterion(logits, yb) * wb).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b)

        if epoch % 50 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(torch.tensor(X_va))
                val_preds  = val_logits.argmax(dim=1).numpy()
            val_acc = (val_preds == y_va).mean()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state   = {k: v.clone() for k, v in model.state_dict().items()}

            print(f"[Train] Epoch {epoch:3d}: "
                  f"loss={total_loss/len(X_tr):.4f}  val_acc={val_acc:.2%}")

    # Restore best checkpoint
    if best_state:
        model.load_state_dict(best_state)
    print(f"[Train] Best val accuracy: {best_val_acc:.2%}")

    _export_numpy(model, output_path)
    _save_eval(model, X_va, y_va, output_path)


def _export_numpy(model, path: str) -> None:
    """
    Export PyTorch weights to .npz for zero-dependency deployment via
    MLPCommGate.load().  Transposes weight matrices to match (in, out) convention.
    """
    import torch
    state = model.state_dict()

    # Sequential: layer indices 0, 3, 6 are Linear (0, 1, 2 are Dense, skip Dropout)
    # net.0.weight shape = (hidden, in), net.3.weight = (hidden, hidden), etc.
    # We transpose to (in, out) for our x @ W convention.
    def _w(key): return state[key].detach().numpy().T   # (out, in) → (in, out)
    def _b(key): return state[key].detach().numpy()

    np.savez(
        path,
        w1=_w("0.weight"), b1=_b("0.bias"),
        w2=_w("3.weight"), b2=_b("3.bias"),
        w3=_w("6.weight"), b3=_b("6.bias"),
    )
    fname = path if path.endswith(".npz") else path + ".npz"
    print(f"[Train] Numpy weights exported → {fname}")


def _save_eval(model, X_val: np.ndarray, y_val: np.ndarray, path: str) -> None:
    """Save confusion matrix and per-class accuracy to <path>_eval.json."""
    import torch

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_val)).argmax(dim=1).numpy()

    cm = np.zeros((4, 4), dtype=int)
    for true, pred in zip(y_val, preds):
        cm[true][pred] += 1

    result = {
        "confusion_matrix": cm.tolist(),
        "classes": DETAIL_LEVELS,
        "overall_accuracy": float((preds == y_val).mean()),
        "per_class": {},
    }
    for i, name in enumerate(DETAIL_LEVELS):
        mask = y_val == i
        if mask.sum() > 0:
            result["per_class"][name] = float((preds[mask] == i).mean())

    eval_path = path.rstrip(".npz") + "_eval.json"
    with open(eval_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[Train] Eval results → {eval_path}")
    print(f"[Train] Overall accuracy: {result['overall_accuracy']:.2%}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLPCommGate")
    parser.add_argument("--rollouts", required=True,
                        help="Directory of labeled rollout JSONs")
    parser.add_argument("--output",   required=True,
                        help="Output path for weights (.npz will be added)")
    parser.add_argument("--hidden",   type=int,   default=64)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--epochs",   type=int,   default=300)
    parser.add_argument("--batch",    type=int,   default=32)
    args = parser.parse_args()

    train(
        rollout_dir = args.rollouts,
        output_path = args.output,
        hidden      = args.hidden,
        lr          = args.lr,
        epochs      = args.epochs,
        batch_size  = args.batch,
    )
