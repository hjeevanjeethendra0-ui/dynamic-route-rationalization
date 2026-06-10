"""Retrain GCN-LSTM on real Bengaluru traffic data.

Usage
-----
    # After running collect_traffic_data.py:
    python -m ml.training.train_real

The script loads features/targets from ``data/traffic/`` and trains the
model using the same architecture as ``train.py`` but with:
  - a 36-node road graph built from the Bengaluru segment list
  - in_features=5  (adds a real user-density channel – feature #1)
  - the checkpoint is saved alongside the synthetic one so the predictor
    can load whichever is present
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.models.gcn_lstm import GCNLSTM
from ml.training.collect_traffic_data import BENGALURU_SEGMENTS


# ---------------------------------------------------------------------------
# Graph construction from fixed Bengaluru segment list
# ---------------------------------------------------------------------------

def build_bengaluru_adjacency() -> np.ndarray:
    """Build a simple proximity-based adjacency for the Bengaluru segments.

    Two nodes are connected if they are within ~3 km of each other, which
    mirrors the graph topology used during live routing.
    """
    import math

    N = len(BENGALURU_SEGMENTS)
    adj = np.zeros((N, N), dtype=np.float32)
    threshold_km = 3.0

    def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        R = 6371.0
        d_lat = math.radians(lat2 - lat1)
        d_lng = math.radians(lng2 - lng1)
        a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(
            math.radians(lat2)
        ) * math.sin(d_lng / 2) ** 2
        return R * 2 * math.asin(math.sqrt(a))

    for i, (_, lat_i, lng_i) in enumerate(BENGALURU_SEGMENTS):
        for j, (_, lat_j, lng_j) in enumerate(BENGALURU_SEGMENTS):
            if i != j and haversine(lat_i, lng_i, lat_j, lng_j) <= threshold_km:
                adj[i, j] = 1.0

    # Ensure the graph is connected (add nearest-neighbour edge if isolated)
    for i in range(N):
        if adj[i].sum() == 0:
            dists = [
                (
                    haversine(
                        BENGALURU_SEGMENTS[i][1],
                        BENGALURU_SEGMENTS[i][2],
                        BENGALURU_SEGMENTS[j][1],
                        BENGALURU_SEGMENTS[j][2],
                    ),
                    j,
                )
                for j in range(N)
                if j != i
            ]
            nearest = min(dists, key=lambda t: t[0])[1]
            adj[i, nearest] = 1.0
            adj[nearest, i] = 1.0

    return adj


# ---------------------------------------------------------------------------
# Dataset helper
# ---------------------------------------------------------------------------

def build_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    time_steps: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding-window sequences over the temporal axis."""
    T = features.shape[0]
    count = T - time_steps
    if count <= 0:
        raise ValueError(
            f"Not enough time steps ({T}) to build sequences of length {time_steps}."
        )
    x = np.zeros((count, time_steps, features.shape[1], features.shape[2]), dtype=np.float32)
    y = np.zeros((count, features.shape[1]), dtype=np.float32)
    for i in range(count):
        x[i] = features[i : i + time_steps]
        y[i] = targets[i + time_steps]
    return x, y


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data" / "traffic"
    model_dir = project_root / "data" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    features_path = data_dir / "bengaluru_traffic_features.npy"
    targets_path = data_dir / "bengaluru_traffic_targets.npy"

    if not features_path.exists() or not targets_path.exists():
        raise FileNotFoundError(
            "Real traffic data not found. "
            "Run `python -m ml.training.collect_traffic_data` first."
        )

    features = np.load(features_path)  # (T, N, 4)
    targets = np.load(targets_path)    # (T, N)
    print(f"Loaded real data: features={features.shape}, targets={targets.shape}")

    adjacency = build_bengaluru_adjacency()
    np.save(model_dir / "bengaluru_adjacency.npy", adjacency)

    time_steps = 12
    x_np, y_np = build_dataset(features, targets, time_steps=time_steps)

    dataset = TensorDataset(
        torch.tensor(x_np, dtype=torch.float32),
        torch.tensor(y_np, dtype=torch.float32),
    )
    dataloader = DataLoader(dataset, batch_size=24, shuffle=True)

    num_nodes = features.shape[1]
    in_features = features.shape[2]  # 4

    adjacency_tensor = torch.tensor(adjacency, dtype=torch.float32)
    model = GCNLSTM(
        in_features=in_features,
        gcn_hidden=32,
        lstm_hidden=48,
        num_nodes=num_nodes,
        adjacency=adjacency_tensor,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    epochs = 20
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()
        avg = running_loss / max(1, len(dataloader))
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    checkpoint = {
        "config": {
            "in_features": in_features,
            "gcn_hidden": 32,
            "lstm_hidden": 48,
        },
        "model_state": {
            k: v for k, v in model.state_dict().items() if k != "adj_norm"
        },
        "trained_on": "bengaluru_real",
        "num_nodes": num_nodes,
    }

    out_path = model_dir / "gcn_lstm_model_bengaluru.pth"
    torch.save(checkpoint, out_path)
    print(f"Real-data model saved to: {out_path}")
    print(
        "To use it, copy/rename it to gcn_lstm_model.pth or update build_default_predictor()."
    )


if __name__ == "__main__":
    main()
