"""Train GCN-LSTM on synthetic congestion data."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import networkx as nx
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.models.gcn_lstm import GCNLSTM


def generate_connected_adjacency(num_nodes: int, edge_prob: float = 0.12, seed: int = 42) -> np.ndarray:
    """Generate a connected adjacency matrix."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        graph = nx.erdos_renyi_graph(num_nodes, edge_prob, seed=int(rng.integers(0, 1_000_000)))
        if nx.is_connected(graph):
            return nx.to_numpy_array(graph, dtype=np.float32)

    graph = nx.cycle_graph(num_nodes)
    for _ in range(num_nodes):
        u = int(rng.integers(0, num_nodes))
        v = int(rng.integers(0, num_nodes))
        if u != v:
            graph.add_edge(u, v)
    return nx.to_numpy_array(graph, dtype=np.float32)


def simulate_congestion_features(
    adjacency: np.ndarray,
    hours: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic traffic features and next-step congestion targets."""
    rng = np.random.default_rng(seed)
    num_nodes = adjacency.shape[0]
    degree = adjacency.sum(axis=1, keepdims=True)
    neighbor_influence = adjacency / np.clip(degree, 1.0, None)

    features = np.zeros((hours, num_nodes, 4), dtype=np.float32)
    congestion = np.zeros((hours, num_nodes), dtype=np.float32)

    node_bias = rng.uniform(0.05, 0.18, size=(num_nodes,))
    history = rng.uniform(0.18, 0.34, size=(num_nodes,))

    for t in range(hours):
        hour = t % 24
        sin_h = np.sin(2 * np.pi * hour / 24)
        cos_h = np.cos(2 * np.pi * hour / 24)
        rush = 0.28 if hour in {8, 9, 10, 17, 18, 19, 20} else 0.06

        density = np.clip(
            0.2 + node_bias + rush + rng.normal(0.0, 0.04, size=(num_nodes,)),
            0.0,
            1.0,
        )
        spatial = neighbor_influence @ history
        current = np.clip(
            0.18 + 0.45 * density + 0.25 * history + 0.12 * spatial + rng.normal(0.0, 0.02, size=(num_nodes,)),
            0.0,
            1.0,
        )

        features[t, :, 0] = density
        features[t, :, 1] = history
        features[t, :, 2] = sin_h
        features[t, :, 3] = cos_h
        congestion[t] = current
        history = current

    return features, congestion


def build_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    time_steps: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sequence samples and next-step congestion targets."""
    total_steps = features.shape[0]
    sample_count = total_steps - time_steps
    x = np.zeros((sample_count, time_steps, features.shape[1], features.shape[2]), dtype=np.float32)
    y = np.zeros((sample_count, features.shape[1]), dtype=np.float32)

    for index in range(sample_count):
        x[index] = features[index : index + time_steps]
        y[index] = targets[index + time_steps]

    return x, y


def main() -> None:
    """Train and save the hybrid GCN-LSTM model checkpoint."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    num_nodes = 36
    time_steps = 12
    hours = 21 * 24
    epochs = 10
    batch_size = 24

    project_root = Path(__file__).resolve().parents[2]
    model_dir = project_root / "data" / "models"

    adjacency = generate_connected_adjacency(num_nodes=num_nodes)
    np.save(model_dir / "adjacency.npy", adjacency)

    features, targets = simulate_congestion_features(adjacency=adjacency, hours=hours)
    x_np, y_np = build_dataset(features, targets, time_steps=time_steps)

    dataset = TensorDataset(
        torch.tensor(x_np, dtype=torch.float32),
        torch.tensor(y_np, dtype=torch.float32),
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    adjacency_tensor = torch.tensor(adjacency, dtype=torch.float32)
    model = GCNLSTM(
        in_features=4,
        gcn_hidden=24,
        lstm_hidden=32,
        num_nodes=num_nodes,
        adjacency=adjacency_tensor,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(dataloader))
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.6f}")

    checkpoint = {
        "config": {
            "in_features": 4,
            "gcn_hidden": 24,
            "lstm_hidden": 32,
        },
        "model_state": {
            key: value
            for key, value in model.state_dict().items()
            if key != "adj_norm"
        },
    }
    model_path = model_dir / "gcn_lstm_model.pth"
    torch.save(checkpoint, model_path)
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
