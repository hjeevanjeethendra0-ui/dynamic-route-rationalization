"""Inference helper for loading GCNLSTM model and predicting congestion."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from ml.models.gcn_lstm import GCNLSTM


class Predictor:
    """Loads a trained model lazily and returns node-level congestion predictions."""

    def __init__(
        self,
        model_path: str | Path,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device or "cpu")
        self.checkpoint: Optional[dict] = None
        self.model: Optional[GCNLSTM] = None
        self.num_nodes: Optional[int] = None

    def _load_checkpoint(self) -> dict:
        if self.checkpoint is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "Model checkpoint missing. Run training first: python -m ml.training.train"
                )
            checkpoint = torch.load(self.model_path, map_location=self.device)
            if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
                raise RuntimeError(
                    "Unsupported checkpoint format. Re-run training to generate the hybrid model."
                )
            self.checkpoint = checkpoint
        return self.checkpoint

    def _ensure_model(self, adjacency: np.ndarray) -> None:
        checkpoint = self._load_checkpoint()
        num_nodes = int(adjacency.shape[0])
        if self.model is not None and self.num_nodes == num_nodes:
            return

        config = checkpoint.get("config", {})
        adjacency_tensor = torch.tensor(adjacency, dtype=torch.float32, device=self.device)
        self.model = GCNLSTM(
            in_features=int(config.get("in_features", 4)),
            gcn_hidden=int(config.get("gcn_hidden", 24)),
            lstm_hidden=int(config.get("lstm_hidden", 32)),
            num_nodes=num_nodes,
            adjacency=adjacency_tensor,
        ).to(self.device)
        self.model.load_state_dict(checkpoint.get("model_state", {}), strict=False)
        self.model.eval()
        self.num_nodes = num_nodes

    def predict_all(self, recent_sequence: np.ndarray, adjacency: np.ndarray) -> Dict[int, float]:
        """Predict next-step congestion for all nodes."""
        if recent_sequence.ndim != 3:
            raise ValueError("recent_sequence must have shape (time_steps, nodes, features).")
        if adjacency.ndim != 2:
            raise ValueError("adjacency must be a 2D matrix.")
        if adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("adjacency must be square.")
        if recent_sequence.shape[1] != adjacency.shape[0]:
            raise ValueError("Sequence node count must match adjacency size.")

        self._ensure_model(adjacency)
        if self.model is None:
            raise RuntimeError("Predictor model is not loaded.")

        tensor = torch.tensor(recent_sequence, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            pred = self.model(tensor).squeeze(0).cpu().numpy()

        return {
            idx: float(min(1.0, max(0.0, value)))
            for idx, value in enumerate(pred)
        }

    def predict_for_nodes(
        self,
        recent_sequence: np.ndarray,
        adjacency: np.ndarray,
        node_indices: Iterable[int],
    ) -> Dict[int, float]:
        """Predict congestion for selected node indices."""
        all_preds = self.predict_all(recent_sequence, adjacency)
        return {idx: all_preds[idx] for idx in node_indices if idx in all_preds}

    def predict_graph_traffic(
        self,
        graph: nx.Graph,
        time_features: Dict[str, float | str],
        node_states: Optional[Dict[int, Dict[str, float]]] = None,
        time_steps: int = 12,
        recent_sequence: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
        """Predict node congestion and derive edge traffic factors for the graph."""
        adjacency = nx.to_numpy_array(graph, dtype=np.float32)
        if recent_sequence is None:
            recent_sequence = self._build_sequence_from_graph(
                graph=graph,
                time_features=time_features,
                node_states=node_states,
                time_steps=time_steps,
            )
        node_predictions = self.predict_all(recent_sequence, adjacency)
        edge_predictions = self._edge_predictions(graph, node_predictions)
        return node_predictions, edge_predictions

    def _build_sequence_from_graph(
        self,
        graph: nx.Graph,
        time_features: Dict[str, float | str],
        node_states: Optional[Dict[int, Dict[str, float]]],
        time_steps: int,
    ) -> np.ndarray:
        """Build model input of shape (time_steps, nodes, features=4)."""
        num_nodes = graph.number_of_nodes()
        sequence = np.zeros((time_steps, num_nodes, 4), dtype=np.float32)
        timestamp = self._resolve_timestamp(time_features).replace(minute=0, second=0, microsecond=0)

        for step in range(time_steps):
            current_time = timestamp - timedelta(hours=(time_steps - 1 - step))
            hour = current_time.hour
            rush_factor = 0.18 if hour in {8, 9, 10, 17, 18, 19, 20} else 0.04
            sin_h = np.sin(2 * np.pi * hour / 24)
            cos_h = np.cos(2 * np.pi * hour / 24)

            for node in range(num_nodes):
                state = (
                    node_states.get(node, self._default_node_state(graph, node))
                    if node_states is not None
                    else self._default_node_state(graph, node)
                )
                historical = float(state["historical_traffic"])
                live_congestion = float(state["live_congestion"])
                density = float(state["vehicle_density"])
                trend = 0.02 * (step / max(time_steps - 1, 1))
                sequence[step, node, 0] = np.clip(density + rush_factor + trend, 0.0, 1.0)
                sequence[step, node, 1] = np.clip(historical + rush_factor / 2, 0.0, 1.0)
                sequence[step, node, 2] = sin_h
                sequence[step, node, 3] = cos_h * (0.6 + live_congestion)

        return sequence

    def _resolve_timestamp(self, time_features: Dict[str, float | str]) -> datetime:
        raw_timestamp = time_features.get("timestamp")
        if isinstance(raw_timestamp, datetime):
            return raw_timestamp
        if isinstance(raw_timestamp, str):
            return datetime.fromisoformat(raw_timestamp)
        return datetime.utcnow()

    def _default_node_state(self, graph: nx.Graph, node: int) -> Dict[str, float]:
        edge_data = [graph[node][neighbor] for neighbor in graph.neighbors(node)]
        if not edge_data:
            return {
                "vehicle_density": 0.25,
                "historical_traffic": 0.25,
                "live_congestion": 0.25,
            }

        live_congestion = sum(float(edge.get("base_congestion", 0.25)) for edge in edge_data) / len(edge_data)
        historical_traffic = (
            sum(float(edge.get("historical_traffic", 0.25)) for edge in edge_data) / len(edge_data)
        )
        return {
            "vehicle_density": min(1.0, 0.25 + live_congestion * 0.75),
            "historical_traffic": historical_traffic,
            "live_congestion": min(1.0, max(0.0, live_congestion)),
        }

    def _edge_predictions(
        self,
        graph: nx.Graph,
        node_predictions: Dict[int, float],
    ) -> Dict[Tuple[int, int], float]:
        edge_predictions: Dict[Tuple[int, int], float] = {}
        for u, v, data in graph.edges(data=True):
            base_congestion = float(data.get("base_congestion", 0.25))
            traffic_factor = (
                node_predictions.get(int(u), base_congestion)
                + node_predictions.get(int(v), base_congestion)
            ) / 2
            edge_predictions[(int(u), int(v))] = float(min(1.0, max(0.0, traffic_factor)))

        return edge_predictions


TrafficPredictor = Predictor
