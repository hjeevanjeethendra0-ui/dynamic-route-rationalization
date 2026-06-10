"""GCN-LSTM model for next-step congestion prediction."""

from __future__ import annotations

import torch
from torch import nn


class GCNLayer(nn.Module):
    """Simple GCN layer: ReLU(D^-1/2 A D^-1/2 X W)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * 0.1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """Apply graph convolution.

        Args:
            x: Tensor of shape (batch, nodes, in_features)
            adj_norm: Tensor of shape (nodes, nodes)

        Returns:
            Tensor of shape (batch, nodes, out_features)
        """
        support = torch.matmul(x, self.weight)
        out = torch.einsum("ij,bjk->bik", adj_norm, support)
        return torch.relu(out)


class GCNLSTM(nn.Module):
    """GCN over each time step followed by node-wise LSTM forecasting."""

    def __init__(
        self,
        in_features: int,
        gcn_hidden: int,
        lstm_hidden: int,
        num_nodes: int,
        adjacency: torch.Tensor,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.gcn = GCNLayer(in_features, gcn_hidden)
        self.lstm = nn.LSTM(input_size=gcn_hidden, hidden_size=lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, 1)

        adj_norm = self.normalize_adjacency(adjacency)
        self.register_buffer("adj_norm", adj_norm)

    @staticmethod
    def normalize_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
        """Compute D^-1/2 (A + I) D^-1/2."""
        adjacency = adjacency.float()
        eye = torch.eye(adjacency.shape[0], device=adjacency.device)
        a_hat = adjacency + eye
        degree = torch.sum(a_hat, dim=1)
        degree_inv_sqrt = torch.pow(degree.clamp(min=1e-8), -0.5)
        d_inv_sqrt = torch.diag(degree_inv_sqrt)
        return d_inv_sqrt @ a_hat @ d_inv_sqrt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor (batch, time_steps, nodes, features)

        Returns:
            Tensor (batch, nodes) with predicted next-step congestion per node.
        """
        batch_size, time_steps, num_nodes, _ = x.shape
        if num_nodes != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {num_nodes}.")

        gcn_sequence = []
        for t in range(time_steps):
            h_t = self.gcn(x[:, t, :, :], self.adj_norm)
            gcn_sequence.append(h_t)

        h_seq = torch.stack(gcn_sequence, dim=1)
        h_seq = h_seq.permute(0, 2, 1, 3).contiguous()
        h_seq = h_seq.view(batch_size * num_nodes, time_steps, -1)

        lstm_out, _ = self.lstm(h_seq)
        last_hidden = lstm_out[:, -1, :]
        pred = torch.sigmoid(self.fc(last_hidden)).view(batch_size, num_nodes)
        return pred
