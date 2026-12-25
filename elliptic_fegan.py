"""A transaction-node adaptation of the project's FeGAN graph-attention idea.

Unlike the crop-image FeGAN, this model emits one prediction per transaction
node. It uses only PyTorch so the existing app dependencies stay unchanged.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, heads: int = 4, concat: bool = True, dropout: float = 0.2):
        super().__init__()
        self.heads = heads
        self.output_dim = output_dim
        self.concat = concat
        self.dropout = dropout
        self.projection = nn.Linear(input_dim, heads * output_dim, bias=False)
        self.attn_source = nn.Parameter(torch.empty(heads, output_dim))
        self.attn_target = nn.Parameter(torch.empty(heads, output_dim))
        self.bias = nn.Parameter(torch.zeros(heads * output_dim if concat else output_dim))
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attn_source)
        nn.init.xavier_uniform_(self.attn_target)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        node_count = x.shape[0]
        # Self edges keep isolated transactions representable.
        self_nodes = torch.arange(node_count, device=x.device)
        source = torch.cat((edge_index[0], self_nodes))
        target = torch.cat((edge_index[1], self_nodes))
        projected = self.projection(x).view(node_count, self.heads, self.output_dim)
        scores = (
            projected[source] * self.attn_source
        ).sum(-1) + (projected[target] * self.attn_target).sum(-1)
        scores = F.leaky_relu(scores, negative_slope=0.2)

        # Stable softmax independently for every destination node and head.
        expanded_target = target[:, None].expand(-1, self.heads)
        maxima = torch.full((node_count, self.heads), -torch.inf, device=x.device, dtype=scores.dtype)
        maxima.scatter_reduce_(0, expanded_target, scores, reduce="amax", include_self=True)
        exponentials = torch.exp(scores - maxima[target])
        denominators = torch.zeros((node_count, self.heads), device=x.device, dtype=scores.dtype)
        denominators.index_add_(0, target, exponentials)
        attention = exponentials / denominators[target].clamp_min(1e-12)
        attention = F.dropout(attention, p=self.dropout, training=self.training)

        messages = projected[source] * attention.unsqueeze(-1)
        aggregated = torch.zeros((node_count, self.heads, self.output_dim), device=x.device, dtype=x.dtype)
        aggregated.index_add_(0, target, messages)
        if self.concat:
            return aggregated.reshape(node_count, -1) + self.bias
        return aggregated.mean(dim=1) + self.bias


class EllipticFeGAN(nn.Module):
    """GAT node classifier for the Elliptic transaction graph (2 labels)."""

    def __init__(self, input_dim: int = 58, hidden_dim: int = 16, heads: int = 4):
        super().__init__()
        embedding_dim = hidden_dim * heads
        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ELU(),
        )
        self.gat1 = GraphAttentionLayer(embedding_dim, hidden_dim, heads=heads)
        self.gat2 = GraphAttentionLayer(embedding_dim, hidden_dim, heads=heads)
        self.gat3 = GraphAttentionLayer(embedding_dim, hidden_dim, heads=1, concat=False)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim + hidden_dim, embedding_dim),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, 2),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        node_features = F.dropout(self.feature_encoder(x), p=0.3, training=self.training)
        graph_features = F.elu(self.gat1(node_features, edge_index))
        graph_features = F.dropout(graph_features, p=0.3, training=self.training)
        graph_features = F.elu(self.gat2(graph_features, edge_index))
        graph_features = F.elu(self.gat3(graph_features, edge_index))
        return self.classifier(torch.cat((node_features, graph_features), dim=-1))
