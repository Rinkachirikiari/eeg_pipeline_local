from abc import ABC

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool, GATConv


class SpatialDecoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads=4, dropout=0.6):
        super(SpatialDecoder, self).__init__()

        self.pre_transform = nn.Linear(in_channels, hidden_channels)

        self.convs = nn.ModuleList()
        self.activations = nn.ModuleList()

        self.convs.append(
            GATConv(hidden_channels, hidden_channels, heads=heads, concat=True, dropout=dropout, add_self_loops=False)
        )
        self.activations.append(nn.ReLU())

        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True, dropout=dropout, add_self_loops=False)
            )
            self.activations.append(nn.ReLU())

        self.convs.append(
            GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout, add_self_loops=False)
        )
        self.activations.append(nn.ReLU())

        self.pool = global_mean_pool

    def forward(self, edge_index, x, batch):
        batch_size, num_nodes, in_channels = x.shape
        x = x.view(-1, in_channels)
        x = self.pre_transform(x)

        for conv, activation in zip(self.convs, self.activations):
            x = conv(x, edge_index)
            x = activation(x)

        x = self.pool(x, batch)
        return x
