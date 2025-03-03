import torch
from torch import nn

from models.GGN.connectivity_graph_generator import ConnectivityGraphGenerator
from models.GGN.spatial_decoder import SpatialDecoder
from models.GGN.temporal_cnn import TemporalCNN
from models.GGN.temporal_encoder import TemporalEncoder
from models.GGN.classifier import GGNClassifier


class GGN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GGN, self).__init__()
        self.in_channels = in_channels
        # 1065 is num of electrodes + num of time points
        self.connectivity_graph = ConnectivityGraphGenerator(1065, hidden_channels, out_channels)
        self.temporal_encoder = TemporalEncoder(1001, 128, 2)
        self.temporal_cnn = TemporalCNN(in_channels=128, hidden_channels=64)

        self.spatial_decoder = SpatialDecoder(hidden_channels, hidden_channels, out_channels, 4)

        self.classifier = GGNClassifier(65, out_channels)
        self.sampled_edge_indices = None

    def forward(self, x_temporal, x_topology):
        batch_size = x_topology.shape[0]
        num_nodes = x_topology.shape[1]
        batch = torch.arange(batch_size).repeat_interleave(num_nodes).to(x_topology.device)

        # Step 2: Obtain node features from Temporal Encoder
        temporal_features = self.temporal_encoder(x_temporal)

        temporal_features = temporal_features.unsqueeze(1).repeat(1, num_nodes, 1)

        # Step 1: Generate adjacency matrices and edge indices
        # Ajout de temporal features dans para learner
        sampled_edge_indices = self.connectivity_graph(x_topology, x_temporal)
        self.sampled_edge_indices = sampled_edge_indices

        spatial_features = self.spatial_decoder(sampled_edge_indices, temporal_features, batch)

        spatial_features = spatial_features.mean(dim=-1)

        temporal_features = self.temporal_cnn(temporal_features)

        spatial_features = spatial_features.unsqueeze(-1)
        cat_features = torch.cat((temporal_features, spatial_features), 1)

        output = self.classifier(cat_features)

        return output
