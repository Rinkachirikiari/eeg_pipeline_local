from torch import nn
from contextlib import contextmanager


class TemporalEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(TemporalEncoder, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x):
        self.lstm = self.lstm.to(x.device)
        output, (hn, cn) = self.lstm(x)
        return hn[-1]
