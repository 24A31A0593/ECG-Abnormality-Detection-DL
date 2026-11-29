import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, num_leads=2, seq_len=256, hidden_size=96, num_layers=2, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_leads,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x):
        # x: (batch, leads, seq_len) -> (batch, seq_len, leads)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        pooled = lstm_out.mean(dim=1)
        return self.head(pooled)
