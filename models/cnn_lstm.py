import torch
import torch.nn as nn


class CNNLSTMModel(nn.Module):
    def __init__(self, num_leads=2, seq_len=256, cnn_channels=64, lstm_hidden=96, lstm_layers=2, num_classes=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(num_leads, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, cnn_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, x):
        x = self.cnn(x)          # (B, cnn_channels, T/4)
        x = x.permute(0, 2, 1)   # (B, T/4, cnn_channels)
        lstm_out, _ = self.lstm(x)
        pooled = lstm_out.mean(dim=1)
        return self.head(pooled)
