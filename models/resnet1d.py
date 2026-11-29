import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    """1D Residual Block with two convolutions, batch norm, and skip connection."""

    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResNet1DModel(nn.Module):
    """1D ResNet architecture for multi-lead ECG classification."""

    def __init__(self, num_leads=12, seq_len=1000, num_classes=2, base_filters=64, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(num_leads, base_filters, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(base_filters, base_filters, blocks=2, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(base_filters, base_filters * 2, blocks=2, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(base_filters * 2, base_filters * 4, blocks=2, stride=2, dropout=dropout)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(base_filters * 4, num_classes),
        )

    def _make_layer(self, in_ch, out_ch, blocks, stride, dropout):
        layers = [ResidualBlock1D(in_ch, out_ch, stride=stride, dropout=dropout)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(out_ch, out_ch, stride=1, dropout=dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x).squeeze(-1)
        return self.head(x)
