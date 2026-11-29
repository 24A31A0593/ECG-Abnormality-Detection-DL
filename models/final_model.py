import torch
import torch.nn as nn


class SqueezeExcite1D(nn.Module):
    """Channel attention block (Squeeze-and-Excitation) for 1D ECG feature maps."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.SiLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class MultiScaleSEBlock(nn.Module):
    """Multi-scale 1D Residual + Squeeze-and-Excitation block for ECG morphology."""

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.2):
        super().__init__()
        branch_ch = out_channels // 2
        self.branch_small = nn.Conv1d(in_channels, branch_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.branch_large = nn.Conv1d(in_channels, out_channels - branch_ch, kernel_size=15, stride=stride, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SqueezeExcite1D(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        multi = torch.cat([self.branch_small(x), self.branch_large(x)], dim=1)
        out = self.drop(self.act(self.bn1(multi)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + identity)


class FinalModel(nn.Module):
    """Optimized SE-ResNet + BiGRU Hybrid Architecture for ECG Abnormality Detection."""

    def __init__(self, num_leads=12, seq_len=1000, num_classes=2, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(num_leads, 64, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        self.block1 = MultiScaleSEBlock(64, 96, stride=2, dropout=dropout)
        self.block2 = MultiScaleSEBlock(96, 128, stride=2, dropout=dropout)
        self.block3 = MultiScaleSEBlock(128, 192, stride=2, dropout=dropout)

        # Temporal context over downsampled morphological embeddings
        self.gru = nn.GRU(
            input_size=192,
            hidden_size=96,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(192)
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(192 * 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)  # (B, 192, T')

        # Global average + max pooling on conv features
        conv_avg = x.mean(dim=-1)
        # BiGRU over temporal sequence
        seq = x.permute(0, 2, 1)  # (B, T', 192)
        gru_out, _ = self.gru(seq)
        gru_avg = self.norm(gru_out.mean(dim=1))

        combined = torch.cat([conv_avg, gru_avg], dim=1)
        return self.head(combined)
