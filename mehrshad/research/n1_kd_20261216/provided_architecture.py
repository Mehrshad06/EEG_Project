"""Architecture definitions from provided TF_KDNet notebook cell8; no setup/training cells executed.
Original team source archived with SHA256 in external_review/team_20261216.
This is TF-KDNet, not the SSC-SleepNet paper implementation.
"""
from typing import Tuple
import torch
from torch import nn

class TimeFrequencyDualStreamEncoder(nn.Module):
    """
    Dual-stream feature extractor fusing 1D temporal waveform features
    and 2D STFT spectral features via a learnable gated mechanism.
    Uses standard PyTorch BatchNorm momentum=0.1 for stable cross-subject generalization.
    """
    def __init__(self, sampling_rate: int = 100):
        super().__init__()
        fs = sampling_rate
        k1 = fs // 2  # 50
        s1 = fs // 4  # 25

        # 1. Temporal Stream (TinySleepNet 1D CNN)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=k1, stride=s1, bias=False)
        self.bn1 = nn.BatchNorm1d(128, eps=1e-5, momentum=0.1)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=8, stride=8)
        self.drop1 = nn.Dropout(0.5)

        self.conv_stack = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding='same', bias=False),
            nn.BatchNorm1d(128, eps=1e-5, momentum=0.1),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding='same', bias=False),
            nn.BatchNorm1d(128, eps=1e-5, momentum=0.1),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding='same', bias=False),
            nn.BatchNorm1d(128, eps=1e-5, momentum=0.1),
            nn.ReLU(),
        )
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=4)
        self.drop2 = nn.Dropout(0.5)
        self.proj_time = nn.Linear(384, 256)

        # 2. Spectral Stream (STFT + 2D CNN)
        self.register_buffer('hann_window', torch.hann_window(128))
        self.cnn_spec = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, eps=1e-5, momentum=0.1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64, eps=1e-5, momentum=0.1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.proj_freq = nn.Linear(64 * 4 * 4, 256)

        # 3. Gated Time-Frequency Fusion
        self.gate_fc = nn.Linear(512, 256)
        self.fusion_ln = nn.LayerNorm(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (N, 3000)
        # --- Temporal Stream Forward ---
        x_1d = x.unsqueeze(1)  # (N, 1, 3000)
        t = self.drop1(self.pool1(self.relu(self.bn1(self.conv1(x_1d)))))
        t = self.drop2(self.pool2(self.conv_stack(t))).flatten(start_dim=1)  # (N, 384)
        f_time = self.proj_time(t)  # (N, 256)

        # --- Spectral Stream Forward ---
        # Compute STFT in float32 for numerical stability under AMP
        x_fp32 = x.float()
        stft = torch.stft(
            x_fp32,
            n_fft=128,
            hop_length=32,
            window=self.hann_window.float(),
            return_complex=True
        )
        # Extract log-magnitude across frequency bins 0..41 (0 to 32 Hz)
        mag = torch.log1p(torch.abs(stft)[:, :42, :]).unsqueeze(1).to(x.dtype)  # (N, 1, 42, 94)
        s = self.cnn_spec(mag).flatten(start_dim=1)  # (N, 1024)
        f_freq = self.proj_freq(s)  # (N, 256)

        # --- Gated Fusion ---
        gate = torch.sigmoid(self.gate_fc(torch.cat([f_time, f_freq], dim=-1)))  # (N, 256)
        f_fused = self.fusion_ln(gate * f_time + (1.0 - gate) * f_freq)          # (N, 256)
        return f_fused

class MultimodalTFTeacher(nn.Module):
    """
    Multimodal Teacher network operating on paired EEG + EOG signals.
    Features 2 parallel dual-stream encoders and a 2-layer regularized residual BiGRU.
    """
    def __init__(self, sampling_rate: int = 100, num_classes: int = 5):
        super().__init__()
        self.encoder_eeg = TimeFrequencyDualStreamEncoder(sampling_rate)
        self.encoder_eog = TimeFrequencyDualStreamEncoder(sampling_rate)

        self.mm_fusion = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.LayerNorm(256)
        )

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        self.dropout_seq = nn.Dropout(0.5)
        self.classifier = nn.Linear(256, num_classes)

    def extract_epoch_features(self, x_paired_flat: torch.Tensor, sub_batch_size: int = 128) -> torch.Tensor:
        N = x_paired_flat.shape[0]
        if N <= sub_batch_size:
            eeg = x_paired_flat[:, 0, :].contiguous()
            eog = x_paired_flat[:, 1, :].contiguous()
            f_eeg = self.encoder_eeg(eeg)
            f_eog = self.encoder_eog(eog)
            return self.mm_fusion(torch.cat([f_eeg, f_eog], dim=-1))

        feats = []
        for i in range(0, N, sub_batch_size):
            chunk = x_paired_flat[i:i + sub_batch_size]
            eeg_chunk = chunk[:, 0, :].contiguous()
            eog_chunk = chunk[:, 1, :].contiguous()
            f_eeg = self.encoder_eeg(eeg_chunk)
            f_eog = self.encoder_eog(eog_chunk)
            f_mm = self.mm_fusion(torch.cat([f_eeg, f_eog], dim=-1))
            feats.append(f_mm)
        return torch.cat(feats, dim=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, C, L = x.shape
        x_flat = x.view(B * S, C, L)
        f_epoch = self.extract_epoch_features(x_flat)  # (B * S, 256)

        seq_in = f_epoch.view(B, S, 256)
        gru_out, _ = self.gru(seq_in)                  # (B, S, 256)
        seq_features = gru_out + seq_in                # Residual Shortcut Connection

        logits = self.classifier(self.dropout_seq(seq_features))  # (B, S, 5)
        return logits, seq_features

class TFKDStudentNet(nn.Module):
    """
    Single-Channel Student network operating strictly on raw EEG (Fpz-Cz).
    Zero EOG required at test time. Features 1-layer residual BiGRU (~1.21M params).
    """
    def __init__(self, sampling_rate: int = 100, num_classes: int = 5):
        super().__init__()
        self.encoder_eeg = TimeFrequencyDualStreamEncoder(sampling_rate)

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout_seq = nn.Dropout(0.5)
        self.classifier = nn.Linear(256, num_classes)

    def extract_epoch_features(self, x_eeg_flat: torch.Tensor, sub_batch_size: int = 128) -> torch.Tensor:
        N = x_eeg_flat.shape[0]
        if N <= sub_batch_size:
            return self.encoder_eeg(x_eeg_flat)

        feats = []
        for i in range(0, N, sub_batch_size):
            chunk = x_eeg_flat[i:i + sub_batch_size].contiguous()
            f_eeg = self.encoder_eeg(chunk)
            feats.append(f_eeg)
        return torch.cat(feats, dim=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 4:
            x = x.squeeze(2)
        B, S, L = x.shape
        x_flat = x.view(B * S, L)
        f_epoch = self.extract_epoch_features(x_flat)  # (B * S, 256)

        seq_in = f_epoch.view(B, S, 256)
        gru_out, _ = self.gru(seq_in)                  # (B, S, 256)
        seq_features = gru_out + seq_in                # Residual Shortcut Connection

        logits = self.classifier(self.dropout_seq(seq_features))  # (B, S, 5)
        return logits, seq_features
