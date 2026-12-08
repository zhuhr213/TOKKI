"""TOKKI predicts the log-IP profile of a central 256-nucleotide target."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


TARGET_LENGTH = 256
FLANK_LENGTH = 128
SEGMENT_LENGTH = 64
BACKBONE_CHANNELS = 64
FLANK_CHANNELS = 32
DILATIONS = (1, 2, 4, 16, 64, 8, 16, 32, 64)
READOUT_KERNEL = 19


class SequenceStem(nn.Module):
    """Learn sequence features with filters spanning 15 bases and all four channels."""

    def __init__(self, channels, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, (15, 4), stride=(stride, 1), padding=(7, 0))

    def forward(self, grid):
        features = self.conv(grid).squeeze(-1)
        return F.gelu(features)


class ResidualBlock(nn.Module):
    """One dilated convolution with a residual connection."""

    def __init__(self, channels, dilation, *, batch_norm, dropout):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=5,
                              dilation=dilation, padding=2 * dilation)
        self.norm = nn.BatchNorm1d(channels) if batch_norm else nn.Identity()
        self.dropout = nn.Dropout1d(dropout) if dropout else nn.Identity()

    def forward(self, features):
        update = self.conv(features)
        update = F.gelu(self.norm(update))
        return features + self.dropout(update)


class FlankEncoder(nn.Module):
    """Encode the two flanks with shared weights; attend to them from each target segment."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            SequenceStem(FLANK_CHANNELS, stride=4),
            ResidualBlock(FLANK_CHANNELS, 1, batch_norm=False, dropout=0.0),
        )
        # The original checkpoint stores 56 positions per side. In a 512-nt
        # input, only the two positions immediately adjacent to the target apply.
        self.position = nn.Parameter(torch.empty(112, FLANK_CHANNELS))
        nn.init.normal_(self.position, std=0.02)
        self.query = nn.Linear(2 * BACKBONE_CHANNELS, FLANK_CHANNELS)
        self.attention = nn.MultiheadAttention(FLANK_CHANNELS, 2, batch_first=True)

    def forward(self, grid, segment_summaries):
        batch_size, _, length, _ = grid.shape
        if length == TARGET_LENGTH:
            segments = segment_summaries.size(1)
            return segment_summaries.new_zeros((batch_size, segments, FLANK_CHANNELS))

        left = grid[:, :, :FLANK_LENGTH]
        right = grid[:, :, -FLANK_LENGTH:]
        flanks = torch.cat([left, right], dim=2).reshape(-1, 1, FLANK_LENGTH, 4)
        features = self.encoder(flanks)

        # Each stride-four output enters the average if any of its four input
        # bases is known. An entirely unknown flank is masked in attention.
        groups = flanks.reshape(-1, FLANK_LENGTH // 4, 4, 4)
        known = groups.any(dim=(2, 3))
        counts = known.sum(dim=1, keepdim=True)
        pooled = (features * known.unsqueeze(1)).sum(dim=-1) / counts.clamp_min(1)
        valid = (counts > 0).reshape(batch_size, 2)
        midpoint = self.position.size(0) // 2
        position = self.position[midpoint - 1:midpoint + 1].to(pooled.dtype)
        tokens = pooled.reshape(batch_size, 2, FLANK_CHANNELS) + position

        # Use a zero token for samples with neither flank. This gives attention
        # a finite softmax even when the genomic sequence has no known bases.
        has_context = valid.any(dim=1, keepdim=True)
        valid = torch.cat([valid, ~has_context], dim=1)
        empty_token = tokens.new_zeros((batch_size, 1, FLANK_CHANNELS))
        tokens = torch.cat([tokens, empty_token], dim=1)
        queries = self.query(segment_summaries)
        context, _ = self.attention(queries, tokens, tokens,
                                    key_padding_mask=~valid, need_weights=False)
        return context * has_context.unsqueeze(-1)


class TOKKI(nn.Module):
    """Predict one log1p(mean replicate IP RPM) value for each of 256 target bases.

    Inputs have shape (batch, length) with A=0, C=1, G=2, T/U=3 and N=4.
    Length is 256 for the target alone, or 512 with 128 bases on each side.
    Native and shuffled flanks use the same architecture.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("bases", torch.arange(4), persistent=False)
        layers = [SequenceStem(BACKBONE_CHANNELS)]
        for dilation in DILATIONS:
            layers.append(ResidualBlock(BACKBONE_CHANNELS, dilation,
                                        batch_norm=True, dropout=0.1))
        self.center = nn.Sequential(*layers)
        self.flank = FlankEncoder()
        self.shape_projection = nn.Linear(FLANK_CHANNELS, BACKBONE_CHANNELS, bias=False)
        self.profile_head = nn.Conv1d(BACKBONE_CHANNELS, 1, READOUT_KERNEL)

        # Start the segment gate at one. The linear readout starts at the
        # value and slope of softplus(-3), as in the manuscript training run.
        nn.init.zeros_(self.shape_projection.weight)
        with torch.no_grad():
            bias = self.profile_head.bias
            bias.fill_(-3.0)
            self.profile_head.weight.mul_(bias.sigmoid())
            bias.copy_(F.softplus(bias))

    def forward(self, sequence):
        if sequence.ndim != 2:
            raise ValueError("Expected base codes with shape (batch, length).")
        one_hot = sequence.unsqueeze(-1) == self.bases
        return self.forward_one_hot(one_hot)

    def forward_one_hot(self, one_hot):
        """Predict from a (batch, length, 4) A/C/G/T grid; supports input gradients."""
        if one_hot.ndim != 3 or one_hot.size(-1) != 4:
            raise ValueError("Expected a nucleotide grid with shape (batch, length, 4).")
        length = one_hot.size(1)
        if length not in (TARGET_LENGTH, TARGET_LENGTH + 2 * FLANK_LENGTH):
            raise ValueError("TOKKI expects a 256-nt target or a 512-nt target-plus-flanks input.")
        grid = one_hot.unsqueeze(1).to(self.center[0].conv.weight.dtype)
        encoded = self.center(grid)
        start = (length - TARGET_LENGTH) // 2
        stop = start + TARGET_LENGTH
        target = encoded[:, :, start:stop]
        segments = target.unflatten(-1, (TARGET_LENGTH // SEGMENT_LENGTH, SEGMENT_LENGTH))
        summaries = torch.cat([segments.mean(dim=-1), segments.amax(dim=-1)], dim=1)
        context = self.flank(grid, summaries.transpose(1, 2))
        gate = self.shape_projection(context).transpose(1, 2).tanh().unsqueeze(-1)
        target = (segments * (1 + gate)).flatten(start_dim=2)

        # The readout extends nine bases past each end of the target. For the
        # target-only condition those positions have no backbone features.
        radius = READOUT_KERNEL // 2
        if start:
            left_edge = encoded[:, :, start - radius:start]
            right_edge = encoded[:, :, stop:stop + radius]
            target = torch.cat([left_edge, target, right_edge], dim=-1)
        else:
            target = F.pad(target, (radius, radius))
        return self.profile_head(target).squeeze(1).float()


def load_model(checkpoint_path, device="cpu", expected_condition=None):
    """Load a TOKKI training checkpoint and return a model in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if expected_condition is not None:
        trained_condition = checkpoint.get("condition")
        if trained_condition is None:
            # Older checkpoints record the shuffle setting in a companion file.
            run_path = Path(checkpoint_path).with_name("run.json")
            with run_path.open(encoding="utf-8") as handle:
                signature = json.load(handle)["signature"]
            if signature["config"] != checkpoint["config"]:
                raise ValueError("run.json and checkpoint describe different models.")
            length = signature["config"]["input_length"]
            shuffled = signature["training"]["flank_shuffle_seed"] is not None
            flank_type = "shuffled" if shuffled else "native"
            trained_condition = f"{length}-{flank_type}"
        if trained_condition != expected_condition:
            raise ValueError(f"Expected a {expected_condition} checkpoint; got {trained_condition}.")
    model = TOKKI()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()
