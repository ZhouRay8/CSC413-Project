from math import log

import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import SERVER_ONE_HOT_SLICE


class CausalTransformerResidual(nn.Module):
    mode = "causal_transformer"
    hidden_size = 48

    def __init__(self, count_mlp):
        super().__init__()
        # Direct PyTorch freeze call. A similar fixed-base example is here.
        # https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html#convnet-as-fixed-feature-extractor
        self.base = count_mlp.requires_grad_(False)
        self.embedding = nn.Linear(4, self.hidden_size, bias=False)
        # Direct PyTorch encoder layer, with a causal mask supplied in forward.
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html
        self.encoder = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=2,
            dim_feedforward=96,
            dropout=0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.2)
        self.correction = nn.Linear(self.hidden_size, 2, bias=False)
        # Same zero-head initialization as FrozenResidual in ai_reference/train.py.
        nn.init.zeros_(self.correction.weight)
        # Fixed sinusoidal positions from Vaswani et al., section 3.5.
        # https://arxiv.org/abs/1706.03762
        # Similar frequency calculation in PyTorch's word language model example.
        # https://github.com/pytorch/examples/blob/main/word_language_model/model.py#L75-L81
        frequency = torch.exp(torch.arange(0, self.hidden_size, 2) * (-log(10_000) / self.hidden_size))
        self.register_buffer("position_frequency", frequency, persistent=False)

    def forward(self, batch):
        events = batch["x"]
        history_length = events.shape[1] - 1
        if history_length:
            steps = torch.arange(history_length, device=events.device)
            angles = steps[:, None] * self.position_frequency
            positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            # Directly uses the shifted events from src/dataset.py, skipping the sentinel.
            encoded_events = self.embedding(events[:, 1:]) + positions

            # True entries block future keys, including right padding for valid queries.
            # See the Week 12 lab for the prefix-invariance check.
            # CSC413 Week 9 Exercise 7(b) blocks the same upper triangle with -inf.
            # https://utm-csc413.github.io/2026F-website/optional_exercises/w09/exercises_w09.html#exercise-7---coding-a-decoder-only-transformer
            # CSC490's nanoGPT reading also shows triangular causal masking.
            # https://github.com/karpathy/nanoGPT/blob/master/model.py
            future_mask = torch.ones(
                (history_length, history_length), dtype=torch.bool, device=events.device,
            ).triu(1)
            history = self.encoder(encoded_events, src_mask=future_mask, is_causal=True)
        else:
            history = events.new_empty((events.shape[0], 0, self.hidden_size))
        # Directly uses the team server slice. Server selection follows FrozenResidual.
        # Left padding puts the first-point correction back at zero.
        server = batch["s"][:, 1:, SERVER_ONE_HOT_SLICE]
        correction = (self.correction(self.dropout(history)) * server).sum(dim=-1)
        return self.base(batch) + F.pad(correction, (1, 0))
