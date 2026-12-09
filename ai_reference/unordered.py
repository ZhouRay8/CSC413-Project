from torch import nn

from src.dataset import SERVER_ONE_HOT_SLICE


class UnorderedResidual(nn.Module):
    mode = "unordered_mlp"
    hidden_size = 134

    def __init__(self, count_mlp):
        super().__init__()
        # Direct PyTorch freeze call. A similar fixed-base example is here.
        # https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html#convnet-as-fixed-feature-extractor
        self.base = count_mlp.requires_grad_(False)
        # Related MLP layout in CSC413 Week 1 Exercise 7(b).
        # https://utm-csc413.github.io/2026F-website/optional_exercises/w01/exercises_w01.html#exercise-7---modules-and-parameters
        self.residual = nn.Sequential(
            nn.Linear(4, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_size, 2, bias=False),
        )
        # Same zero-head initialization as FrozenResidual in ai_reference/train.py.
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, batch):
        # The dataset has already shifted each outcome by one point.
        # Directly uses the shifted one-hot events from src/dataset.py.
        # That dataset computes the four running counts with a loop.
        # https://docs.pytorch.org/docs/stable/generated/torch.cumsum.html
        point_counts = batch["x"].cumsum(dim=1)
        log_counts = point_counts.log1p()
        # Directly uses the team server slice. Server selection follows FrozenResidual.
        server_one_hot = batch["s"][..., SERVER_ONE_HOT_SLICE]
        correction = (self.residual(log_counts) * server_one_hot).sum(dim=-1)
        empty_history = point_counts.sum(dim=-1) == 0
        return self.base(batch) + correction.masked_fill(empty_history, 0)
