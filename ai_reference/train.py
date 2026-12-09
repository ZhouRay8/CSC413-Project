"""Local reference using course code and the team's processed match data."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

# TEAM SOURCE: feature layout, dataset and collation.
from src.dataset import SERVER_ONE_HOT_SLICE, TennisMatchDataset, build_draw_vocab, collate_matches

# Attributed metrics and project-specific evaluation adapters.
from ai_reference.metrics import probability_from_logit, summarize


# LAB: quiz_w09_generalization_completed.ipynb, Q1, early_stopping_epoch (exercise comment removed).
def early_stopping_epoch(val_errors):
    """Index of the checkpoint with the lowest validation error (the earliest one if tied)."""
    return int(torch.argmin(val_errors).item())


# COURSE EXERCISE, verbatim: GAN Exercise 1(b), binary loss definition.
# https://utm-csc413.github.io/2026F-website/optional_exercises/w11/exercises_w11.html#cb1-4
bce = nn.BCEWithLogitsLoss()


# The README specifies which tennis features feed
# each baseline, and a recurrent correction to a frozen count-based MLP.
class Baseline(nn.Module):
    def __init__(self, mode, state_width):
        super().__init__()
        self.mode = mode
        width = state_width + 2
        if mode == "count_mlp":
            width += 5
        # Similar nn.Sequential example in CSC413 Week 1 Exercise 7(b).
        # https://utm-csc413.github.io/2026F-website/optional_exercises/w01/exercises_w01.html#exercise-7---modules-and-parameters
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, batch):
        features = [batch["s"], batch["z"]]
        if self.mode == "count_mlp":
            features.append(batch["c"])
        return self.head(torch.cat(features, dim=-1)).squeeze(-1)


# Related lab: quiz_w10_interpretability_rnns_completed.ipynb, Q3a, rnn_forward.
# That vanilla RNN returns a hidden state for each time step.
# PyTorch LSTM API: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
# Freezing example: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html#convnet-as-fixed-feature-extractor
class FrozenResidual(nn.Module):
    mode = "lstm"

    def __init__(self, trained_count_mlp, hidden):
        super().__init__()
        self.base = deepcopy(trained_count_mlp).requires_grad_(False)
        self.embedding = nn.Linear(4, 8, bias=False)
        # A registered child named rnn keeps the existing recurrent.rnn checkpoint keys.
        self.recurrent = nn.ModuleDict({"rnn": nn.LSTM(8, hidden, batch_first=True)})
        self.dropout = nn.Dropout(0.2)
        self.correction = nn.Linear(hidden, 2, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, batch):
        events = batch["x"]
        # Team x holds the previous point. Skip its zero sentinel and use
        # PyTorch constant padding to put a zero correction at the first point.
        if events.shape[1] > 1:
            history, _ = self.recurrent["rnn"](self.embedding(events[:, 1:]))
        else:
            history = events.new_empty((events.shape[0], 0, self.correction.in_features))
        history = F.pad(history, (0, 0, 1, 0))
        server_one_hot = batch["s"][..., SERVER_ONE_HOT_SLICE]
        return self.base(batch) + (self.correction(self.dropout(history)) * server_one_hot).sum(-1)


# COURSE LINK, verbatim used methods: D2L v1.0.3 Accumulator.
# https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L2911-L2924
class Accumulator:
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def __getitem__(self, idx):
        return self.data[idx]


# COURSE ADAPTATION: D2L v1.0.3 evaluate_loss and Trainer.fit_epoch.
# https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L2996-L3005
# https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L274-L292
def epoch(model, loader, device, optimizer=None, weight_3030=None):
    is_training = optimizer is not None
    model.train(is_training)
    metric = Accumulator(2)  # Sum of losses and total point weight.
    with torch.set_grad_enabled(is_training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            mask = batch["loss_mask"].bool()
            point_count = int(mask.sum().item())
            if not point_count:
                continue

            # LAB ADAPTATION: quiz_w10_interpretability_rnns_completed.ipynb,
            # Q3b, code cell beginning with VOCAB. Clip as in the D2L trainer.
            if is_training:
                optimizer.zero_grad()
            logits = model(batch)[mask]
            labels = batch["y"][mask]
            if weight_3030 is None:
                loss = bce(logits, labels)
            else:
                weights = 1 + (weight_3030 - 1) * batch["mask_30_30"][mask].to(logits.dtype)
                weight_sum = weights.sum()
                weighted_loss = F.binary_cross_entropy_with_logits(
                    logits, labels, weight=weights, reduction="sum",
                )
                loss = weighted_loss / weight_sum
                point_count = weight_sum.item()
            if is_training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            metric.add(loss.item() * point_count, point_count)

    if not metric[1] or not np.isfinite(metric[0]):
        raise ValueError("No valid points or non-finite epoch loss.")
    return metric[0] / metric[1]


# LAB ADAPTATION: quiz_w09_generalization_completed.ipynb, Q1, train and
# early_stopping_epoch. The project adds team loaders, patience and run history.
def fit(model, splits, cfg, seed, device):
    loader_options = {"batch_size": cfg.batch_size, "collate_fn": collate_matches}
    generator = torch.Generator().manual_seed(seed)
    training = DataLoader(splits["train"], shuffle=True, generator=generator, **loader_options)
    validation = DataLoader(splits["val"], **loader_options)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=1e-5,
    )
    curve, val_err = [], []
    weight_3030 = getattr(cfg, "weight_3030", None)
    for index in range(cfg.epochs):
        train_loss = epoch(model, training, device, optimizer, weight_3030)
        val_loss = epoch(model, validation, device)
        val_err.append(val_loss)

        best_index = early_stopping_epoch(torch.tensor(val_err, dtype=torch.float64))
        if best_index == index:
            checkpoint = deepcopy(model.state_dict())

        epoch_number = index + 1
        curve.append((seed, model.mode, epoch_number, train_loss, val_loss))
        print(
            f"{seed=} {model.mode} epoch={epoch_number} train={train_loss:.6f} val={val_loss:.6f}",
            flush=True,
        )
        if index - best_index >= cfg.patience:
            break

    model.load_state_dict(checkpoint)
    return curve, {
        "best_epoch": best_index + 1,
        "validation_log_loss": val_err[best_index],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


# Use the team's stored features and match IDs.
# Materialize each Dataset item once because the team encodes scores point by point.
def load_data(directory, limit, validation_only):
    # Direct calls to build_draw_vocab and TennisMatchDataset in src/dataset.py.
    # That module's smoke test also builds the vocabulary on the train split first.
    draw_metadata = pd.read_parquet(directory / "train.parquet", columns=["draw", "tournament", "round"])
    vocab = build_draw_vocab(draw_metadata)
    splits, metadata = {}, {}
    split_names = ("train", "val")
    if not validation_only:
        split_names += ("test",)
    for name in split_names:
        dataset = TennisMatchDataset(directory / f"{name}.parquet", vocab)
        if limit:
            dataset.df = dataset.df.sample(min(limit, len(dataset.df)), random_state=0).reset_index(drop=True)
        splits[name] = [dataset[i] for i in range(len(dataset))]
        metadata[name] = dataset.df[["match_id", "date", "tour"]]
    return splits, metadata, vocab


# PYTORCH LIBRARY AND PROJECT CODE: eval/inference_mode plus tennis exports.
@torch.inference_mode()
def evaluate(models, splits, metadata, cfg, device):
    # Group the valid training point totals by tour for the constant baseline.
    match_counts = [
        (item["y"].masked_select(item["loss_mask"].bool()).sum().item(), item["loss_mask"].count_nonzero().item())
        for item in splits["train"]
    ]
    counts = pd.DataFrame(match_counts, index=metadata["train"]["tour"], columns=["wins", "points"])
    tour_counts = counts.groupby(level=0).sum()
    constant = tour_counts["wins"].div(tour_counts["points"])
    overall = float(counts["wins"].sum()) / int(counts["points"].sum())

    # Similar DataLoader and model.eval() pattern in CSC413 Week 1 Exercise 8(b,c).
    # The exercise disables gradients with torch.no_grad().
    # https://utm-csc413.github.io/2026F-website/optional_exercises/w01/exercises_w01.html#exercise-8---the-training-loop
    models = nn.ModuleDict(models).eval()
    frames = []
    offset = 0
    test_loader = DataLoader(splits["test"], batch_size=cfg.batch_size, collate_fn=collate_matches)
    for batch in test_loader:
        mask = batch["loss_mask"].bool()
        matches, steps = mask.nonzero(as_tuple=True)
        rows = metadata["test"].iloc[offset + matches.numpy()].assign(
            point_index=steps.numpy(), label=batch["y"][mask].numpy(),
            at_3030=batch["mask_30_30"][mask].numpy(),
        )
        serve_rate = rows["tour"].map(constant).fillna(overall).clip(1e-6, 1 - 1e-6)
        rows["tour_constant"] = np.log(serve_rate) - np.log1p(-serve_rate)
        device_batch = {key: value.to(device) for key, value in batch.items()}
        for name, model in models.items():
            rows[name] = model(device_batch).masked_select(device_batch["loss_mask"].bool()).cpu().numpy()
        offset += len(batch["lengths"])
        frames.append(rows)
    predictions = pd.concat(frames, ignore_index=True)
    names = ["tour_constant", *models]
    groups = {"all_regular": predictions, "30_30": predictions.loc[predictions["at_3030"]]}
    groups.update(iter(predictions.groupby("tour")))
    match_ids = np.sort(predictions["match_id"].unique())
    metrics = {
        name: summarize(group, names, cfg.bootstrap, 773, match_ids if name == "30_30" else None)
        for name, group in groups.items() if len(group)
    }
    predictions[names] = probability_from_logit(predictions[names].to_numpy())
    return predictions, metrics


# local entry point for the three experiment arms.
# Related CLI example: nanochat, listed in the CSC490 Week 6 readings.
# https://github.com/karpathy/nanochat/blob/master/scripts/base_train.py#L37-L77
# argparse tutorial: https://docs.python.org/3/howto/argparse.html
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data/processed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--limit-matches-per-split", type=int)
    parser.add_argument("--validation-only", action="store_true")
    cfg = parser.parse_args()
    if min(cfg.epochs, cfg.patience, cfg.batch_size, cfg.hidden_size, cfg.lr) <= 0 or not np.isfinite(cfg.lr):
        parser.error("Sizes, epochs, patience and learning rate must be positive.")
    if cfg.limit_matches_per_split is not None and cfg.limit_matches_per_split <= 0:
        parser.error("The match limit must be positive.")
    if cfg.bootstrap < 0 or len(set(cfg.seeds)) != len(cfg.seeds) or min(cfg.seeds) < 0:
        parser.error("Use distinct nonnegative seeds and a nonnegative bootstrap count.")
    if cfg.out.exists():
        parser.error("Use a fresh output path.")
    torch.set_num_threads(4)
    # Similar automatic CUDA detection in nanochat (CSC490 Week 6).
    # https://github.com/karpathy/nanochat/blob/master/nanochat/common.py#L152-L167
    default = "cpu"
    if torch.cuda.is_available():
        default = "cuda"
    device_name = cfg.device
    if device_name == "auto":
        device_name = default
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment. Select --device cpu or use a CUDA build.")
    splits, metadata, vocab = load_data(cfg.data, cfg.limit_matches_per_split, cfg.validation_only)
    width = splits["train"][0]["s"].shape[-1]
    cfg.out.mkdir(parents=True)
    output = {
        "config": vars(cfg),
        "device": str(device),
        "matches": {name: len(matches) for name, matches in splits.items()},
        "seeds": {},
    }
    for seed in cfg.seeds:
        models, results, curve = {}, {}, []
        for mode in ("static_mlp", "count_mlp", "lstm"):
            torch.manual_seed(seed)
            if mode == "lstm":
                model = FrozenResidual(models["count_mlp"], cfg.hidden_size)
            else:
                model = Baseline(mode, width)
            rows, best = fit(model.to(device), splits, cfg, seed, device)
            models[mode], results[mode] = model, best
            curve.extend(rows)
            # Checkpoint dictionary example: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
            # Similar weight and JSON metadata export in nanochat (CSC490 Week 6).
            # https://github.com/karpathy/nanochat/blob/master/nanochat/checkpoint_manager.py#L37-L47
            checkpoint = {
                "mode": mode,
                "state_width": width,
                "hidden_size": cfg.hidden_size,
                "draw_vocab": vocab,
                "state_dict": {name: value.cpu() for name, value in model.state_dict().items()},
            }
            torch.save(checkpoint, cfg.out / f"{mode}_{seed}.pt")
        evaluation = {"checkpoints": results}
        curve_columns = ["seed", "model", "epoch", "train_log_loss", "validation_log_loss"]
        pd.DataFrame(curve, columns=curve_columns).to_csv(cfg.out / f"curves_{seed}.csv", index=False)
        if not cfg.validation_only:
            prediction, evaluation["test"] = evaluate(models, splits, metadata, cfg, device)
            prediction.to_csv(cfg.out / f"predictions_{seed}.csv.gz", index=False)
        output["seeds"][str(seed)] = evaluation
    (cfg.out / "metrics.json").write_text(
        json.dumps(output, indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
