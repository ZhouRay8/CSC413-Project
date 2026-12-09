"""Encode past points, prematch priors and targets for each match."""

import math
from itertools import repeat
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Fixed categorical vocabularies
TOUR_VOCAB = {"ATP": 0, "WTA": 1}
SURFACE_VOCAB = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3, "Unknown": 4}
FORMAT_VOCAB = {"best_of_3": 0, "best_of_5": 1, "unknown": 2}
GRAND_SLAMS = {"australian open", "french open", "roland garros", "wimbledon", "us open"}
OLYMPIC_EVENTS = {"olympic games", "olympic tournament rio de janeiro"}
EARLIER_ROUNDS = {"R128", "R64", "R32", "R16", "QF", "SF"}

# The server one-hot follows 32 point, game and set score features.
SERVER_ONE_HOT_SLICE = slice(32, 34)


def build_draw_vocab(train_df: pd.DataFrame) -> dict[str, int]:
    """Fit draw vocabulary strictly on training data with an 'Unknown' fallback."""
    phases = {
        draw_phase(draw, tournament, round_name)
        for draw, tournament, round_name in zip(
            train_df["draw"],
            train_df.get("tournament", repeat(None)),
            train_df.get("round", repeat(None)),
        )
    }
    draws = sorted(phases - {"Unknown"})
    vocab = {label: idx for idx, label in enumerate(draws)}
    vocab["Unknown"] = len(vocab)
    return vocab


def draw_phase(draw, tournament=None, round_name=None) -> str:
    label = str(draw).strip().casefold()
    if label == "main":
        return "Main"
    if label in {"qualification", "qualifying"}:
        return "Qualification"

    event = str(tournament).strip().casefold()
    if event in {"finals - singapore", "wta finals - singapore", "wta championships",
                 "elite trophy", "zhuhai"}:
        return "Main"
    round_code = str(round_name).strip().upper()
    if round_code in {"Q", "Q1", "Q2", "Q3", "Q4"}:
        return "Qualification"
    if round_code in EARLIER_ROUNDS or round_code in {"F", "RR", "BR"}:
        return "Main"
    return "Unknown"


def infer_match_format(
    tour: str, draw: str, tournament: str | None = None, round_name: str | None = None,
) -> str:
    """Infer the scheduled format from prematch metadata in the 2012–2017 archive."""
    if tour == "WTA":
        return "best_of_3"
    if tour != "ATP" or not isinstance(tournament, str):
        return "unknown"

    event = tournament.strip().casefold()
    if not event or event == "unknown" or event.startswith("davis cup"):
        # The archive does not identify which Davis Cup rubbers were still live.
        return "unknown"

    round_code = str(round_name).strip().upper()
    draw_label = str(draw).strip().casefold()
    is_qualifying = "qual" in draw_label or round_code == "Q"
    # Olympic singles and Wimbledon qualifying had best-of-five final rounds.
    if event in OLYMPIC_EVENTS or (event == "wimbledon" and is_qualifying):
        if round_code == "F":
            return "best_of_5"
        return "best_of_3" if round_code in EARLIER_ROUNDS else "unknown"

    if event in GRAND_SLAMS and not is_qualifying:
        if draw_label == "main" or (draw_label in {"128", "128.0"} and round_code in EARLIER_ROUNDS):
            return "best_of_5"
        return "unknown"
    return "best_of_3"


def encode_point_score(pts_s: int, pts_r: int) -> tuple[int, int]:
    """Map raw point counts to 5 categories: 0->0, 15->1, 30->2, 40->3, AD->4."""
    if pts_s <= 3 and pts_r <= 3:
        return pts_s, pts_r
    if pts_s == pts_r:  # Deuce (40-40, 4-4, 5-5, etc.)
        return 3, 3
    if pts_s > pts_r:   # Server Advantage (AD-40)
        return 4, 3
    return 3, 4         # Returner Advantage (40-AD)


class TennisMatchDataset(Dataset):
    def __init__(
        self,
        parquet_path: str | Path,
        draw_vocab: dict[str, int],
        lam: float = 20.0,
    ):
        self.df = pd.read_parquet(parquet_path).reset_index(drop=True)
        self.draw_vocab = draw_vocab
        self.num_draws = len(draw_vocab)
        self.lam = lam

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        points = row["points"]
        T = len(points)

        # Match-level categorical encodings (constant across all T points)
        tour = row["tour"]
        tournament = row.get("tournament")
        round_name = row.get("round")
        tour_idx = TOUR_VOCAB[tour]
        surface = str(row["surface"]).strip().title()
        if surface in {"Hardcourt", "Hard Court"}:
            surface = "Hard"
        surface_idx = SURFACE_VOCAB.get(surface, SURFACE_VOCAB["Unknown"])
        phase = draw_phase(row["draw"], tournament, round_name)
        draw_idx = self.draw_vocab.get(phase)
        match_format = infer_match_format(tour, phase, tournament, round_name)
        format_idx = FORMAT_VOCAB[match_format]

        tour_one_hot = F.one_hot(torch.tensor(tour_idx), num_classes=len(TOUR_VOCAB)).float()
        surface_one_hot = F.one_hot(torch.tensor(surface_idx), num_classes=len(SURFACE_VOCAB)).float()
        draw_one_hot = torch.zeros(self.num_draws)
        if draw_idx is not None and phase != "Unknown":
            draw_one_hot[draw_idx] = 1.0
        format_one_hot = F.one_hot(torch.tensor(format_idx), num_classes=len(FORMAT_VOCAB)).float()
        match_metadata = torch.cat([tour_one_hot, draw_one_hot, surface_one_hot, format_one_hot], dim=0)

        a_serve_prior = float(row["a_serve_prior"])
        a_return_prior = float(row["a_return_prior"])
        b_serve_prior = float(row["b_serve_prior"])
        b_return_prior = float(row["b_return_prior"])

        # Features: previous outcome, current score, priors and counts.
        x_seq = torch.zeros((T, 4), dtype=torch.float32)
        score_steps = []
        z_seq = torch.zeros((T, 2), dtype=torch.float32)
        c_seq = torch.zeros((T, 5), dtype=torch.float32)

        # Targets and masks for regular points and the 30–30 subset.
        y_seq = torch.zeros(T, dtype=torch.float32)
        loss_mask = torch.zeros(T, dtype=torch.float32)
        mask_30_30 = torch.zeros(T, dtype=torch.bool)

        # Running order-free point counts before step t: [n_AA, n_AB, n_BA, n_BB]
        n_AA, n_AB, n_BA, n_BB = 0, 0, 0, 0

        for t, point in enumerate(points):
            server = point["server"]   # 0 = Player A, 1 = Player B
            winner = point["winner"]   # 0 = Player A, 1 = Player B
            is_tb = bool(point["is_tiebreak"])

            # 1. History input x_t (outcome of point t-1; stays all-zeros at t = 0)
            if t > 0:
                previous_point = points[t - 1]
                outcome_cat = previous_point["server"] * 2 + previous_point["winner"]  # 0:AA, 1:AB, 2:BA, 3:BB
                x_seq[t, outcome_cat] = 1.0

            # 2. Current score & context s_{t+1} (from next server's perspective)
            pts_s_idx, pts_r_idx = encode_point_score(point["pts_s"], point["pts_r"])
            games_s_idx = min(point["games_s"], 7)
            games_r_idx = min(point["games_r"], 7)
            sets_s_idx = min(point["sets_s"], 2)
            sets_r_idx = min(point["sets_r"], 2)
            game_diff = float(point["games_s"] - point["games_r"])

            step_oh = torch.cat([
                F.one_hot(torch.tensor(pts_s_idx), num_classes=5).float(),
                F.one_hot(torch.tensor(pts_r_idx), num_classes=5).float(),
                F.one_hot(torch.tensor(games_s_idx), num_classes=8).float(),
                F.one_hot(torch.tensor(games_r_idx), num_classes=8).float(),
                F.one_hot(torch.tensor(sets_s_idx), num_classes=3).float(),
                F.one_hot(torch.tensor(sets_r_idx), num_classes=3).float(),
                F.one_hot(torch.tensor(server), num_classes=2).float(),
                match_metadata,
                torch.tensor([game_diff], dtype=torch.float32),
            ], dim=0)
            score_steps.append(step_oh)

            # 3. Express priors and counts from the current server's perspective.
            if server == 0:  # Player A serves next
                serve_prior, return_prior = a_serve_prior, b_return_prior
                n_SS, n_SR, n_RS, n_RR = n_AA, n_AB, n_BA, n_BB
            else:            # Player B serves next
                serve_prior, return_prior = b_serve_prior, a_return_prior
                n_SS, n_SR, n_RS, n_RR = n_BB, n_BA, n_AB, n_AA

            z_seq[t, 0] = serve_prior
            z_seq[t, 1] = return_prior

            # Empirical Bayes in-match serve win rate q_t
            r_S = 1.0 / (1.0 + math.exp(-serve_prior))
            q_t = (n_SS + self.lam * r_S) / (n_SS + n_SR + self.lam)
            logit_q_t = math.log(q_t / (1.0 - q_t))

            c_seq[t, 0] = math.log1p(n_SS)
            c_seq[t, 1] = math.log1p(n_SR)
            c_seq[t, 2] = math.log1p(n_RS)
            c_seq[t, 3] = math.log1p(n_RR)
            c_seq[t, 4] = logit_q_t

            # 4. Record this point's target and its evaluation masks.
            y_seq[t] = 1.0 if (winner == server) else 0.0
            if not is_tb:
                loss_mask[t] = 1.0
                if point["pts_s"] == 2 and point["pts_r"] == 2:
                    mask_30_30[t] = True

            # 5. Add this outcome only after recording the pre-point features.
            if server == 0 and winner == 0:
                n_AA += 1
            elif server == 0 and winner == 1:
                n_AB += 1
            elif server == 1 and winner == 0:
                n_BA += 1
            else:
                n_BB += 1

        s_seq = torch.stack(score_steps, dim=0)

        return {
            "x": x_seq,                  # (T, 4)
            "s": s_seq,                  # (T, D_s)
            "z": z_seq,                  # (T, 2)
            "c": c_seq,                  # (T, 5)
            "y": y_seq,                  # (T,)
            "loss_mask": loss_mask,      # (T,)
            "mask_30_30": mask_30_30,    # (T,)
            "length": T,
        }


def collate_matches(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad variable-length match sequences in a batch to max_T."""
    batch_size = len(batch)
    max_T = max(item["length"] for item in batch)
    D_s = batch[0]["s"].shape[1]

    x_pad = torch.zeros((batch_size, max_T, 4), dtype=torch.float32)
    s_pad = torch.zeros((batch_size, max_T, D_s), dtype=torch.float32)
    z_pad = torch.zeros((batch_size, max_T, 2), dtype=torch.float32)
    c_pad = torch.zeros((batch_size, max_T, 5), dtype=torch.float32)
    y_pad = torch.zeros((batch_size, max_T), dtype=torch.float32)
    mask_pad = torch.zeros((batch_size, max_T), dtype=torch.float32)
    mask_30_30_pad = torch.zeros((batch_size, max_T), dtype=torch.bool)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)

    for i, item in enumerate(batch):
        T = item["length"]
        x_pad[i, :T] = item["x"]
        s_pad[i, :T] = item["s"]
        z_pad[i, :T] = item["z"]
        c_pad[i, :T] = item["c"]
        y_pad[i, :T] = item["y"]
        mask_pad[i, :T] = item["loss_mask"]
        mask_30_30_pad[i, :T] = item["mask_30_30"]

    return {
        "x": x_pad,
        "s": s_pad,
        "z": z_pad,
        "c": c_pad,
        "y": y_pad,
        "loss_mask": mask_pad,
        "mask_30_30": mask_30_30_pad,
        "lengths": lengths,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    train_path = root / "data/processed/train.parquet"

    train_df = pd.read_parquet(train_path)
    draw_vocab = build_draw_vocab(train_df)

    dataset = TennisMatchDataset(train_path, draw_vocab=draw_vocab, lam=20.0)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_matches)

    batch = next(iter(loader))
    for k, v in batch.items():
        print(f"{k:12s}: {tuple(v.shape)} ({v.dtype})")
