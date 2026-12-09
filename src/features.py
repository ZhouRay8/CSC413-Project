"""Build chronological match splits with prematch serve and return priors."""

import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

data_path = ROOT_DIR / "data/processed/cleaned_matches.parquet"
initial_mu = 0.50
TRAIN_START = pd.Timestamp("2012-06-01")
TRAIN_END = pd.Timestamp("2015-12-31")


def smoothed_log_odds(w: int, n: int, mu: float, k: float = 200.0) -> float:
    r = (w + k * mu) / (n + k)
    return math.log(r / (1.0 - r))


def compute_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Use earlier training results to build the priors for each match."""
    player_stats = defaultdict(lambda: {
        "serve_won": 0,
        "serve_played": 0,
        "return_won": 0,
        "return_played": 0,
    })

    tour_stats = defaultdict(lambda: {
        "serve_won": 0,
        "serve_played": 0,
    })

    a_serve_priors = []
    a_return_priors = []
    b_serve_priors = []
    b_return_priors = []

    # Only eligible training fixtures can contribute to history.
    df = df.sort_values("date").reset_index(drop=True)
    result_dates = df.get("history_date", df["date"])
    duplicate = df.get("history_duplicate", pd.Series(False, index=df.index))
    in_training = df["date"].between(TRAIN_START, TRAIN_END)
    eligible = in_training & result_dates.le(TRAIN_END) & ~duplicate
    history = df.loc[eligible].assign(history_date=result_dates).sort_values("history_date")
    history_rows = iter(history.itertuples())
    pending = next(history_rows, None)
    for date, matches_on_date in df.groupby("date"):
        # Apply completed results strictly before this date.
        while pending is not None and pending.history_date < date:
            tour_totals = tour_stats[pending.tour]
            has_player_names = pd.notna(pending.player_a) and pd.notna(pending.player_b)
            if has_player_names:
                stats_a = player_stats[pending.player_a]
                stats_b = player_stats[pending.player_b]

            for point in pending.points:
                server_won = point["winner"] == point["server"]
                tour_totals["serve_played"] += 1
                if server_won:
                    tour_totals["serve_won"] += 1

                if not has_player_names:
                    continue
                if point["server"] == 0:
                    stats_a["serve_played"] += 1
                    stats_b["return_played"] += 1
                    if server_won:
                        stats_a["serve_won"] += 1
                    else:
                        stats_b["return_won"] += 1
                else:
                    stats_b["serve_played"] += 1
                    stats_a["return_played"] += 1
                    if server_won:
                        stats_b["serve_won"] += 1
                    else:
                        stats_a["return_won"] += 1
            pending = next(history_rows, None)

        # Use the same history for all matches on this date.
        for row in matches_on_date.itertuples():
            tour = tour_stats[row.tour]
            if tour["serve_played"] > 0:
                mu = tour["serve_won"] / tour["serve_played"]
            else:
                mu = initial_mu

            if pd.isna(row.player_a) or pd.isna(row.player_b):
                serve_prior = smoothed_log_odds(0, 0, mu)
                return_prior = smoothed_log_odds(0, 0, 1 - mu)
                a_serve_priors.append(serve_prior)
                a_return_priors.append(return_prior)
                b_serve_priors.append(serve_prior)
                b_return_priors.append(return_prior)
                continue

            stats_a = player_stats[row.player_a]
            stats_b = player_stats[row.player_b]
            a_serve_priors.append(smoothed_log_odds(stats_a["serve_won"], stats_a["serve_played"], mu))
            a_return_priors.append(smoothed_log_odds(stats_a["return_won"], stats_a["return_played"], 1 - mu))
            b_serve_priors.append(smoothed_log_odds(stats_b["serve_won"], stats_b["serve_played"], mu))
            b_return_priors.append(smoothed_log_odds(stats_b["return_won"], stats_b["return_played"], 1 - mu))

    df["a_serve_prior"] = a_serve_priors
    df["a_return_prior"] = a_return_priors
    df["b_serve_prior"] = b_serve_priors
    df["b_return_prior"] = b_return_priors
    return df


def main():
    cleaned = pd.read_parquet(data_path)
    df = cleaned.loc[~cleaned["history_duplicate"]].copy()
    df["date"] = df["fixture_date"]
    df = compute_priors(df)
    # Keep fixtures that straddle a fold boundary in the audit table only.
    train_period = df["date"].between(TRAIN_START, TRAIN_END)
    validation_period = df["date"].between("2016-01-01", "2016-06-30")
    test_period = df["date"].between("2016-07-01", "2017-02-18")
    training_set = df[train_period & df["history_date"].le(TRAIN_END)]
    validation_set = df[validation_period & df["history_date"].le("2016-06-30")]
    test_set = df[test_period & df["history_date"].le("2017-02-18")]

    out_dir = ROOT_DIR / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    training_set.to_parquet(out_dir / "train.parquet", index=False)
    validation_set.to_parquet(out_dir / "val.parquet", index=False)
    test_set.to_parquet(out_dir / "test.parquet", index=False)


if __name__ == "__main__":
    main()
