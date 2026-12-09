"""Probability metrics and paired match resampling with attributed sources."""

import numpy as np
import torch
from torch.nn import functional as F


# The original transform preserves exact bin
# membership at floating-point cutoffs such as 0.3.
def probability_from_logit(logit):
    return np.exp(-np.logaddexp(0, -logit.astype(np.float64)))


# PYTORCH LIBRARY: index_add_ accumulates counts, probabilities and wins by
# bin. PROJECT RULE: ten left-closed bins, with probability 1 in the last bin.
# https://docs.pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html
def calibration(labels, probabilities, num_bins=10):
    probabilities = torch.as_tensor(probabilities, dtype=torch.float64)
    labels = torch.as_tensor(labels, dtype=probabilities.dtype)
    bin_indices = (num_bins * probabilities).long().clamp_max(num_bins - 1)
    values = torch.stack((torch.ones_like(probabilities), probabilities, labels), dim=1)
    totals = values.new_zeros((num_bins, 3)).index_add_(0, bin_indices, values)

    probability_sum = totals[:, 1]
    observed_wins = totals[:, 2]
    ece = ((probability_sum - observed_wins).abs().sum() / probabilities.numel()).item()
    bins = [
        {
            "bin": index,
            "n": int(count),
            "mean_prediction": predicted_total / count,
            "observed_rate": wins_in_bin / count,
        }
        for index, (count, predicted_total, wins_in_bin) in enumerate(totals.tolist())
        if count
    ]
    return ece, bins


# NUMPY LIBRARY: Generator.integers and quantile.
# Keep equal-length match arrays for both comparisons,
# and divide by sampled valid points. Sample zero-point matches along with the
# others but drop draws in which the entire denominator is zero.
def paired_intervals(match_totals, bootstrap, seed):
    rng = np.random.default_rng(seed)
    sample_gains = []
    num_matches = match_totals.shape[-1]
    for start in range(0, bootstrap, 64):
        match_draws = rng.integers(num_matches, size=(min(64, bootstrap - start), num_matches))
        sample_totals = match_totals[:, match_draws].sum(axis=-1)
        nonempty = sample_totals[-1] > 0
        sample_gains.append(sample_totals[:-1, nonempty] / sample_totals[-1, nonempty])
    sample_gains = np.concatenate(sample_gains, axis=1)
    if not sample_gains.shape[1]:
        return None
    return np.quantile(sample_gains, [0.025, 0.975], axis=1)


# Package the library results using the existing JSON keys.
def summarize(frame, models, bootstrap, seed, match_ids=None):
    targets = torch.tensor(frame["label"].to_numpy(), dtype=torch.float64)
    observed_matches = frame["match_id"].to_numpy()
    if match_ids is None:
        match_ids = np.unique(observed_matches)
    # Direct NumPy calls index the matches and sum counts or losses per match.
    # https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html
    # https://numpy.org/doc/stable/reference/generated/numpy.bincount.html
    match_index = np.searchsorted(match_ids, observed_matches)
    point_counts = np.bincount(match_index, minlength=len(match_ids))
    losses, metrics = {}, {}
    for name in models:
        logits = torch.tensor(frame[name].to_numpy(), dtype=torch.float64)
        # Direct PyTorch call for pointwise BCE on logits.
        # Related explanation in CSC413 Week 1 Exercise 7(c).
        # https://utm-csc413.github.io/2026F-website/optional_exercises/w01/exercises_w01.html#exercise-7---modules-and-parameters
        losses[name] = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").numpy()
        probabilities = probability_from_logit(logits.numpy())
        # Guo et al. (2017), Eq. (3), for calibration bin weighting.
        # The bins here compare predicted and observed server-win rates.
        # https://proceedings.mlr.press/v70/guo17a.html
        ece, bins = calibration(targets, probabilities)
        metrics[name] = {
            "log_loss": float(losses[name].mean()),
            # Binary Brier score uses PyTorch MSE on probabilities.
            # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html
            "brier": F.mse_loss(torch.from_numpy(probabilities), targets).item(),
            "ece_10": ece,
            "reliability_bins": bins,
        }

    # Method reference for sampling whole matches as clusters.
    # Field and Welsh (2007): https://doi.org/10.1111/j.1467-9868.2007.00593.x
    comparisons = {}
    if bootstrap and len(point_counts) > 1:
        pairs = (("static_mlp", "count_mlp"), ("count_mlp", "lstm"))
        differences = [losses[old] - losses[new] for old, new in pairs]
        match_totals = np.stack([
            *(np.bincount(match_index, weights=delta, minlength=len(point_counts)) for delta in differences),
            point_counts,
        ])
        intervals = paired_intervals(match_totals, bootstrap, seed)
        if intervals is not None:
            for i, (old, new) in enumerate(pairs):
                comparisons[f"{new}_over_{old}"] = {
                    "log_loss_reduction": float(differences[i].mean()),
                    "paired_match_ci_95": intervals[:, i].tolist(),
                }
    return {
        "points": len(frame),
        "matches": int(np.count_nonzero(point_counts)),
        "models": metrics,
        "comparisons": comparisons,
    }
