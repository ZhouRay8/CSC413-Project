# Sensitivity analyses: results data note

December 4, 2026 · AI-generated data note (numbers, settings, file locations). The report text must be written by the team. Updated the same day: the simulator and the external converter now decode points with the team's `decode_match_points`; regenerated simulated data was identical, and the external numbers below come from the rebuilt file (run `robust-20261204c`).

All log-loss differences are in units of 10⁻⁴ nats, on the validation targets. A negative value means the first-named model is better. "Order-free" is the team's capacity-matched order-free residual (`ai_reference/unordered.py`) fitted on the same frozen Count MLP. Code: `CSC413-Project/sensitivity/`, `modal_simulation.py`, `modal_robustness.py`.

## 1. Planted-effect simulation

**Setup**

- **Matches:** 24,175 training and 4,392 validation matches. Each keeps a real match's metadata and priors; the points are redrawn.
- **Base process:** a logistic fit on 3,476,266 real training points, with serve prior coefficient 0.847, return prior −0.768 and WTA +0.195. A latent per-match serve strength has SD 0.256 logit, set from the extra between-match spread of real serve-win rates.
- **Planted order effect:** `δ × form`, where form = +1 or −1 for the current server winning or losing the previous point (decay 0), or an exponentially weighted average of earlier points (decay 0.7).
- **Training:** identical to the grid. Adam, batch 32, at most 30 epochs, patience 5, checkpoint chosen on validation 30–30 loss. Count MLP lr 1e-3; LSTM width 64 lr 3e-3; order-free lr 3e-3.
- **Seeds:** 3 model seeds, run on Modal L4 GPUs.

**Calibration of δ:** a previous-point effect of δ logit moves the serve-win probability by about ±δ·p(1−p), with p ≈ 0.6. The difference between winning and losing the previous point is about 2·0.24·δ:

| δ | Difference after win vs after loss |
| --- | --- |
| 0.025 | ≈ 1.2 percentage points |
| 0.05 | ≈ 2.4 percentage points |
| 0.10 | ≈ 4.8 percentage points |

**All regular validation points** (about 680,000 per condition):

| Planted effect | LSTM − order-free (mean of 3 seeds) | Seeds with 95% CI below 0 | LSTM − Count MLP | Oracle log-loss difference | Recovered fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (δ = 0) | +0.15 | 0 / 3 | −0.25 | 0 | — |
| previous point, δ = +0.025 | −0.08 | 1 / 3 | −0.47 | −0.60 | 0.78 |
| previous point, δ = +0.05 | −1.00 | 3 / 3 | −1.10 | −2.88 | 0.38 |
| previous point, δ = +0.10 | −4.18 | 3 / 3 | −4.22 | −11.29 | 0.37 |
| previous point, δ = +0.20 | −20.90 | 3 / 3 | −20.99 | −46.75 | 0.45 |
| previous point, δ = −0.10 | −5.34 | 3 / 3 | −5.54 | −11.76 | 0.47 |
| recent form, δ = +0.10 | −0.20 | 2 / 3 | −0.37 | −1.73 | 0.21 |
| recent form, δ = +0.20 | −1.55 | 3 / 3 | −1.63 | −8.25 | 0.20 |
| recent form, δ = +0.40 | −5.45 | 3 / 3 | −5.46 | −36.12 | 0.15 |

**30–30 validation points** (about 34,000 to 36,000 per condition):

| Planted effect | LSTM − order-free | Seeds with 95% CI below 0 | Oracle log-loss difference |
| --- | ---: | ---: | ---: |
| none | +0.08 | 0 / 3 | 0 |
| previous point, +0.025 | −0.37 | 0 / 3 | −1.24 |
| previous point, +0.05 | −2.72 | 3 / 3 | −3.24 |
| previous point, +0.10 | −9.08 | 3 / 3 | −8.38 |
| previous point, +0.20 | −42.69 | 3 / 3 | −42.77 |
| previous point, −0.10 | −9.36 | 3 / 3 | −10.33 |
| recent form, +0.10 | −0.50 | 0 / 3 | −1.03 |
| recent form, +0.20 | −2.17 | 3 / 3 | −3.48 |
| recent form, +0.40 | −6.03 | 3 / 3 | −9.60 |

**Other measured facts**

- **No-effect check:** with δ = 0, the LSTM beat Count MLP on all regular points in 2 of 3 seeds (−0.25), but never beat the order-free control (+0.15). A gain over Count MLP alone can therefore come from extra capacity rather than order.
- **Accuracy barely moves:** LSTM accuracy minus always-server accuracy stayed at or below +0.51 percentage points in every condition, including δ = 0.20.
- **Simulated counts are more informative than real ones:** Count MLP − Static MLP is about −14.7 in the simulation (δ = 0), versus −4.95 on real validation and −5.26 on external data.

**Real data for comparison** (from section 2, LSTM − order-free, pooled over 3 seeds):

| Data | All regular | 30–30 |
| --- | ---: | ---: |
| Validation | −0.02 [−0.04, +0.00] | −0.17 [−0.27, −0.07] |
| External Grand Slams | −0.00 [−0.02, +0.02] | −0.02 [−0.11, +0.07] |

Figure: `sim-20261204b/simulation_effects.pdf` (and `.png`). Tables: `sim-20261204b/summary.csv` (per seed) and `summary_seed_mean.csv`. Checkpoints, curves and simulated data are under each condition folder.

## 2. Real-data subgroups and external Grand Slams (no retraining)

**What was scored:** the saved grid checkpoints (seeds 0–2: Static MLP, Count MLP, selected LSTM lr 0.003 width 64), the order-free residual and the causal Transformer. Per-point losses are averaged over the seeds before a 2,000-draw whole-match paired bootstrap. There is no multiple-comparison correction.

**External data**

- **Source:** Grand Slam singles from 2017 Roland Garros to the 2023 US Open: 21 events, 4,883 matches, 877,136 regular points.
- **Licence and copy used:** Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0, read from the mirror pinned in the project README at commit 9e4d468.
- **Matches dropped:** 253 of 5,136. The main reasons are 144 game sequences that break scoring rules, 78 incomplete matches and 11 with no point data. Two more (Wimbledon 2019 and 2021) had a 12–12 final-set tiebreak, which the team's point decoder does not handle; the archive ends before that rule existed.
- **Priors:** from the team's `compute_priors`, using training results through 2015. The recomputed validation priors match the stored ones exactly. Player names are matched with the team's `identity_key`. When the archive spells a player several ways, the spelling with the most training-history matches is used. Both players have individual priors in 45% of matches; the rest use tour averages.

| Data | Points | Count − Static | LSTM − Count | LSTM − order-free | Transformer − Count | Accuracy: Count / LSTM / always server |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Validation, all regular | 642,520 | −4.95 | −0.08 [−0.17, −0.00] | −0.02 [−0.04, +0.00] | −0.09 | 59.83 / 59.83 / 59.73 |
| Validation, 30–30 | 33,818 | −6.23 | +0.44 [+0.08, +0.82] | −0.17 [−0.27, −0.07] | +0.51 | 60.20 / 60.20 / 60.07 |
| External, all regular | 877,136 | −5.26 | −0.16 [−0.23, −0.08] | −0.00 [−0.02, +0.02] | −0.19 | 61.18 / 61.18 / 61.17 |
| External, 30–30 | 44,941 | −7.60 | +0.03 [−0.30, +0.36] | −0.02 [−0.11, +0.07] | +0.07 | 60.96 / 60.97 / 60.90 |

Subgroups:

- **Groupings:** score state (0–0, 30–30, deuce, break point, server game point, other), previous point won or lost, tour, surface, format, first set versus later sets, first 60 points versus later, and, for external data, the event.
- **Count − Static:** negative in every subgroup except the first point of each external match (+0.58, where all in-match counts are still zero). Values are mostly between −1.8 and −7.8; the validation "unknown format" subgroup (5,934 points) is −16.6.
- **LSTM − order-free:** between −0.28 and +0.06 in every subgroup, with mixed signs.

Full tables: `robust-20261204b/val/robustness.csv`, `robust-20261204c/external/robustness.csv`. The paired JSON files contain subgroup sample sizes, accuracy, log loss and paired intervals.

## Known limitations of these analyses

- **Order patterns tested:** two planted forms only (previous point, recent form with decay 0.7), applied at every point. Effects that occur only at particular scores or after breaks were not simulated.
- **Simulation runs:** one simulated dataset per condition (data seed 2026). Each model seed has a separate whole-match bootstrap interval. The figure averages the three endpoints on each side. These intervals do not measure variation across regenerated datasets.
- **Oracle reference:** the reported gain compares the true simulator with the same simulator after dropping its order term. The recovered fraction also uses the fitted Count MLP as its reference and can exceed 100%.
- **Simulation versus real data:** the simulation's order-free heterogeneity is larger than in the real data (see the Count − Static values above).
- **External data:** priors are frozen at the end of 2015, and 55% of external matches use tour-average priors. Event dates are approximate start dates and are not model inputs. Tiebreaks are excluded, as in the main analysis.
- **Subgroup analysis:** no multiple-comparison correction.
