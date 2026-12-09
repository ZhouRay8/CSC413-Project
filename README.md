# CSC413-Project, Does Point History Improve Tennis Point Prediction?
**A Comparison of Sequence and Count Models**

* **Authors:** Sam Shojairahnama, Haozhe Huo, Jingcheng Liang, Raymond Zhou

---

## Overview
Classical tennis forecasting models rely on the assumption that points are independent and identically distributed (i.i.d.) with fixed serve-win probabilities. This project investigates whether sequential point history improves next-point probability predictions (made prior to the first serve) beyond current score states, prematch player statistics, and order-free in-match point counts.

The study covers **32,719 ATP and WTA singles matches** (4.85 million points, 2012–2017). The core code includes Static MLP, Count MLP, and LSTM, order-free and causal Transformer residuals. See the [final report](report/output/pdf/tennis-point-prediction.pdf) for the model comparisons.

---

## Local data preparation

The core code runs locally with Python, PyTorch, NumPy, pandas and PyArrow.
All data files belong under the local `data/` directory, which Git ignores.

1. From the [pinned TennisVisuals archive](https://github.com/TennisVisuals/tennis-match-data/tree/2a24523b3cf9d159d9643457aed5b1c291073bf8/point-by-point), save the four files below in `data/raw/`. Keep their filenames and row order, since the evidence tables use row IDs from this snapshot.
   - `ATP_Singles_pbp.csv`
   - `ATP_Singles_pbpx.csv`
   - `WTA_Singles_pbp.csv`
   - `WTA_Singles_pbpx.csv`
2. Request the two project-specific tables from the project authors. Save them as `data/first_server_openings.csv` and `data/reviewed_fixture_links.csv`. The first supplies opening-server evidence and the second supplies manually reviewed fixture links. The cleaning script requires both.
3. From the project root, run `python src/clean_data.py` followed by `python src/features.py`. The scripts write the cleaned archive and chronological splits to `data/processed/`.

## Match metadata

The cleaned Parquet keeps the raw tournament name, date and round alongside
the existing draw field. Fixture dates and history dates are recorded separately.

Validation and test use the same cross-match priors fitted from training
results through December 31, 2015. Training priors use results available
before the target match date. Earlier points within the evaluated match
continue to update its score and in-match features.
[Training-only preprocessing](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
· [Point-in-time availability](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
· [Fixed and rolling forecasting origins](https://doi.org/10.1016/S0169-2070(00)00065-0)

Physical fixtures are linked before the date split. Exact point sequences,
normalized player pairs and known event aliases identify most copies. The
`reviewed_fixture_links.csv` records 21 cross-date
and 450 same-date pairs whose sources agree on the fixture, ordered sets,
game winners and tiebreak points with small differences in ordinary games.
For the same-date pairs, each ordinary game differs by at most two point
edits and the match by at most seven. Each link includes source row
IDs, original dates and digests of the normalized point sequences. Each
fixture contributes at most one model row, and each eligible training fixture
contributes at most one result to history. Conflicting source rows,
including the 11 unresolved round pairs, remain in the cleaned audit table.
The earliest source date assigns the fixture to a split. The latest source
date is the conservative availability proxy when archive dates disagree.
Fixtures that straddle a split boundary stay in the audit table. For fixtures
with a single date the archive date is the available approximation, since
verified completion timestamps are unavailable across the archive. The remaining
57 similar same-day candidate pairs fall outside the reviewed linking rule.
The test split still contains 17 malformed ordinary games in 11 matches,
including six directly affected 30-30 points. These remain in the archive
evaluation cohort.

Sources of match dates include the
[Wimbledon broadcast schedule](https://espnpressroom.com/us/press-releases/2016/07/championships-wimbledon-play-middle-sunday-fourth-time-ever/)
and the [Roland Garros rain-delay report](https://ge.globo.com/tenis/noticia/2016/05/chuva-atrapalha-mais-uma-vez-e-jogo-de-djokovic-e-cancelado-no-3-set.html).

The `first_server_openings.csv` links raw row IDs
and opening games to an observed first server. The source prefixes slam: and
mcp: link to the [Grand Slam scoreboard archive](https://github.com/5ky9uy/pt-by-pt-at-grandslams/tree/9e4d468a41b7779059b4c0ad2b46ac6c39d9bfa8)
and the [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject/tree/1813a1309b7ed7ebf1c7e884b32bf675d00e4edf).
Both datasets are attributed to Jeff Sackmann / Tennis Abstract and distributed
under CC BY-NC-SA 4.0. The table also links official match reports with named
opening servers. The batch match checks both players and the complete opening
game's point-outcome sequence on the matching tournament or date. Both
structured sources must agree when they supply matching opening evidence.

The `legacy:` entries cover training main-draw matches and cite a file and
1-based CSV line from the
[legacy point-by-point archive](https://github.com/5ky9uy/tennis-pt-by-point-generic/tree/8af6ff6c4f7fcffae16cd5c3bb86539fc834186c).
Matching uses the date, tour, both player names and the entire normalized point
sequence, including game, set and tiebreak delimiters. Empty boundary
delimiters are ignored only when the complete decoded point sequence agrees.
The archive supplies the first-server name and is attributed to Jeff Sackmann / Tennis Abstract under
CC BY-NC-SA 4.0.

Player A denotes the role of the opening server. The named A and B fields are
filled only when opening evidence identifies the player. Terminal scores
validate the decoded set scores in either orientation. Unresolved names use
the corresponding training-derived tour averages for both roles. Their
completed training results update the tour aggregate. ATP's
[2016 results guide](https://www.atptour.com/-/media/files/media-guide/2017/2017-atp-media-guide-history-results-records.pdf#page=1)
and [Washington event notes](https://www.atptour.com/~/media/3e40689f6bcb4956bb0adc63eadd4f15.pdf#page=1)
resolve the conflicting surface labels for duplicate records in Stuttgart
and Washington.

The dataset encoder treats surface labels case-insensitively and recognizes
`Hardcourt` as hard court. `Indoor` alone does not specify the surface and
uses the unknown category.

Draw-phase inputs prefer explicit Main or Qualification values. Other labels
are resolved from pre-match round metadata and known round-robin final events.
A phase without enough information has a zero draw-feature vector. The draw
vocabulary is fitted only on training metadata.

Match format is inferred for this 2012–2017 singles archive from the tour,
tournament, draw, and round available before play. The men's Grand Slam main
draw, final-round Wimbledon qualifying, and the men's singles gold-medal
matches at London 2012 and Rio 2016 use best of five. Davis Cup matches use the
unknown category because the archive lacks the rubber order and tie status.
Recorded set scores can be used to audit these labels after encoding.

[Grand Slam rulebook](https://itf.uberflip.com/i/772089-2017-grand-slam-rule-book/11)
· [Wimbledon historical rules](https://www.wimbledon.com/pdf/2020_Compendium.pdf#page=296)
· [ATP singles rules](https://www.atptour.com/~/media/files/rulebook/2016/2016-atp-rulebook_chapter-i.pdf#page=1)
· [Davis Cup rules](https://www.itftennis.com/media/2256/2017-agenda.pdf#page=22)
· [London 2012](https://downloads.ctfassets.net/v8zaoys2pgzt/KByet28ZFZOWOeIk1AiAC/7f1309a660ab1275b0c4d979d2b76adb/london-2012-media-guide-final-version.pdf#page=192)
· [Rio 2016](https://www.atptour.com/-/media/files/media-guide/2017/2017-atp-media-guide-history-results-records.pdf#page=4)

## Repository structure

- [`src/`](src/) prepares matches and builds pre-point features.
- [`ai_reference/`](ai_reference/) contains the core models, training code, metrics and source notices.
- [`report/`](report/) contains the report and its published result tables.
