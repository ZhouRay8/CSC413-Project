"""Decode archived point strings and link records of the same fixture."""

import re
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_FILES = [
    (ROOT_DIR / "data/raw/ATP_Singles_pbp.csv", "ATP"),
    (ROOT_DIR / "data/raw/ATP_Singles_pbpx.csv", "ATP"),
    (ROOT_DIR / "data/raw/WTA_Singles_pbp.csv", "WTA"),
    (ROOT_DIR / "data/raw/WTA_Singles_pbpx.csv", "WTA"),
]

OUTPUT_PATH = ROOT_DIR / "data/processed/cleaned_matches.parquet"
OPENINGS_PATH = ROOT_DIR / "data/first_server_openings.csv"
FIXTURE_LINKS_PATH = ROOT_DIR / "data/reviewed_fixture_links.csv"
EVENT_ALIASES = {
    "shertogenbosch": "hertogenbosch",
    "tokyoi": "tokyo",
    "tokyoii": "tokyo2",
    "olympictournamentriodejaneiro": "olympicgames",
    "nurnberg": "nuremberg",
    "nrnberg": "nuremberg",
    "worldtourfinalslondon": "atpworldtourfinals",
    "finalssingapore": "wtachampionships",
    "zhuhai": "elitetrophy",
    "rolandgarros": "frenchopen",
}
OPENING_KEY = ["match_id", "date", "tour", "tournament", "server1", "server2", "first_game"]

def parse_recorded_sets(score_str):
    """
    Parse recorded score string (for example, '6-4 3-6 7-6(4)') into a list of (p1_games, p2_games) tuples.
    Returns None if parsing failed
    """
    if not isinstance(score_str, str):
        return None

    # Drop the parenthesized tiebreak score, as in 7-6(4).
    score_without_tiebreak = re.sub(r"\(\d+\)", "", score_str).strip()
    sets = []
    for token in score_without_tiebreak.split():
        score_match = re.match(r"^(\d+)-(\d+)$", token)
        if score_match:
            sets.append((int(score_match.group(1)), int(score_match.group(2))))

    return sets or None


def normalize_pbp_string(pbp_str):
    """
    Normalize pbp and pbpx strings into standard Sackmann tokens:
    'S' (server won), 'R' (returner won), ';' (end of game), '.' (end of set), '/' (tiebreak server switch).
    In pbpx strings, point outcomes can be encoded with serve/shot details:
      - Server wins: S, A (ace) -> 'S'
      - Returner wins: R, D (double fault) -> 'R'
    """
    if not isinstance(pbp_str, str):
        return ""
    tokens = []
    for token in pbp_str.upper():
        if token in ("S", "A"):
            tokens.append("S")
        elif token in ("R", "D"):
            tokens.append("R")
        elif token in (";", ".", "/"):
            tokens.append(token)
    return "".join(tokens)


def identity_key(value):
    name = normalize("NFKD", str(value)).casefold()
    return "".join(char for char in name if char.isascii() and char.isalnum())


def mark_fixture_copies(matches, reviewed_links):
    """Link physical fixtures while keeping the source rows available for review."""
    by_id = matches.set_index("match_id")
    by_id["_pair"] = [tuple(sorted(map(identity_key, names))) for names in by_id["players"]]
    by_id["_event"] = by_id["tournament"].map(identity_key).replace(EVENT_ALIASES)
    parents = {match_id: match_id for match_id in by_id.index}

    def root(match_id):
        while parents[match_id] != match_id:
            match_id = parents[match_id]
        return match_id

    def link(left, right):
        a, b = sorted((root(left), root(right)))
        parents[b] = a

    key = ["tour", "_event", "_pair", "_sequence"]
    copies = by_id.loc[by_id.duplicated(key, keep=False)].sort_values("date", kind="stable")
    for _, group in copies.groupby(key, sort=False):
        anchor_id, anchor_date = None, None
        for row in group.itertuples():
            if anchor_date is None or (row.date - anchor_date).days > 7:
                anchor_id, anchor_date = row.Index, row.date
            else:
                link(anchor_id, row.Index)

    for row in reviewed_links.itertuples(index=False):
        event = identity_key(row.tournament)
        event = EVENT_ALIASES.get(event, event)
        for match_id, date, digest in (
            (row.earlier_id, row.earlier_date, row.earlier_sequence_sha256),
            (row.later_id, row.later_date, row.later_sequence_sha256),
        ):
            match = by_id.loc[match_id]
            sequence = match["_sequence"].strip(".;")
            actual = (
                match["date"],
                match["tour"],
                match["_event"],
                match["round"],
                sha256(sequence.encode()).hexdigest(),
            )
            if actual != (pd.Timestamp(date), row.tour, event, row.round, digest):
                raise ValueError(f"Reviewed fixture link is stale for raw match {match_id}")
        if by_id.at[row.earlier_id, "_pair"] != by_id.at[row.later_id, "_pair"]:
            raise ValueError(f"Reviewed fixture link has different players: {row.earlier_id}, {row.later_id}")
        link(row.earlier_id, row.later_id)

    fixtures = matches["match_id"].map(root)
    dates = matches.groupby(fixtures, sort=False)["date"]
    matches["fixture_id"] = fixtures
    matches["fixture_date"] = dates.transform("min")
    matches["history_date"] = dates.transform("max")
    verified_first = matches["player_a"].notna().sort_values(ascending=False, kind="stable").index
    matches["history_duplicate"] = fixtures.loc[verified_first].duplicated()

    # Disagreeing named openings leave the selected row with anonymous roles.
    names = matches["player_a"].map(identity_key, na_action="ignore")
    conflict = names.groupby(fixtures).transform("nunique").gt(1)
    conflicting_primary = conflict & ~matches["history_duplicate"]
    evidence_columns = ["player_a", "player_b", "first_server_evidence"]
    matches.loc[conflicting_primary, evidence_columns] = None


def decode_match_points(pbp_norm, first_server_idx):
    """
    Decode a normalized point string assuming `first_server_idx` (0 for server1, 1 for server2)
    serves the very first game of the match. Use slot 0 for role-only decoding.

    Returns:
        points: list of dicts with server (0 or 1), winner (0 or 1), is_tiebreak (bool),
                and preceding score state (pts_s, pts_r, games_s, games_r, sets_s, sets_r).
        reconstructed_sets: list of (p1_games, p2_games) tuples from server1 / server2 perspective.
    """
    points = []
    reconstructed_sets = []

    sets_won = [0, 0]
    games = [0, 0]
    points_in_game = [0, 0]

    # Track who serves the current regular game (alternates every game, including after tiebreaks)
    game_server = first_server_idx
    in_tiebreak = False
    tiebreak_first_server = first_server_idx
    tiebreak_points_played = 0

    for token_index, token in enumerate(pbp_norm):
        if token == ";":
            # End of regular game: determine game winner from point count
            if points_in_game[0] > points_in_game[1]:
                games[0] += 1
            elif points_in_game[1] > points_in_game[0]:
                games[1] += 1
            points_in_game = [0, 0]
            game_server = 1 - game_server
            in_tiebreak = False
            tiebreak_points_played = 0

        elif token == ".":
            # End of set: handle tiebreak or final game if not closed by ';'
            if in_tiebreak or (points_in_game[0] > 0 or points_in_game[1] > 0):
                if points_in_game[0] > points_in_game[1]:
                    games[0] += 1
                elif points_in_game[1] > points_in_game[0]:
                    games[1] += 1
                # Next set starts with the player who did NOT serve first in the tiebreak
                if in_tiebreak:
                    game_server = 1 - tiebreak_first_server
                else:
                    game_server = 1 - game_server

            reconstructed_sets.append((games[0], games[1]))
            if games[0] > games[1]:
                sets_won[0] += 1
            elif games[1] > games[0]:
                sets_won[1] += 1

            games = [0, 0]
            points_in_game = [0, 0]
            in_tiebreak = False
            tiebreak_points_played = 0

        elif token == "/":
            # Tiebreak service change marker
            continue

        elif token in ("S", "R"):
            # At 6-6, a serve-change marker distinguishes a tiebreak from an advantage set.
            if not in_tiebreak and games == [6, 6] and points_in_game == [0, 0]:
                game = re.split(r"[.;]", pbp_norm[token_index:], maxsplit=1)[0]
                if "/" in game:
                    in_tiebreak = True
                    tiebreak_first_server = game_server
                    tiebreak_points_played = 0

            # Determine active server for this point
            if in_tiebreak:
                # First point served by tb_first_server, then alternates every 2 points
                if tiebreak_points_played == 0:
                    server = tiebreak_first_server
                else:
                    service_pair = (tiebreak_points_played - 1) // 2
                    server = (1 - tiebreak_first_server) if (service_pair % 2 == 0) else tiebreak_first_server
            else:
                server = game_server

            returner = 1 - server
            winner = server if token == "S" else returner

            points.append({
                "server": server,
                "winner": winner,
                "is_tiebreak": in_tiebreak,
                "pts_s": points_in_game[server],
                "pts_r": points_in_game[returner],
                "games_s": games[server],
                "games_r": games[returner],
                "sets_s": sets_won[server],
                "sets_r": sets_won[returner],
            })

            points_in_game[winner] += 1
            if in_tiebreak:
                tiebreak_points_played += 1

    # Flush trailing incomplete set
    if games[0] > 0 or games[1] > 0 or points_in_game[0] > 0 or points_in_game[1] > 0:
        if points_in_game[0] > points_in_game[1]:
            games[0] += 1
        elif points_in_game[1] > points_in_game[0]:
            games[1] += 1
        reconstructed_sets.append((games[0], games[1]))

    return points, reconstructed_sets


def merge_confirmed_copies(matches):
    """Merge compatible source records, preferring the richer point file."""
    # The round remains part of the key so conflicting rounds survive for review.
    fixture_key = ["date", "tour", "tournament", "players", "_sequence"]
    match_key = fixture_key + ["round"]
    candidates = matches.dropna(subset=match_key).sort_values("_pbpx", ascending=False, kind="stable")
    copies = candidates[candidates.duplicated(subset=match_key, keep=False)].copy()
    copies["_phase"] = copies["draw"].where(copies["draw"].isin(["Main", "Qualification"]))
    surface = copies["surface"].str.strip().str.title().replace({"Hardcourt": "Hard", "Hard Court": "Hard"})
    copies["_court"] = surface.where(surface.isin(["Hard", "Clay", "Grass", "Carpet"]))
    copies["_known_surface"] = copies["surface"].where(copies["_court"].notna())
    # ATP's 2016 event records resolve the conflicting court labels on these copies.
    distinct = copies.groupby(match_key, sort=False)[["_court", "_raw_first"]].transform("nunique")
    court_conflict = distinct["_court"].gt(1) & distinct["_raw_first"].gt(1)
    atp_2016 = copies["tour"].eq("ATP") & copies["date"].dt.year.eq(2016)
    official_court = copies.loc[court_conflict & atp_2016, "tournament"].map(
        {"Stuttgart": "Grass", "Washington": "Hard"}
    ).dropna()
    copies.loc[official_court.index, "_court"] = official_court
    copies.loc[official_court.index, "_known_surface"] = official_court
    groups = copies.groupby(match_key, sort=False)
    compatible = groups[["_phase", "_court"]].transform("nunique").le(1).all(axis=1)
    confirmed = copies.loc[compatible]
    names = ["player_a", "player_b", "first_server_evidence"]
    known = groups[["_phase", "_known_surface", *names]].transform("first").loc[confirmed.index]
    agree = groups["player_a"].transform("nunique").le(1).loc[confirmed.index]
    matches.loc[confirmed.index, names] = known[names].where(agree, axis=0)
    matches.loc[confirmed.index, "draw"] = known["_phase"].fillna(confirmed["draw"])
    matches.loc[confirmed.index, "surface"] = known["_known_surface"].fillna(confirmed["surface"])
    duplicate_rows = confirmed.index[confirmed.duplicated(subset=match_key)]
    return matches.drop(duplicate_rows).copy()


def main():
    # Read source files in archive order so evidence row IDs stay valid.
    raw_files = []
    for path, tour in RAW_FILES:
        df = pd.read_csv(path)
        df["tour"] = tour
        df["_pbpx"] = path.stem.endswith("_pbpx")
        raw_files.append(df)
    raw_df = pd.concat(raw_files, ignore_index=True)

    # Older exports may name the point string column differently.
    pbp_col = "pbp"
    if pbp_col not in raw_df.columns:
        pbp_col = [name for name in raw_df.columns if "pbp" in name.lower()][0]

    # Remove exact duplicate rows on (date, ordered player names, point string)
    df = raw_df.drop_duplicates(subset=["date", "server1", "server2", pbp_col]).copy()

    # Remove rows that ended in retirements
    score_upper = df["score"].astype(str).str.upper()
    retired = score_upper.str.contains(r"\bRET\b", regex=True)
    if "status" in df.columns:
        retired = retired | (df["status"].astype(str).str.upper().str.strip() == "RET")
    df = df[~retired].copy()

    # Map 'Davis' and 'Fed' surface labels to 'Unknown'
    if "surface" in df.columns:
        df["surface"] = df["surface"].fillna("Unknown").replace({"Davis": "Unknown", "Fed": "Unknown"})

    if "draw" in df.columns:
        df["draw"] = df["draw"].fillna("Unknown")

    openings = pd.read_csv(OPENINGS_PATH, keep_default_na=False)
    openings = openings.set_index(OPENING_KEY)
    openings = openings[["first_server", "evidence"]].to_dict("index")

    # Decode points and attach opening-server evidence.
    decoded_records = []
    for match_id, row in df.iterrows():
        pbp_norm = normalize_pbp_string(row[pbp_col])
        points, sets = decode_match_points(pbp_norm, first_server_idx=0)
        recorded_sets = parse_recorded_sets(row["score"])

        # The set scores check decoding in either orientation. Only opening evidence names A.
        if recorded_sets != sets and recorded_sets != [(b, a) for a, b in sets]:
            continue

        raw_first, raw_second = row["server1"], row["server2"]
        if pd.isna(raw_first) or pd.isna(raw_second):
            continue
        first_game = re.split(r"[.;]", pbp_norm, maxsplit=1)[0]
        opening_key = (
            match_id, row["date"], row["tour"], row["tournament"],
            raw_first, raw_second, first_game,
        )
        proof = openings.get(opening_key)
        player_a = proof["first_server"] if proof else None
        if proof and player_a not in (raw_first, raw_second):
            raise ValueError(f"Opening evidence for match {match_id} names another player")
        player_b = None
        if proof:
            player_b = raw_second if player_a == raw_first else raw_first

        decoded_records.append({
            "match_id": match_id,
            "date": pd.to_datetime(row["date"]),
            "tour": row["tour"],
            "surface": row.get("surface", "Unknown"),
            "draw": row.get("draw", "Unknown"),
            "tournament": row.get("tournament"),
            "round": row.get("round"),
            "players": tuple(sorted((raw_first, raw_second))),
            "player_a": player_a,
            "player_b": player_b,
            "first_server_evidence": proof["evidence"] if proof else None,
            "num_points": len(points),
            "points": points,
            "_raw_first": raw_first,
            "_pbpx": row["_pbpx"],
            "_sequence": pbp_norm,
        })

    decoded_matches = pd.DataFrame(decoded_records)
    decoded_matches = merge_confirmed_copies(decoded_matches)

    mark_fixture_copies(decoded_matches, pd.read_csv(FIXTURE_LINKS_PATH))
    decoded_matches["first_server_reversed"] = (
        decoded_matches["player_a"] != decoded_matches["_raw_first"]
    ).astype("boolean")
    decoded_matches.loc[decoded_matches["player_a"].isna(), "first_server_reversed"] = pd.NA
    decoded_matches = decoded_matches.drop(columns=["_raw_first", "_pbpx", "_sequence"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    decoded_matches["surface"] = decoded_matches["surface"].astype(str)
    decoded_matches["draw"] = decoded_matches["draw"].astype(str)
    decoded_matches.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved cleaned dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
