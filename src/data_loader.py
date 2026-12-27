"""Load, merge, validate, and deduplicate historical PCSO 6-ball lotto datasets."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd


@dataclass(frozen=True)
class GameSpec:
    code: str
    name: str
    csv_slug: str
    json_filename: str
    max_ball: int
    pick_count: int = 6


GAMES: Dict[str, GameSpec] = {
    "6-58": GameSpec("6-58", "Ultra Lotto 6/58", "ultra-lotto-658", "6-58.json", 58),
    "6-55": GameSpec("6-55", "Grand Lotto 6/55", "grand-lotto-655", "6-55.json", 55),
    "6-49": GameSpec("6-49", "Super Lotto 6/49", "super-lotto-649", "6-49.json", 49),
    "6-45": GameSpec("6-45", "Mega Lotto 6/45", "mega-lotto-645", "6-45.json", 45),
    "6-42": GameSpec("6-42", "Lotto 6/42", "lotto-642", "6-42.json", 42),
}


def _parse_numbers(raw: str | List[str], max_ball: int) -> List[int] | None:
    if isinstance(raw, list):
        parts = [str(x).strip() for x in raw]
    else:
        parts = [x.strip() for x in str(raw).replace(",", "-").split("-") if x.strip()]
    if len(parts) != 6:
        return None
    try:
        nums = sorted(int(p) for p in parts)
    except ValueError:
        return None
    if len(set(nums)) != 6:
        return None
    if nums[0] < 1 or nums[-1] > max_ball:
        return None
    return nums


def load_all_games(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Merge CSV snapshot (2022–mid-2026) and JSON feeds (2024–Dec 2026)."""
    csv_path = data_dir / "verified-pcso-draw-results-snapshot.csv"
    merged_dir = data_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    # Index CSV rows by slug
    csv_records: Dict[str, Dict[str, List[int]]] = {g.code: {} for g in GAMES.values()}
    slug_to_code = {g.csv_slug: g.code for g in GAMES.values()}

    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                slug = (row.get("lottery_slug") or "").strip()
                if slug not in slug_to_code:
                    continue
                code = slug_to_code[slug]
                spec = GAMES[code]
                draw_date = (row.get("draw_date") or "").strip()
                nums = _parse_numbers(row.get("winning_numbers", ""), spec.max_ball)
                if draw_date and nums:
                    csv_records[code][draw_date] = nums

    result: Dict[str, pd.DataFrame] = {}
    for code, spec in GAMES.items():
        json_records: Dict[str, tuple[List[int], float | None, int | None]] = {}
        json_path = data_dir / spec.json_filename
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            for item in payload.get("draws", []):
                draw_date = str(item.get("date", "")).strip()
                nums = _parse_numbers(item.get("numbers", []), spec.max_ball)
                if draw_date and nums:
                    jackpot = item.get("jackpot")
                    winners = item.get("winners")
                    json_records[draw_date] = (
                        nums,
                        float(jackpot) if jackpot is not None else None,
                        int(winners) if winners is not None else None,
                    )

        # Cross-check overlapping dates
        overlap_dates = set(csv_records[code]).intersection(json_records)
        mismatches = 0
        for d in overlap_dates:
            if csv_records[code][d] != json_records[d][0]:
                mismatches += 1

        # Combine (prefer json_records for overlap since it includes jackpot/winners & official feed)
        all_dates = sorted(set(csv_records[code]).union(json_records))
        rows = []
        for d in all_dates:
            if d in json_records:
                nums, jackpot, winners = json_records[d]
                source = "pcso-json"
            else:
                nums = csv_records[code][d]
                jackpot, winners = None, None
                source = "lottolens-csv"
            rows.append(
                {
                    "draw_date": d,
                    "b1": nums[0],
                    "b2": nums[1],
                    "b3": nums[2],
                    "b4": nums[3],
                    "b5": nums[4],
                    "b6": nums[5],
                    "sum": sum(nums),
                    "spread": nums[5] - nums[0],
                    "odd_count": sum(n % 2 for n in nums),
                    "jackpot": jackpot,
                    "winners": winners,
                    "source": source,
                }
            )

        df = pd.DataFrame(rows)
        df["draw_date"] = pd.to_datetime(df["draw_date"])
        df = df.sort_values("draw_date").reset_index(drop=True)
        df.attrs["overlap_count"] = len(overlap_dates)
        df.attrs["overlap_mismatches"] = mismatches
        df.attrs["spec"] = spec

        out_csv = merged_dir / f"{code}_merged.csv"
        df.to_csv(out_csv, index=False)
        result[code] = df

    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data"
    games = load_all_games(base)
    for code, df in games.items():
        spec = df.attrs["spec"]
        print(
            f"{spec.name:18s} | {len(df):4d} draws | "
            f"{df['draw_date'].min().date()} -> {df['draw_date'].max().date()} | "
            f"overlap={df.attrs['overlap_count']} mismatches={df.attrs['overlap_mismatches']}"
        )
