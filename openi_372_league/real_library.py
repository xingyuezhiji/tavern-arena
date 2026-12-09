#!/usr/bin/env python3
"""Build a simulated-opponent library from the real 10k+ rated games.

The paper (arXiv:2610.33845) reports its largest single gain from replacing
self-play opponents with "reality-calibrated libraries": each opponent seat, on
each turn, takes a real board from a library of human games instead of playing
the recruit phase. This module turns the Firestone observation dumps into that
library and samples entries by turn and strength.

Only visible fields are kept: card id, attack, health and the split the dump
already assigns (train / calibration / evaluation). Exam entries are never used
for training.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "calibration", "evaluation")


def build(observations_glob: str, out_path: str, catalog_ids: set[str] | None = None,
          game_ids: set[str] | None = None, perspective: str | None = None,
          stage: str | None = None):
    entries = []
    skipped = 0
    for path in sorted(glob.glob(observations_glob)):
        for line in Path(path).open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if game_ids is not None and record.get("game_id") not in game_ids:
                continue
            if perspective is not None and record.get("perspective") != perspective:
                continue
            if stage is not None and record.get("stage") != stage:
                continue
            board = []
            for minion in record.get("board") or []:
                card = minion.get("card_id")
                if not card or (catalog_ids is not None and card not in catalog_ids):
                    skipped += 1
                    continue
                board.append({"card": card,
                              "atk": int(minion.get("attack") or 0),
                              "hp": int(minion.get("health") or 0),
                              "pos": int(minion.get("position") or 0)})
            board.sort(key=lambda m: m["pos"])
            board = board[:7]
            if not board:
                continue
            total = sum(m["atk"] + m["hp"] for m in board)
            entries.append({
                "split": record.get("split") or "train",
                "turn": int(record.get("turn") or 0),
                "stage": record.get("stage") or "",
                "total": total,
                "board": board,
            })
    if not entries:
        raise ValueError("no observations survived library filters")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
    print(f"[library] wrote {len(entries)} entries to {out} "
          f"({out.stat().st_size / 1e6:.1f} MB), skipped {skipped} unknown cards")
    return entries


class Library:
    """Turn-indexed real boards with a graded strength ladder per turn and split."""

    def __init__(self, path: str):
        self.rows = defaultdict(list)
        for line in Path(path).open(encoding="utf-8"):
            entry = json.loads(line)
            self.rows[(entry["split"], entry["turn"])].append(entry)
        for key, rows in self.rows.items():
            rows.sort(key=lambda r: r["total"])
        if not self.rows:
            raise ValueError(f"empty library {path}")

    def _turn_rows(self, split, turn):
        rows = self.rows.get((split, turn))
        if rows:
            return rows
        turns = [t for s, t in self.rows if s == split]
        nearest = min(turns, key=lambda t: abs(t - turn))
        return self.rows[(split, nearest)]

    def sample(self, turn: int, rng, quantile: float = 0.5, jitter: float = 0.15,
               split: str = "train") -> list[dict]:
        """A real board for `turn`, near the requested strength quantile."""
        rows = self._turn_rows(split, turn)
        q = min(0.999, max(0.0, quantile + float(rng.uniform(-jitter, jitter))))
        return rows[min(len(rows) - 1, int(q * len(rows)))]["board"]

    def sample_near(self, turn: int, target_total: float, rng, span: float = 0.35,
                    split: str = "train") -> list[dict]:
        """A real board for `turn` whose total strength sits near the target.

        This is the paper's strength matching: a library seat should face the
        learner with the warband a human of similar progress would have, not
        with the median of the whole 10k+ population.
        """
        rows = self._turn_rows(split, turn)
        if target_total <= 0:
            return rows[len(rows) // 2]["board"]
        low, high = target_total * (1.0 - span), target_total * (1.0 + span)
        band = [row for row in rows if low <= row["total"] <= high]
        if band:
            return band[min(len(band) - 1, int(float(rng.uniform(0.0, 1.0)) * len(band)))]["board"]
        nearest = min(rows, key=lambda row: abs(row["total"] - target_total))
        return nearest["board"]

    def value_at(self, turn: int, quantile: float, split: str = "train") -> float:
        """Total warband strength at a fixed quantile for this turn."""
        rows = self._turn_rows(split, turn)
        q = min(0.999, max(0.0, float(quantile)))
        return float(rows[min(len(rows) - 1, int(q * len(rows)))]["total"])

    def stats(self):
        return {f"{split}@{turn}": len(rows) for (split, turn), rows in sorted(self.rows.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observations", default="observations/*.jsonl")
    ap.add_argument("--out", default="opponent_library.jsonl")
    ap.add_argument("--catalog", action="store_true",
                    help="drop cards missing from the taverngym catalog")
    ap.add_argument("--matches", default="",
                    help="optional matches.jsonl; restrict source games by build and mode")
    ap.add_argument("--build", type=int, default=0,
                    help="with --matches, retain only this client build")
    ap.add_argument("--perspective", default="",
                    help="retain one observation perspective, for example self")
    ap.add_argument("--stage", default="",
                    help="retain one state stage, for example recruitment_end_at_phase_switch")
    args = ap.parse_args()
    ids = None
    if args.catalog:
        import taverngym
        ids = {c.get("id") for c in json.loads(taverngym.catalog_json())}
    game_ids = None
    if args.matches:
        game_ids = set()
        for line in Path(args.matches).open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("gameMode") != "battlegrounds":
                continue
            if args.build and int(row.get("buildNumber") or 0) != args.build:
                continue
            game_ids.add(row["game_id"])
        if not game_ids:
            raise ValueError("no matches survived build/mode filters")
    build(args.observations, args.out, ids, game_ids,
          args.perspective or None, args.stage or None)


if __name__ == "__main__":
    main()
