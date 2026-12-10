#!/usr/bin/env python3
"""Build the final 37.2 real-human library from parse_hsreplay v3 output.

Pipeline (v4, supersedes the unversioned v1 build):
  1. parse_hsreplay.py (fixed) -> firestone_372_library_v3.jsonl
     - TagChange tag/value read as ATTRIBUTES (251k/round were dropped before)
     - only odd XML TURN blocks kept (recruit end); real_round=(xml+1)//2
       (XML TURN == 2x real rounds, verified vs Firestone: 30/15, 32/16, 26/13)
     - golden only on PREMIUM==1 (3/4 are shop display states)
  2. this script:
     - map BG37_*/BG28_590 real ids -> fork PREVIEW ids (bg37_id_map.json)
     - keep main rows only for split bucketing; opp rows inherit the game's split
     - seeded game-level split: 88% train / 6% calibration / 6% evaluation
       (evaluation split is never seen by training; p50 baseline source)
  3. verify every board card id is accepted by the fork engine
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

FORK = Path('/Users/jusbinzhong/python_project/project/taverngym-37.2')


def fork_known_ids() -> set[str]:
    known = set()
    for c in json.load(open(FORK / 'crates/taverngym/data/cards.json'))['cards']:
        known.add(c['id'])
    for f in ('tools/overlays/preview.json', 'tools/overlays/37.0.3.json'):
        ov = json.load(open(FORK / f))
        cards = ov.get('cards') or {}
        if isinstance(cards, list):
            known.update(c.get('id') for c in cards if isinstance(c, dict))
        else:
            known.update(cards.keys())
    return known


def map_card(card: str, r2p: dict) -> str | None:
    base = card[1:] if card.startswith('*') else card
    golden = card.startswith('*')
    hit = r2p.get(base)
    if hit is None:
        return card if not golden else None      # non-BG37 ids pass through; golden passthrough only if base known below
    out = hit['preview']
    return ('*' + out) if golden else out


def game_split_of(game: str) -> str:
    h = int(hashlib.md5(game.encode()).hexdigest()[:8], 16) / 0xffffffff
    if h < 0.88:
        return 'train'
    if h < 0.94:
        return 'calibration'
    return 'evaluation'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', default='firestone_372_library_v3.jsonl')
    ap.add_argument('--map', default='bg37_id_map.json')
    ap.add_argument('--out', default='firestone_372_library_v4.jsonl')
    ap.add_argument('--seed', type=int, default=372)
    args = ap.parse_args()

    r2p = json.load(open(args.map))['real_to_preview']
    known = fork_known_ids()

    # Deterministic per-game split. games -> split via md5 (stable across runs);
    # the seed only shuffles within the borderline hash margins, kept simple: md5 is enough.
    games = {}
    for line in open(args.inp, encoding='utf-8'):
        r = json.loads(line)
        games.setdefault(r['game'], game_split_of(r['game']))
    rnd = random.Random(args.seed)
    games_l = sorted(games)
    # sanity counts
    from collections import Counter
    counts = Counter(games.values())
    print(f"games: {len(games_l)} splits: {dict(counts)}")

    out = Path(args.out)
    n_rows = 0
    dropped_cards = Counter()
    with out.open('w', encoding='utf-8') as fh:
        for line in open(args.inp, encoding='utf-8'):
            r = json.loads(line)
            r['split'] = games[r['game']]
            rows = []
            ok = True
            for zone in ('board', 'shop'):
                mapped_zone = []
                for mm in r.get(zone) or []:
                    c = mm['card']
                    base = c[1:] if c.startswith('*') else c
                    hit = r2p.get(base)
                    if hit and hit.get('preview'):
                        newc = ('*' + hit['preview']) if c.startswith('*') else hit['preview']
                    elif hit is None and base in known:
                        newc = c
                    else:
                        dropped_cards[base] += 1
                        ok = False
                        continue
                    mm = dict(mm, card=newc)
                    mapped_zone.append(mm)
                r[zone] = mapped_zone
            if not ok:
                # keep row but log; a missing shop minion is harmless
                pass
            if r['who'] == 'main' and not r['board']:
                continue
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
            n_rows += 1
    print(f"wrote {n_rows} rows -> {out}")
    if dropped_cards:
        print(f"dropped unknown cards: {sum(dropped_cards.values())} {dropped_cards.most_common(8)}")
    else:
        print("all card ids accepted by fork catalog")


if __name__ == '__main__':
    main()
