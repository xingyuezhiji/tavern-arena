#!/usr/bin/env python3
"""Parse Firestone/HSReplay Battlegrounds XML replays (37.2) into training assets.

Verified semantics (firestone_37_2_20261207, buildNumber 258741, single-view logs):
- <GameEntity id=K>: STEP tag 19, TURN tag 20. Round cycle:
  4 ready -> 6 start -> 17 (reveal: next opponent warband shown to client) ->
  9/10 recruit actions -> 12 combat -> 16/13 end.
- Main player (isMainPlayer="true", controller=playerID attr):
  * board  = zone 6, CARDTYPE 202=4; own zone changes are logged => full-state
    snapshot at each round is correct.
  * shop   = zone 1 (BG has no hand); bought minions leave (logged).
  * trinkets = CARDTYPE 202=42 (any zone, dedup, <=2).
  * hero   = CARDTYPE 202=3 entity.
- Opponent: only revealed around phase 17 (zone 1, full atk/hp/pos). Entities
  persist across rounds and opponent-side removals (sales/deaths) are NOT always
  logged => reconstruct best-effort: revealed-this-round entities upsert a
  persistent board; at commit keep entities still in zone 1, <=7, else drop.
- Golden: PREMIUM tag 271 != 0 -> "*" prefix. Enchantments (suffix 'e') dropped.

Output rows (jsonl), AutoTavern real_library-compatible:
  {"split","turn","who","total","board":[{card,atk,hp,pos}],"trinkets","hero","game"}
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

SYSTEM_PREFIX = ("TB_BaconShop", "TB_", "Bacon_", "BG29_813", "BG26_159pe", "PET_",
                 "BG20_GEM", "BG_ShopBuff", "BG_Consumed", "BG_OldGod")


def _tags(el) -> dict:
    return {t.get('tag'): t.get('value') for t in el.findall('Tag')}


def _clean_card(card: str, premium) -> str | None:
    if not card or card.startswith(SYSTEM_PREFIX):
        return None
    if card.endswith(('e', 'pe')):          # enchantments
        return None
    if premium and premium != '0':
        return '*' + card
    return card


def parse_replay(path: Path):
    """Return (rows, info)."""
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith('.xml'))
            root = ET.parse(BytesIO(z.read(name))).getroot()
    else:
        root = ET.parse(path).getroot()
    game = root.find('Game')
    if game is None:
        return [], {"error": "no <Game>"}

    ge = game.find('GameEntity')
    game_eid = ge.get('id') if ge is not None else None
    main_el = next((p for p in game.iter('Player') if p.get('isMainPlayer') == 'true'), None)
    if main_el is None:
        return [], {"error": "no main player"}
    main_pid = main_el.get('playerID')

    events = [el for el in game.iter()
              if el.tag in ('FullEntity', 'TagChange', 'ShowEntity')]

    ents: dict[str, dict] = {}
    turn = 0
    phase = None
    opp_board: dict[str, int] = {}          # eid -> pos (revealed)
    rows: list[dict] = []
    skipped = Counter()
    hero_card = None

    def apply(el, d):
        for t in el.findall('Tag'):
            d[t.get('tag')] = t.get('value')

    def minions_of(pid: str, zone: str):
        out = []
        for e in ents.values():
            if e.get('50') != pid or e.get('49') != zone or e.get('202') != '4':
                continue
            if e.get('47') is None or e.get('45') is None:
                continue
            card = _clean_card(e.get('card') or '', e.get('271'))
            if card is None:
                continue
            out.append((e, card))
        return out

    def snapshot_main():
        board = minions_of(main_pid, '6')
        board.sort(key=lambda ec: int(ec[0].get('263') or ec[0].get('id') or 0))
        board = board[:7]
        shop = minions_of(main_pid, '1')
        shop.sort(key=lambda ec: int(ec[0].get('263') or 0))
        shop = shop[:7]
        trinkets = []
        for e in ents.values():
            if e.get('50') != main_pid or e.get('202') != '42':
                continue
            card = _clean_card(e.get('card') or '', None)
            if card and card not in trinkets:
                trinkets.append(card)
        return board, shop, trinkets[:2]

    def commit():
        nonlocal hero_card
        if turn <= 0:
            skipped['turn0'] += 1
            return
        board, shop, trinkets = snapshot_main()
        if 1 <= len(board) <= 7:
            rows.append({"split": "train", "turn": turn, "who": "main",
                         "total": sum(int(e['47']) + int(e['45']) for e, _ in board),
                         "board": [{"card": c, "atk": int(e['47']), "hp": int(e['45']),
                                    "pos": i + 1} for i, (e, c) in enumerate(board)],
                         "shop": [{"card": c, "atk": int(e['47']), "hp": int(e['45']),
                                   "pos": i + 1} for i, (e, c) in enumerate(shop)],
                         "trinkets": trinkets, "hero": hero_card,
                         "game": path.stem, "src": "firestone_372"})
        elif board:
            skipped['main_bad_size'] += 1
        # opponent best-effort
        opp = []
        for eid, pos in opp_board.items():
            e = ents.get(eid)
            if e is None or e.get('49') != '1' or e.get('47') is None or e.get('45') is None:
                continue
            card = _clean_card(e.get('card') or '', e.get('271'))
            if card is None:
                continue
            opp.append((pos, eid, e, card))
        if 1 <= len(opp) <= 7:
            opp.sort(key=lambda t: (t[0], t[1]))
            rows.append({"split": "train", "turn": turn, "who": "opp",
                         "total": sum(int(e['47']) + int(e['45']) for _, _, e, _ in opp),
                         "board": [{"card": c, "atk": int(e['47']), "hp": int(e['45']),
                                    "pos": i + 1} for i, (_, _, e, c) in enumerate(opp)],
                         "shop": [], "trinkets": [], "hero": None,
                         "game": path.stem, "src": "firestone_372"})
        elif opp:
            skipped['opp_bad_size'] += 1

    def is_opp(v):
        return v and v != main_pid

    for el in events:
        if el.tag == 'FullEntity':
            d = {'card': el.get('cardID') or ''}
            apply(el, d)
            ents[el.get('id')] = d
            pid = d.get('50')
            if hero_card is None and pid == main_pid and d.get('202') == '3':
                hero_card = _clean_card(d['card'], None)
            if is_opp(pid) and d.get('202') == '4' and d.get('47') is not None \
                    and d.get('49') == '1':
                opp_board[el.get('id')] = int(d.get('263') or 0)
        elif el.tag == 'ShowEntity':
            d = ents.setdefault(el.get('entity'), {'card': ''})
            if el.get('cardID'):
                d['card'] = el.get('cardID')
                if is_opp(d.get('50')) and d.get('202') == '4' and d.get('47') is not None \
                        and d.get('49') == '1':
                    opp_board[el.get('entity')] = int(d.get('263') or 0)
        else:  # TagChange
            eid = el.get('entity')
            if eid == game_eid:
                if el.get('tag') == '19':
                    phase = el.get('value')
                elif el.get('tag') == '20':
                    new_turn = int(el.get('value') or 0)
                    if new_turn != turn:
                        turn = new_turn
                continue
            d = ents.get(eid)
            if d is not None:
                apply(el, d)

        # commit at end-of-recruit: entering combat prep
        if phase == '12':
            commit()
            phase = '12-committed'      # once per round

    info = {"rows": len(rows), "main": sum(1 for r in rows if r['who'] == 'main'),
            "opp": sum(1 for r in rows if r['who'] == 'opp'),
            "skipped": dict(skipped), "turns": turn, "hero": hero_card}
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+', help='.xml.zip files or directories')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-games', type=int, default=0)
    ap.add_argument('--stats-every', type=int, default=100)
    args = ap.parse_args()

    paths: list[Path] = []
    for s in args.inputs:
        p = Path(s)
        if p.is_dir():
            paths.extend(sorted(p.glob('**/*.xml.zip')))
        elif p.suffix == '.zip':
            paths.append(p)
    if args.max_games:
        paths = paths[:args.max_games]

    all_rows: list[dict] = []
    fail = 0
    for i, p in enumerate(paths, 1):
        try:
            rows, info = parse_replay(p)
            all_rows.extend(rows)
        except Exception as ex:  # noqa: BLE001
            fail += 1
            print(f"{p.name}: FAIL {ex}", file=sys.stderr)
            continue
        if args.stats_every and i % args.stats_every == 0:
            print(f"[{i}/{len(paths)}] {info}", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    by_who = Counter(r['who'] for r in all_rows)
    turns = Counter(r['turn'] for r in all_rows)
    heroes = Counter(r['hero'] for r in all_rows if r['who'] == 'main' and r['hero'])
    print(f"games={len(paths)} fail={fail} rows={len(all_rows)} {dict(by_who)}")
    print("rows per turn:", dict(sorted(turns.items())[:25]))
    print("heroes:", heroes.most_common(8))
    print(f"-> {out}")


if __name__ == '__main__':
    main()
