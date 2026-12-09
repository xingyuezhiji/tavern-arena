#!/usr/bin/env python3
"""Build BG37-era real card id -> fork PREVIEW id mapping (37.2 engine alignment).

Fork taverngym-37.2 ships 37.2 mechanics with PREVIEW_* placeholder ids
(official early-look card set). Real client logs use BG37_* / BG28_* ids.
This tool maps real ids to the fork's preview ids by (English) card name via
HearthstoneJSON, so real-replay libraries can be written into the engine.

Output: {real_id: {"preview": id, "name": en-name}} for minion/spell/hero ids
the fork can accept. Also emits the reverse and an unmatched report.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

FORK = Path('/Users/jusbinzhong/python_project/project/taverngym-37.2')


def fetch_hsjson(url="https://api.hearthstonejson.com/v1/latest/enUS/cards.json"):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def load_fork_ids():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='bg37_id_map.json')
    args = ap.parse_args()

    hs = fetch_hsjson()
    name2real = {}
    real2name = {}
    for c in hs:
        cid = c['id']
        if not (cid.startswith('BG37_') or cid.startswith('BG28_590')):
            continue
        if c.get('type') in ('ENCHANTMENT', 'HERO_POWER'):
            continue
        name = c.get('name')
        if not name:
            continue
        real2name[cid] = name
        if not cid.endswith('_G'):
            name2real.setdefault(name, cid)

    pv = json.load(open(FORK / 'tools/overlays/preview.json'))['cards']
    by_name = {}
    for c in pv:
        by_name.setdefault(c['name'], c['id'])

    def golden_of(preview_id):
        base = preview_id
        cand = base + '_G'
        return cand if cand in load_fork_ids() else None

    mapping = {}
    unmatched = []
    for c in pv:
        real = name2real.get(c['name'])
        if real:
            mapping[real] = {"preview": c['id'], "name": c['name']}
            rg = real + '_G'
            pg = golden_of(c['id'])
            if rg in real2name and pg:
                mapping[rg] = {"preview": pg, "name": c['name'] + ' (golden)'}
        else:
            unmatched.append((c['id'], c['name']))
    # special: BG28_590 Emerald Proto-Whelp == PREVIEW_076 (returning card)
    for c in pv:
        if c['id'] in ('PREVIEW_076',):
            mapping.setdefault('BG28_590', {"preview": 'PREVIEW_076', "name": c['name']})
            mapping.setdefault('BG28_590_G', {"preview": 'PREVIEW_076_G', "name": c['name'] + ' (golden)'})

    known = load_fork_ids()
    extra_real = {}
    # also map any real id already known to the fork (no-op but useful for library)
    out = {
        "meta": {
            "source": "hearthstonejson latest enUS + fork preview overlay",
            "preview_mapped": len(mapping),
            "preview_unmatched": unmatched,
        },
        "real_to_preview": mapping,
        "real_names": real2name,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"mapped {len(mapping)} preview<->real ids -> {args.out}")
    print(f"unmatched preview cards: {len(unmatched)}")
    for pid, name in unmatched:
        print('  ', pid, name)


if __name__ == '__main__':
    main()
