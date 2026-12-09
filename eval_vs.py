#!/usr/bin/env python3
"""Head-to-head evaluation: two checkpoints play against each other.

Each model occupies half the 8 seats. Run N games and compare avg placement / top4 rate.

Usage:
  python3 eval_vs.py \
    --model-a models/tavern_guide_r0240.pt \
    --model-b models/bc_r0240_full/best.pt \
    --games 40
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

AUTO_TAVERN = Path(os.environ.get("AUTO_TAVERN", "/Users/jusbinzhong/python_project/project/AutoTavern"))
sys.path.insert(0, str(AUTO_TAVERN))
sys.path.insert(0, str(Path(__file__).parent))

import taverngym
from action_limits import limit_action_mask
from tavern_bc_runtime import _DEVICE

FEATURE_DIM = 4017
CARD_DIM = 447
ACTION_DIM = 245


def load_ckpt(path):
    import torch
    os.environ["TAVERN_BC_CHECKPOINT"] = path
    # hack: reload model by clearing singleton
    import tavern_bc_runtime as rt
    rt._MODEL = None
    return rt._load_model()


def pick_action(model, features, cards, mask):
    import torch
    f = torch.from_numpy(features).float().unsqueeze(0).to(_DEVICE)
    c = torch.from_numpy(cards).long().unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        logits = model(f, c)[0].cpu().numpy().copy()
    logits[~mask] = -np.inf
    return int(np.argmax(logits))


def decode_obs(obs_bytes, mask_bytes):
    features = np.frombuffer(obs_bytes[0], dtype="<f4").copy()
    cards = np.frombuffer(obs_bytes[1], dtype="<i4").copy()
    mask = np.frombuffer(mask_bytes, dtype=np.uint8).astype(bool)
    if features.shape != (FEATURE_DIM,) or cards.shape != (CARD_DIM,) or mask.shape != (ACTION_DIM,):
        raise ValueError(f"bad shapes: {features.shape}, {cards.shape}, {mask.shape}")
    mask = limit_action_mask(features, mask)
    return features, cards, mask


def play_game(seed, model_a, model_b, a_seats=(0,1,2,3), b_seats=(4,5,6,7)):
    game = taverngym.Game(seed, json.dumps({"preset": "37.2"}))
    guard = 0
    while not game.is_over() and guard < 100000:
        progressed = False
        for seat in range(game.num_players):
            if not game.needs_action(seat):
                continue
            obs = game.observe2(seat)
            mask_bytes = game.legal_mask(seat)
            features, cards, mask = decode_obs(obs, mask_bytes)
            m = model_a if seat in a_seats else model_b
            action = pick_action(m, features, cards, mask)
            if not mask[action]:
                action = int(np.argmax(mask))
            game.step(seat, action)
            progressed = True
        guard += 1
        if not progressed:
            break
    return list(game.placements())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True, help="Checkpoint A (baseline)")
    ap.add_argument("--model-b", required=True, help="Checkpoint B (challenger)")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    print(f"Loading A: {args.model_a}")
    model_a = load_ckpt(args.model_a)
    print(f"Loading B: {args.model_b}")
    model_b = load_ckpt(args.model_b)

    n_params = sum(p.numel() for p in model_a.parameters())
    print(f"Models: {n_params/1e6:.2f}M params each, device={_DEVICE}")

    a_all, b_all = [], []
    t0 = time.time()
    for gi in range(args.games):
        seed = args.seed + gi
        # Alternate seat assignment to eliminate position bias
        if gi % 2 == 0:
            pl = play_game(seed, model_a, model_b, (0,1,2,3), (4,5,6,7))
        else:
            pl = play_game(seed, model_b, model_a, (0,1,2,3), (4,5,6,7))
        # pl[0:4] = seats 0-3, pl[4:8] = seats 4-7
        if gi % 2 == 0:
            a_pl, b_pl = pl[0:4], pl[4:8]
        else:
            b_pl, a_pl = pl[0:4], pl[4:8]
        a_all.extend(a_pl)
        b_all.extend(b_pl)
        a_t4 = sum(1 for p in a_pl if p <= 4)
        b_t4 = sum(1 for p in b_pl if p <= 4)
        print(f"  game {gi+1}/{args.games}: A top4={a_t4} B top4={b_t4}  "
              f"A avg={np.mean(a_pl):.2f} B avg={np.mean(b_pl):.2f}", flush=True)

    elapsed = time.time() - t0
    a = np.array(a_all); b = np.array(b_all)
    print(f"\n{'='*60}")
    print(f"Result after {args.games} games ({elapsed:.0f}s):")
    print(f"  A ({Path(args.model_a).name}): avg={a.mean():.3f}±{a.std():.3f}  top4={sum(a<=4)}/{len(a)}={sum(a<=4)/len(a)*100:.1f}%")
    print(f"  B ({Path(args.model_b).name}): avg={b.mean():.3f}±{b.std():.3f}  top4={sum(b<=4)}/{len(b)}={sum(b<=4)/len(b)*100:.1f}%")
    diff = a.mean() - b.mean()
    winner = "B is BETTER" if diff > 0 else "A is BETTER"
    print(f"  Δ placement (A - B) = {diff:.3f}  → {winner} ({abs(diff):.3f})")
    # Lower placement = better
    a_wins = sum(1 for x in a for y in b if x < y)  # not meaningful across pairs
    # Just compare per-game means
    print(f"  Lower placement = better (1st=吃鸡, 8th=老八)")


if __name__ == "__main__":
    main()
