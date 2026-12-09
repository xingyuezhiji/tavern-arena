"""Offline benchmark and holdout evaluation for the 3M checkpoint.

  python eval_holdout.py bench --games 8 --workers 1,4,8
  python eval_holdout.py eval --games 256 --workers 8 --policy raw,guided

Every game uses taverngym.SoloEnv(seed), so raw and guided see identical seeds.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("TAVERN_BC_CHECKPOINT", "models/tavern_ppo_final.pt")
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

_POLICY = None


def _init(policy_name):
    global _POLICY
    import torch

    torch.set_num_threads(1)
    if policy_name == "end":
        _POLICY = ("end",)
    elif policy_name == "raw":
        from action_limits import limit_action_mask
        from tavern_bc_runtime import _DEVICE, _load_model
        _POLICY = ("raw", _load_model(), _DEVICE, limit_action_mask)
    elif policy_name == "guided":
        import my_agent_guided as guided
        guided._load_model()
        _POLICY = ("guided", guided)
    else:
        raise ValueError(policy_name)


def _decide(obs, ctx):
    kind = _POLICY[0]
    if kind == "end":
        return 0 if obs["action_mask"][0] else int(np.argmax(obs["action_mask"]))
    if kind == "guided":
        return _POLICY[1].act(obs, ctx)

    import torch
    _, model, device, limit = _POLICY
    mask = limit(obs["features"], np.asarray(obs["action_mask"], dtype=bool))
    with torch.no_grad():
        logits = model(
            torch.from_numpy(obs["features"]).unsqueeze(0).to(device),
            torch.from_numpy(obs["cards"]).unsqueeze(0).to(device),
        )[0].cpu().numpy()
    return int(np.argmax(np.where(mask, logits, -np.inf)))


def play(seed):
    import taverngym

    env = taverngym.SoloEnv(seed=seed, config_json=json.dumps({"preset": "37.2"}))
    env.reset(seed=seed)
    state = {}
    steps = 0
    while not env.done() and steps < 20000:
        fb, cb = env.observe2()
        obs = {
            "features": np.frombuffer(fb, dtype="<f4").copy(),
            "cards": np.frombuffer(cb, dtype="<i4").copy(),
            "action_mask": np.frombuffer(env.legal_mask(), dtype=np.uint8).astype(bool),
        }
        ctx = {
            "seat": 0,
            "turn": int(env.turn),
            "player_view": json.loads(env.player_view()),
            "state": state,
        }
        env.step(_decide(obs, ctx))
        steps += 1

    placement = env.placement
    placement = placement() if callable(placement) else placement
    me = (json.loads(env.player_view()).get("me") or {})
    board = me.get("board") or []
    return {
        "seed": seed,
        "placement": placement,
        "turns": int(env.turn),
        "decisions": steps,
        "tier": me.get("tier"),
        "atk": sum(b.get("atk", 0) for b in board),
        "hp": sum(b.get("hp", 0) for b in board),
    }


def _run_pool(policy_name, seeds, workers, out_path=None):
    tasks = [(s, policy_name) for s in seeds]
    results = []
    started = time.time()
    with mp.Pool(workers, initializer=_init, initargs=(policy_name,)) as pool:
        for i, row in enumerate(pool.imap_unordered(play, seeds), 1):
            results.append(row)
            if out_path:
                with open(out_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if i % 20 == 0 or i == len(seeds):
                elapsed = time.time() - started
                print(f"[{policy_name}] {i}/{len(seeds)} games, {elapsed:.1f}s, "
                      f"{i / max(elapsed, 1e-9):.3f} games/s", flush=True)
    return results, time.time() - started


def summarize(results):
    placements = [r["placement"] for r in results if r["placement"]]
    n = len(placements)
    if not n:
        return {}
    return {
        "games": n,
        "avg_placement": round(sum(placements) / n, 3),
        "top4": round(sum(p <= 4 for p in placements) / n, 3),
        "first": round(sum(p == 1 for p in placements) / n, 3),
        "avg_turns": round(sum(r["turns"] for r in results) / n, 2),
        "avg_atk": round(sum(r["atk"] for r in results) / n, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench")
    b.add_argument("--games", type=int, default=8)
    b.add_argument("--workers", default="1,4,8")
    b.add_argument("--seed-start", type=int, default=900000)
    b.add_argument("--policy", default="end,raw")

    e = sub.add_parser("eval")
    e.add_argument("--games", type=int, default=256)
    e.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    e.add_argument("--seed-start", type=int, default=10000)
    e.add_argument("--policy", default="raw,guided")
    e.add_argument("--outdir", default="eval_holdout")

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True) if args.cmd == "eval" else None

    if args.cmd == "bench":
        seeds = list(range(args.seed_start, args.seed_start + args.games))
        for policy in args.policy.split(","):
            for workers in [int(w) for w in args.workers.split(",")]:
                _, secs = _run_pool(policy, seeds, workers)
                print(json.dumps({"policy": policy, "workers": workers,
                                  "games": len(seeds), "seconds": round(secs, 2),
                                  "games_per_sec": round(len(seeds) / secs, 3)}), flush=True)
        return

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    summary = {}
    for policy in args.policy.split(","):
        out_path = os.path.join(args.outdir, f"{policy}_{args.seed_start}_{args.games}.jsonl")
        open(out_path, "w").close()
        results, secs = _run_pool(policy, seeds, args.workers, out_path)
        summary[policy] = {**summarize(results), "seconds": round(secs, 1),
                           "games_per_sec": round(len(seeds) / secs, 3)}
        summary[policy]["placements"] = sorted(r["placement"] for r in results if r["placement"])
    print(json.dumps(summary, indent=2))
    with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
