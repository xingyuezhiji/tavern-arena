"""阵容成长曲线分析 — 按回合统计战力、等级、金币、手牌数等指标。

跑 N 局，每回合记录关键指标，最后按回合汇总平均/中位数，对比论文 Fig 6。

Usage:
  python growth_curve.py --games 256 --policy guided --out growth_curve.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

def load_policy(policy_name: str):
    """返回 act(obs, ctx) -> action 函数。"""
    # 先从项目内加载 tavern_bc_runtime（带对称对数压缩），
    # 再导入 taverngym（taverngym 的 __init__.py 可能会调整 sys.path）。
    import torch
    from action_limits import limit_action_mask
    from tavern_bc_runtime import _load_model, _DEVICE

    import taverngym
    # 注册到全局，供 play_one 使用
    globals()["taverngym"] = taverngym

    if policy_name == "end":
        def act(obs, ctx):
            return 0 if obs["action_mask"][0] else int(np.argmax(obs["action_mask"]))
        return act

    if policy_name == "raw":
        model = _load_model()
        device = _DEVICE

        def act(obs, ctx):
            mask = limit_action_mask(
                obs["features"],
                np.asarray(obs["action_mask"], dtype=bool),
            )
            with torch.no_grad():
                logits = model(
                    torch.from_numpy(obs["features"]).unsqueeze(0).to(device),
                    torch.from_numpy(obs["cards"]).unsqueeze(0).to(device),
                )[0].cpu().numpy()
            return int(np.argmax(np.where(mask, logits, -np.inf)))
        return act

    if policy_name == "guided":
        import my_agent_guided as guided
        guided._load_model()

        def act(obs, ctx):
            return guided.act(obs, ctx)
        return act

    raise ValueError(f"unknown policy: {policy_name}")


def snapshot(view: dict) -> dict:
    """从 player_view 提取当前回合的关键指标。"""
    me = view.get("me") or {}
    board = me.get("board") or []
    hand = me.get("hand") or []
    atk = sum(b.get("atk", 0) for b in board)
    hp = sum(b.get("hp", 0) for b in board)
    # 统计关键词
    keywords = defaultdict(int)
    tribes = set()
    for b in board:
        for k in (b.get("keywords") or []):
            keywords[k] += 1
        for t in (b.get("races") or []):
            tribes.add(t)
    return {
        "tier": int(me.get("tier", 1)),
        "gold": int(me.get("gold", 0)),
        "health": int(me.get("health", 0)) + int(me.get("armor", 0)),
        "board_size": len(board),
        "hand_size": len(hand),
        "board_atk": atk,
        "board_hp": hp,
        "board_total": atk + hp,
        "board_avg_atk": atk / max(1, len(board)),
        "board_avg_hp": hp / max(1, len(board)),
        "shield_count": keywords.get("DIVINE_SHIELD", 0),
        "taunt_count": keywords.get("TAUNT", 0),
        "reborn_count": keywords.get("REBORN", 0),
        "windfury_count": keywords.get("WINDFURY", 0),
        "poison_count": keywords.get("POISONOUS", 0),
        "tribes": sorted(tribes),
        "tribe_count": len(tribes),
    }


def play_one(seed: int, policy_fn, collect_end_turn: bool = False) -> dict:
    """跑一局，返回 {turn: snapshot} 的成长曲线 + 最终结果。"""
    env = taverngym.SoloEnv(seed=seed, config_json=json.dumps({"preset": "37.2"}))
    env.reset(seed=seed)
    state = {}
    curve = {}
    last_turn = -1
    steps = 0

    while not env.done() and steps < 20000:
        turn = int(env.turn)
        # 每个回合开始时（首次进入该 turn）记录快照
        if turn != last_turn:
            view = json.loads(env.player_view())
            curve[turn] = snapshot(view)
            last_turn = turn

        fb, cb = env.observe2()
        obs = {
            "features": np.frombuffer(fb, dtype="<f4").copy(),
            "cards": np.frombuffer(cb, dtype="<i4").copy(),
            "action_mask": np.frombuffer(env.legal_mask(), dtype=np.uint8).astype(bool),
        }
        ctx = {
            "seat": 0,
            "turn": turn,
            "player_view": json.loads(env.player_view()),
            "state": state,
        }
        env.step(policy_fn(obs, ctx))
        steps += 1

    placement = env.placement
    placement = placement() if callable(placement) else placement
    # 最后回合再记一次（反映最终阵容）
    final_view = json.loads(env.player_view())
    curve[max(last_turn, 0)] = snapshot(final_view)

    return {
        "seed": seed,
        "placement": placement,
        "turns": last_turn,
        "curve": curve,
    }


def aggregate(results: list[dict]) -> dict:
    """按回合汇总所有局的指标。"""
    by_turn = defaultdict(list)
    for r in results:
        for turn, snap in r["curve"].items():
            by_turn[turn].append(snap)

    summary = {}
    metrics = [
        "tier", "gold", "health", "board_size", "hand_size",
        "board_atk", "board_hp", "board_total",
        "board_avg_atk", "board_avg_hp",
        "shield_count", "taunt_count", "reborn_count",
        "windfury_count", "poison_count", "tribe_count",
    ]
    for turn in sorted(by_turn.keys()):
        snaps = by_turn[turn]
        n = len(snaps)
        turn_stats = {"games": n}
        for m in metrics:
            vals = [s[m] for s in snaps]
            arr = np.array(vals)
            turn_stats[m] = {
                "mean": round(float(arr.mean()), 2),
                "median": round(float(np.median(arr)), 2),
                "std": round(float(arr.std()), 2),
                "p10": round(float(np.percentile(arr, 10)), 2),
                "p90": round(float(np.percentile(arr, 90)), 2),
            }
        summary[str(turn)] = turn_stats

    # 按名次分组的最终回合战力
    final_by_placement = defaultdict(list)
    for r in results:
        final_turn = max(int(k) for k in r["curve"].keys())
        snap = r["curve"][final_turn]
        final_by_placement[r["placement"]].append(snap["board_total"])
    placement_stats = {}
    for p in sorted(final_by_placement.keys()):
        vals = np.array(final_by_placement[p])
        placement_stats[str(p)] = {
            "games": len(vals),
            "mean_total": round(float(vals.mean()), 1),
            "median_total": round(float(np.median(vals)), 1),
        }

    # 整体统计
    placements = [r["placement"] for r in results if r["placement"]]
    return {
        "games": len(results),
        "avg_placement": round(float(np.mean(placements)), 3) if placements else 0,
        "top4_rate": round(float(np.mean([p <= 4 for p in placements])), 3) if placements else 0,
        "first_rate": round(float(np.mean([p == 1 for p in placements])), 3) if placements else 0,
        "curve_by_turn": summary,
        "final_by_placement": placement_stats,
    }


def print_table(summary: dict):
    """打印成长曲线表格（便于和论文 Fig 6 对比）。"""
    turns = sorted(summary["curve_by_turn"].keys(), key=int)
    print(f"\n{'='*100}")
    print(f"成长曲线（{summary['games']} games, avg_place={summary['avg_placement']}, "
          f"top4={summary['top4_rate']:.0%}）")
    print(f"{'='*100}")
    header = f"{'Turn':>4} {'Tier':>5} {'Gold':>5} {'HP':>5} {'#Board':>7} {'#Hand':>6} " \
             f"{'ATK':>8} {'HP':>8} {'Total':>9} {'Shield':>7} {'Tribes':>7}"
    print(header)
    print("-" * len(header))
    for t in turns:
        s = summary["curve_by_turn"][t]
        print(f"{int(t):4d} {s['tier']['mean']:5.2f} {s['gold']['mean']:5.1f} "
              f"{s['health']['mean']:5.1f} {s['board_size']['mean']:7.2f} "
              f"{s['hand_size']['mean']:6.2f} "
              f"{s['board_atk']['mean']:8.1f} {s['board_hp']['mean']:8.1f} "
              f"{s['board_total']['mean']:9.1f} "
              f"{s['shield_count']['mean']:7.2f} {s['tribe_count']['mean']:7.2f}")

    print(f"\n--- 最终回合身材 vs 名次 ---")
    for p in sorted(summary["final_by_placement"].keys(), key=int):
        d = summary["final_by_placement"][p]
        print(f"  第 {int(p):d} 名: {d['games']:3d} 局, 平均总身材={d['mean_total']:.0f}, "
              f"中位={d['median_total']:.0f}")

    # 找瓶颈：哪回合开始增长放缓
    print(f"\n--- 回合间增长（总身材增量）---")
    totals = []
    for t in turns:
        totals.append((int(t), summary["curve_by_turn"][t]["board_total"]["mean"]))
    for i in range(1, len(totals)):
        delta = totals[i][1] - totals[i-1][1]
        ratio = delta / max(1, totals[i-1][1]) * 100
        bar = "█" * int(min(ratio / 5, 20))
        print(f"  Turn {totals[i-1][0]:2d}→{totals[i][0]:2d}: +{delta:7.1f} ({ratio:5.1f}%) {bar}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--seed-start", type=int, default=200000)
    ap.add_argument("--policy", default="guided",
                    choices=["end", "raw", "guided"])
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--out", type=str, default="growth_curve.json")
    args = ap.parse_args()

    # 先设置 checkpoint 路径，再 import 模型相关模块
    if args.checkpoint:
        os.environ["TAVERN_BC_CHECKPOINT"] = args.checkpoint
    else:
        # 默认用项目内的 ppo final
        default_ckpt = os.path.join(_THIS_DIR, "models", "tavern_ppo_final.pt")
        if os.path.exists(default_ckpt):
            os.environ["TAVERN_BC_CHECKPOINT"] = default_ckpt

    print(f"[growth] policy={args.policy}, games={args.games}, "
          f"seed_start={args.seed_start}")
    policy_fn = load_policy(args.policy)

    results = []
    t0 = time.time()
    for i in range(args.games):
        seed = args.seed_start + i
        r = play_one(seed, policy_fn)
        results.append(r)
        if (i + 1) % 20 == 0 or i + 1 == args.games:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-9)
            places = [r["placement"] for r in results if r["placement"]]
            avg = np.mean(places) if places else 0
            print(f"  [{args.policy}] {i+1}/{args.games} games, {elapsed:.1f}s, "
                  f"{rate:.2f} g/s, avg_place={avg:.2f}", flush=True)

    summary = aggregate(results)
    print_table(summary)

    # 保存
    summary["meta"] = {
        "policy": args.policy,
        "games": args.games,
        "seed_start": args.seed_start,
        "checkpoint": os.environ.get("TAVERN_BC_CHECKPOINT", ""),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Saved to {args.out}")


if __name__ == "__main__":
    main()
