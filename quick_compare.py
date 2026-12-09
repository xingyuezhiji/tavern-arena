"""快速对比实验（SoloEnv 版）：baseline vs 血线优化 vs 压缩微调

用 taverngym.SoloEnv(相同seed) 保证各策略面对完全相同的对手和商店，
这样名次差异完全来自策略本身。

Usage:
  python quick_compare.py --games 128 --workers 4
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
from multiprocessing import Pool

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
AUTO_TAVERN = os.environ.get("AUTO_TAVERN",
    "/Users/jusbinzhong/python_project/project/AutoTavern")
sys.path.insert(0, AUTO_TAVERN)
sys.path.insert(0, _THIS_DIR)

import taverngym
from action_limits import limit_action_mask
from selfplay import no_move_guard

FEATURE_DIM = 4017
CARD_DIM = 447
ACTION_DIM = 245


# ============================================================
# 策略函数构造器
# ============================================================

def make_policy(policy_name: str, checkpoint: str, no_compress: bool = False):
    """返回 act(obs, ctx) -> action 函数。"""
    import torch
    os.environ["TAVERN_BC_CHECKPOINT"] = checkpoint
    if no_compress:
        os.environ["TAVERN_BC_NO_COMPRESS"] = "1"
    else:
        os.environ.pop("TAVERN_BC_NO_COMPRESS", None)

    from tavern_bc_runtime import _load_model, _DEVICE
    model = _load_model()
    device = _DEVICE

    from selfplay import GuideContext, guide_shapings
    from selfplay import (
        T0_HERO, RACE_SCORE, GIFT_KEYWORDS,
        ACT_UPGRADE, ACT_REFRESH, ACT_CHOOSE_BASE,
        ACT_HERO_POWER_0, ACT_HERO_POWER_1, ACT_BUY_BASE, ACT_SELL_BASE,
    )
    from selfplay import _me, _classify_gift_option

    _GuideContext = GuideContext  # 绑到外层变量，避免闭包作用域问题

    def baseline_guide_shaping_func(game, seat, mask, logits, ctx):
        """旧版攻略塑形（没有 mid_hp_warn 增强）。"""
        tags = {}
        l = logits.copy()
        turn = int(game.turn)
        has_choose = bool(mask[ACT_CHOOSE_BASE:ACT_CHOOSE_BASE + 16].any())
        view = ctx.snapshot(game, seat, turn, refresh=has_choose)
        me = _me(view)
        hero = T0_HERO.get((me.get("hero") or {}).get("id"))
        if hero:
            tags[f"hero_{hero}"] = True
        health = int(me.get("health") or 30) + int(me.get("armor") or 0)
        tier = int(me.get("tier") or 1)
        gold = int(me.get("gold") or 0)
        upgrade_price = int(me.get("upgrade_price") or 0)
        races = view.get("lobby_races") or []
        race_best = max((RACE_SCORE.get(r, 3) for r in races), default=3)
        if race_best >= 5:
            tags["race_strong_pool"] = True
        low_hp = health <= 15
        dead_gold = upgrade_price > 0 and gold - upgrade_price < 3

        def up(delta):
            if mask[ACT_UPGRADE]:
                l[ACT_UPGRADE] += delta
        def push(delta, tag, act=ACT_REFRESH):
            if mask[act]:
                l[act] += delta
                tags[tag] = True

        if turn == 1 and tier < 2:
            up(3.0)
            tags["guide_T2_upgrade_t2"] = True
        if turn in (2, 3):
            tn = turn + 1
            push(1.5, f"guide_T{tn}_refresh")     # 37.2 无黑赐：刷新找战力
        if turn == 4:
            if tier < 3:
                up(2.0)
                tags["guide_T5_upgrade_t3"] = True
            push(1.0, "guide_T5_refresh")
        if turn == 5 and tier < 4:
            up(2.0)  # 旧版：无条件升四
            tags["guide_T6_after_trinket_upgrade"] = True
        if turn == 6 and tier < 5:
            if low_hp:
                up(-1.5)
                tags["guide_T7_hold_low_hp"] = True
            else:
                up(1.8)
                tags["guide_T7_push_t5"] = True
        if turn == 6:
            push(1.0, "guide_T7_refresh")
        if 7 <= turn <= 9:
            if tier >= 6:
                up(-4.0)
                tags["guide_T8_no_t6"] = True
            elif tier >= 5:
                up(-3.0)
                tags["guide_T8_no_t6"] = True
            up(-1.0)
            push(1.5, "guide_T8_refresh_key")
        if dead_gold and turn <= 9 and mask[ACT_UPGRADE]:
            up(-2.5)
            tags["guide_no_upgrade_no_gold"] = True

        hp_delta = 2.0
        if hero in ("marin", "zerek", "gallywix", "akazamzarak", "putricide"):
            hp_delta = 3.5
        for hp_act in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
            if mask[hp_act]:
                l[hp_act] += hp_delta

        if has_choose:
            kind = ((me.get("pending") or {}).get("kind"))
            options = (me.get("pending") or {}).get("options") or []
            for i, opt in enumerate(options[:16]):
                ci = ACT_CHOOSE_BASE + i
                if ci >= len(mask) or not mask[ci]:
                    continue
                if isinstance(opt, dict):
                    gtag, weight = _classify_gift_option(opt)
                else:
                    gtag, weight = None, 0.0
                l[ci] += 0.3 + weight
                if gtag:
                    tags[f"gift_{kind}_{gtag}"] = True

        if hero == "putricide":
            if turn == 4 and tier < 3:
                up(1.0)
            for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
                if mask[hp]:
                    l[hp] += 1.2
        elif hero == "zerek":
            if 1 <= turn <= 6:
                for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
                    if mask[hp]:
                        l[hp] += 2.0
        elif hero == "marin":
            if turn == 4:
                for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
                    if mask[hp]:
                        l[hp] += 2.5
                tags["hero_marin_trinket_t5"] = True
            if turn >= 4 and mask[ACT_REFRESH]:
                l[ACT_REFRESH] += 0.8
        elif hero == "gallywix":
            if gold <= 6:
                for si in range(ACT_SELL_BASE, ACT_SELL_BASE + 7):
                    if mask[si]:
                        l[si] += 1.2
                tags["hero_gallywix_sell_economy"] = True
        elif hero == "akazamzarak":
            for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
                if mask[hp]:
                    l[hp] += 2.5 if turn <= 3 else 0.8
            if turn <= 3:
                tags["hero_akazamzarak_early_secret"] = True

        if race_best >= 5 and turn >= 2:
            for bi in range(ACT_BUY_BASE, ACT_BUY_BASE + 8):
                if mask[bi]:
                    l[bi] += 0.5
        elif race_best <= 2 and turn >= 3 and mask[ACT_REFRESH]:
            l[ACT_REFRESH] += 0.4

        l[~mask] = -np.inf
        return l, tags

    def act(obs, ctx):
        features = obs["features"]
        cards = obs["cards"]
        mask = limit_action_mask(features, np.asarray(obs["action_mask"], dtype=bool))
        mask = no_move_guard(mask)

        f = torch.from_numpy(features).unsqueeze(0).to(device)
        c = torch.from_numpy(cards).long().unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(f, c)[0].cpu().numpy().copy()

        if policy_name == "raw":
            pass
        elif policy_name == "baseline_guided":
            # 构造 game shim
            class _Shim:
                pass
            game = _Shim()
            game.turn = ctx["turn"]
            from selfplay import GuideContext
            from selfplay import GuideContext
            gctx = ctx["state"].setdefault("guide", GuideContext())
            # 用 view 构造 snapshot
            import json
            class _GameShim:
                def __init__(self, turn, view):
                    self.turn = turn
                    self._view = view if isinstance(view, str) else json.dumps(view, ensure_ascii=False)
                def player_view(self, seat):
                    return self._view
            g = _GameShim(ctx["turn"], ctx["player_view"])
            logits, _ = baseline_guide_shaping_func(g, ctx["seat"], mask, logits, gctx)
        elif policy_name == "hp_optimized":
            from selfplay import guide_shapings
            import json
            class _GameShim:
                def __init__(self, turn, view):
                    self.turn = turn
                    self._view = view if isinstance(view, str) else json.dumps(view, ensure_ascii=False)
                def player_view(self, seat):
                    return self._view
            from selfplay import GuideContext
            gctx = ctx["state"].setdefault("guide", GuideContext())
            g = _GameShim(ctx["turn"], ctx["player_view"])
            logits, _ = guide_shapings(g, ctx["seat"], mask, logits, gctx)
        else:
            raise ValueError(policy_name)

        logits[~mask] = -np.inf
        return int(np.argmax(logits))

    return act


def play_solo(args):
    seed, policy_name, checkpoint, no_compress = args
    policy = make_policy(policy_name, checkpoint, no_compress)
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
        env.step(policy(obs, ctx))
        steps += 1

    placement = env.placement
    placement = placement() if callable(placement) else placement
    me = (json.loads(env.player_view()).get("me") or {})
    board = me.get("board") or []
    return {
        "seed": seed,
        "placement": placement,
        "turns": int(env.turn),
        "tier": me.get("tier"),
        "final_atk": sum(b.get("atk", 0) for b in board),
        "final_hp": sum(b.get("hp", 0) for b in board),
    }


def run_eval(label, policy_name, checkpoint, no_compress, games, seed_start, workers):
    tasks = [(seed_start + i, policy_name, checkpoint, no_compress) for i in range(games)]
    print(f"\n[{label}] {games} games (seed={seed_start})...", flush=True)
    t0 = time.time()
    results = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(play_solo, tasks), 1):
            results.append(r)
            if i % 20 == 0 or i == games:
                elapsed = time.time() - t0
                places = [x["placement"] for x in results if x["placement"]]
                avg = np.mean(places) if places else 0
                print(f"  [{label}] {i}/{games}, {elapsed:.0f}s, "
                      f"avg_place={avg:.2f}, {i/max(elapsed,1e-9):.2f} g/s", flush=True)

    places = np.array([x["placement"] for x in results if x["placement"]])
    turns = np.array([x["turns"] for x in results])
    atk = np.array([x["final_atk"] for x in results])
    hp = np.array([x["final_hp"] for x in results])
    summary = {
        "games": len(places),
        "avg_placement": round(float(places.mean()), 3),
        "std": round(float(places.std()), 3),
        "first_rate": round(float((places == 1).mean()), 3),
        "top4_rate": round(float((places <= 4).mean()), 3),
        "bottom4_rate": round(float((places > 4).mean()), 3),
        "eighth_rate": round(float((places == 8).mean()), 3),
        "avg_turns": round(float(turns.mean()), 1),
        "avg_final_atk": round(float(atk.mean()), 1),
        "avg_final_hp": round(float(hp.mean()), 1),
        "avg_final_total": round(float((atk + hp).mean()), 1),
    }
    return summary, results


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--seed", type=int, default=800000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baseline-ckpt", default="models/tavern_ppo_final.pt")
    ap.add_argument("--compress-ckpt", default="models/bc_compress_v1/best.pt")
    args = ap.parse_args()

    print("=" * 70)
    print("SoloEnv 对比实验（相同 seed → 相同对手/商店）")
    print("=" * 70)

    all_results = {}

    # ---- A组：攻略塑形对比（都用 baseline 模型，无压缩，公平对比攻略效果）----
    print("\n=== Group A: Guide shaping optimization (same baseline model, no compress) ===")
    for policy in ["raw", "baseline_guided", "hp_optimized"]:
        label = f"A_{policy}"
        s, _ = run_eval(label, policy, args.baseline_ckpt, no_compress=True,
                        games=args.games, seed_start=args.seed, workers=args.workers)
        all_results[label] = s
        print(f"  {label:25s} avg={s['avg_placement']:.2f}  "
              f"1st={s['first_rate']:.0%}  top4={s['top4_rate']:.0%}  "
              f"bot4={s['bottom4_rate']:.0%}  8th={s['eighth_rate']:.0%}")

    # ---- B组：压缩微调对比（都用 hp_optimized 攻略，对比模型差异）----
    if os.path.exists(args.compress_ckpt):
        print("\n=== Group B: Compression fine-tune (same hp_optimized guide) ===")
        for ckpt, label_name, no_comp in [
            (args.baseline_ckpt, "baseline_model_nocomp", True),
            (args.baseline_ckpt, "baseline_model_compress", False),
            (args.compress_ckpt, "compress_finetuned", False),
        ]:
            label = f"B_{label_name}"
            s, _ = run_eval(label, "hp_optimized", ckpt, no_compress=no_comp,
                            games=args.games, seed_start=args.seed + 20000,
                            workers=args.workers)
            all_results[label] = s
            print(f"  {label:30s} avg={s['avg_placement']:.2f}  "
                  f"1st={s['first_rate']:.0%}  top4={s['top4_rate']:.0%}  "
                  f"bot4={s['bottom4_rate']:.0%}  8th={s['eighth_rate']:.0%}")

    # ---- C组：综合最优 vs baseline ----
    print("\n=== Group C: Final comparison ===")
    a_base = all_results.get("A_baseline_guided")
    a_hp = all_results.get("A_hp_optimized")
    b_comp = all_results.get("B_compress_finetuned")

    if a_base:
        print(f"  Baseline (旧攻略+旧模型): avg={a_base['avg_placement']:.2f}, "
              f"top4={a_base['top4_rate']:.0%}, 8th={a_base['eighth_rate']:.0%}")
    if a_hp:
        delta = a_hp['avg_placement'] - a_base['avg_placement'] if a_base else 0
        print(f"  + 血线优化: avg={a_hp['avg_placement']:.2f} ({delta:+.2f}), "
              f"top4={a_hp['top4_rate']:.0%}, 8th={a_hp['eighth_rate']:.0%}")
    if b_comp and a_base:
        delta = b_comp['avg_placement'] - a_base['avg_placement']
        print(f"  + 压缩微调+血线优化: avg={b_comp['avg_placement']:.2f} ({delta:+.2f}), "
              f"top4={b_comp['top4_rate']:.0%}, 8th={b_comp['eighth_rate']:.0%}")

    with open("compare_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ Saved to compare_results.json")


if __name__ == "__main__":
    main()
