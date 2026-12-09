"""Local and OpenI PPO league for the 3M TavernBC policy.

Opponent pool (one lineup of 7 per game, learner seat rotates):
  bot      engine heuristic (game.bot_action)
  end      immediate end-turn baseline
  bc3m     frozen warm-start checkpoint
  guided   warm-start + guide/article logit shaping
  snap:*   historical learner snapshots
  frozen:* checkpoints from an attached opponent_pool.json manifest

Opponent weights inside a category use PFSP (harder opponents get sampled more);
--target-top4 adds a closed loop that shifts the easy/hard mixture.

Terminal reward is placement plus a composition-first board bonus:
  reward = (4.5-place)/3.5 + first_bonus*(place==1) + second_bonus*(place==2)
         + top4_bonus*(place<=4)
         + board_coef * aligned_score + stray_coef * stray_score
         + core_coef * hsreplay_core_score
         + guide_coef * (0.6*comp_score + 0.4*position_score)
         + ladder_coef * ladder_score
  hsreplay_core_score = 0.65*core coverage + 0.35*board commitment for the best
  published HSReplay comp; zero unless >= 2 distinct core pieces are present
  aligned_score = size score over comp-aligned minions only
  stray_score   = max(0, size score over the whole board - aligned_score)
  size score = 0.6*min(#minions >= 500 stats, 4)/4 + 0.4*min(#>= 1000, 2)/2
  with --board-soft 1 the headcounts are soft (each minion pays stat/threshold, capped),
  which keeps the same 500+/1000+ ceiling while still grading smaller boards
  beetle comp (>= beetle_min 甲虫 on board): only beetle minions are counted
  poison comp (>= poison_min venomous minions): size score = 0, no size bonus
  ladder_score = comp-aligned board total vs the 10k+ human median for the turn
  comp_score = best S-comp core coverage (distinct core cids / core size), 0 below 0.5
  position_score = guide placement bands (rush front, amplifiers 2nd-to-last,
  deathrattle summons last) on the learner's visible final board
  checkpoint selection uses top4 + first, so 吃鸡 is not traded away for safety
  guide_coef defaults to 0.6 and --guide-coef 0 disables the guide bonus

  python ppo_league.py smoke --init /path/to/tavern_ppo_final.pt --out league_runs/smoke
  python ppo_league.py bench --checkpoint /path/to/tavern_ppo_final.pt --games 16
  python ppo_league.py train --init /path/to/tavern_ppo_final.pt \
      --out league_runs/stage2 --rounds 24 --games 24 --board-coef 0.6
  python ppo_league.py eval --checkpoint league_runs/stage2/best.pt --games 128
  On OpenI use train_league_board_metax.py, which supplies --init/--pool-manifest
  from the attached model and writes inside the c2net output directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import taverngym  # noqa: E402

from action_limits import limit_action_mask  # noqa: E402
from league_guide import (GuideContext, article_shaping, core_cids,  # noqa: E402
                          guide_shapings, hsreplay_composition, lineup_guide)
from tavern_bc_runtime import ModelConfig, TavernBCPolicy  # noqa: E402

try:
    from meta_reward import total_bonus as _meta_total_bonus
except Exception:  # pragma: no cover - meta files are optional
    _meta_total_bonus = None

FEATURE_DIM = 4017
CARD_DIM = 447
ACTION_DIM = 245
NUM_SEATS = 8
GAME_GUARD = 50000
# 血量健康线：作为"升本 / 中期运营"奖励的开关阈值。
ECON_MIN_HEALTH = 25
# 中期血线守护：6-13 回合血量低于安全线时按缺口扣分，抑制卖血冲本。
HP_GUARD_SAFE = 25
HP_GUARD_FROM = 6
HP_GUARD_TO = 13
POISON_KEYWORDS = {"VENOMOUS", "POISONOUS"}
_BEETLE_NAMES = {"Beetle", "甲虫"}

_CATALOG = None
_SHAPE_FAILED = False


def catalog():
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = {entry["cid"]: entry for entry in json.loads(taverngym.catalog_json())}
    return _CATALOG


def decode_obs(raw_obs, raw_mask):
    features = np.frombuffer(raw_obs[0], dtype="<f4").copy()
    cards = np.frombuffer(raw_obs[1], dtype="<i4").copy()
    mask = np.frombuffer(raw_mask, dtype=np.uint8).astype(bool)
    if features.shape != (FEATURE_DIM,) or cards.shape != (CARD_DIM,) or mask.shape != (ACTION_DIM,):
        raise ValueError(f"bad obs shapes: {features.shape}, {cards.shape}, {mask.shape}")
    return features, cards, limit_action_mask(features, mask)


def placement_reward(place, top4_bonus=0.0, first_bonus=0.5, second_bonus=0.0):
    if not 1 <= place <= NUM_SEATS:
        raise ValueError(f"invalid placement {place}")
    return ((4.5 - place) / 3.5 + first_bonus * (place == 1)
            + second_bonus * (place == 2)
            + top4_bonus * (place <= 4))


@dataclass
class BoardRules:
    stat_500: int = 500
    stat_1000: int = 1000
    beetle_min: int = 2
    poison_min: int = 2
    weight_500: float = 0.6
    weight_1000: float = 0.4
    # Soft counting pays stat/threshold, so a 250-stat minion already earns half of
    # one 500+ slot. Hard counting (the literal "4~5 个 500+ 身材" rule) is nearly
    # always zero for the warm start and gives PPO no gradient.
    soft: bool = True

    def counts(self, counted):
        if self.soft:
            return (sum(min(s / self.stat_500, 1.0) for s in counted),
                    sum(min(s / self.stat_1000, 1.0) for s in counted))
        return (float(sum(s >= self.stat_500 for s in counted)),
                float(sum(s >= self.stat_1000 for s in counted)))

    def score(self, counted):
        n500, n1000 = self.counts(counted)
        return (self.weight_500 * min(n500, 4) / 4
                + self.weight_1000 * min(n1000, 2) / 2)


def _is_beetle(minion):
    if (minion.get("name_zh") or "") in _BEETLE_NAMES or (minion.get("name") or "") in _BEETLE_NAMES:
        return True
    entry = catalog().get(minion.get("cid")) or {}
    return entry.get("name") in _BEETLE_NAMES or entry.get("name_zh") in _BEETLE_NAMES


def _is_poison(minion):
    if set(minion.get("keywords") or []) & POISON_KEYWORDS:
        return True
    text = f"{minion.get('text_zh') or ''}{minion.get('text') or ''}"
    return "剧毒" in text or "Venomous" in text or "Poisonous" in text


# Median warband total (atk+hp across the visible board) per game turn,
# recomputed from the full 13120-row observation dump of the 57 10k+ ladder
# games (both `self` and `observed_opponent` boards). These are the strong-
# player per-turn bars: the learner's final board must track them, and the
# intermediate per-turn bonus below nudges the learner toward them every turn.
LADDER_TARGET_TOTAL = {
    4: 26, 5: 48, 6: 79, 7: 131, 8: 263, 9: 554, 10: 1165,
    11: 2412, 12: 4873, 13: 10176, 14: 22513, 15: 32620, 16: 23270, 17: 22403,
}

# Strength quantiles used when the simulator injects real ladder boards into
# library seats. The spread matters: a real 8-player lobby is not seven clones
# of one strength band. One or two seats are dangerous, most sit in the middle,
# a couple lag behind; the order is shuffled per game.
#
# The band widens over training: round 1 sits near p03..p55 (the learner can
# still win the early and mid turns), the final round spans p10..p95 (the real
# 10k+ ladder spread). Without the curriculum the learner loses every game from
# round 1 and PPO only sees negative advantages.
QUANTILE_CURRICULUM = (0.03, 0.55, 0.10, 0.95)  # lo_start, hi_start, lo_end, hi_end


def board_profile(game, seat, rules: BoardRules):
    """Final-board size profile used for the terminal size and guide bonuses."""
    view = json.loads(game.player_view(seat))
    board = ((view or {}).get("me") or {}).get("board") or []
    guide = lineup_guide(board)
    hsreplay = hsreplay_composition(board)
    aligned_mask = hsreplay.pop("hsreplay_aligned_mask")
    stats = [int(m.get("atk") or 0) + int(m.get("hp") or 0) for m in board]
    aligned_stats = [s for s, flag in zip(stats, aligned_mask) if flag]
    aligned_total = sum(aligned_stats)
    beetles = [m for m, s in zip(board, stats) if s and _is_beetle(m)]
    poison = [m for m, s in zip(board, stats) if s and _is_poison(m)]
    if len(poison) >= rules.poison_min:
        comp, counted, aligned_counted = "poison", [], []
    elif len(beetles) >= rules.beetle_min:
        comp, counted = "beetle", [int(m.get("atk") or 0) + int(m.get("hp") or 0) for m in beetles]
        aligned_counted = [s for m, s, flag in zip(board, stats, aligned_mask)
                           if flag and s and _is_beetle(m)]
    else:
        comp, counted, aligned_counted = "standard", stats, aligned_stats
    n500 = sum(s >= rules.stat_500 for s in counted)
    n1000 = sum(s >= rules.stat_1000 for s in counted)
    soft500, soft1000 = rules.counts(counted)
    total = sum(stats)
    raw_score = 0.0 if comp == "poison" else rules.score(counted)
    aligned_score = 0.0 if comp == "poison" else rules.score(aligned_counted)
    # Stats earned outside the committed comp are still visible but only pay a
    # fraction of the aligned board score; this is what stops a low-tier stat
    # stick pile from out-earning a real composition.
    stray_score = max(0.0, raw_score - aligned_score)
    turn = int(getattr(game, "turn", 0) or 0)
    target = LADDER_TARGET_TOTAL.get(turn)
    # log-ratio score: 0.5 at half the ladder target, 1.0 at or above it,
    # clamped so a single overgrown board does not runaway-reward.  The
    # terminal ladder term only sees comp-aligned stats; the per-turn tempo
    # shaping still tracks the whole board.
    ladder = (min(aligned_total / target, 2.0) / 2.0) if target else 0.0
    meta = {"hero": 0.0, "trinket": 0.0, "minion": 0.0, "comp": 0.0, "total": 0.0}
    if _meta_total_bonus is not None:
        me = view.get("me") or {}
        def _name(value):
            if isinstance(value, dict):
                return value.get("name_zh") or value.get("name")
            return value
        trinkets = me.get("trinkets") or []
        trinket_name = None
        trinket_tier = "高级"
        if trinkets:
            first = trinkets[0]
            if isinstance(first, dict):
                trinket_name = first.get("name_zh") or first.get("name")
                # bgbuddy uses 高级/次级 tier labels; the gym does not expose it yet,
                # so default to 高级 for the shaping lookup.
        meta = _meta_total_bonus(
            board,
            hero_name_zh=_name(me.get("hero_name_zh") or me.get("hero")),
            trinket_name_zh=trinket_name,
            trinket_tier=trinket_tier,
        )
    return {
        "comp": comp, "minions": len(stats), "sum_stats": total,
        "aligned_sum_stats": aligned_total,
        "max_stats": max(stats, default=0), "beetles": len(beetles), "poison": len(poison),
        "minions_500": n500, "minions_1000": n1000,
        "soft_500": round(soft500, 3), "soft_1000": round(soft1000, 3),
        "score": round(raw_score, 4),
        "aligned_score": round(aligned_score, 4),
        "stray_score": round(stray_score, 4),
        "ladder_turn": turn, "ladder_target": target,
        "ladder_score": round(ladder, 4),
        "guide_comp": guide["comp"], "comp_score": guide["comp_score"],
        "position_score": guide["position_score"],
        "meta_total": round(meta["total"], 4),
        "meta_hero": round(meta["hero"], 4),
        "meta_trinket": round(meta["trinket"], 4),
        "meta_minion": round(meta["minion"], 4),
        "meta_comp": round(meta["comp"], 4),
        **hsreplay,
    }


def summarize_profiles(profiles):
    if not profiles:
        return {}
    n = len(profiles)
    return {
        "avg_score": round(sum(p["score"] for p in profiles) / n, 4),
        "avg_aligned_score": round(sum(p["aligned_score"] for p in profiles) / n, 4),
        "avg_stray_score": round(sum(p["stray_score"] for p in profiles) / n, 4),
        "avg_minions_500": round(sum(p["minions_500"] for p in profiles) / n, 3),
        "avg_minions_1000": round(sum(p["minions_1000"] for p in profiles) / n, 3),
        "avg_soft_500": round(sum(p["soft_500"] for p in profiles) / n, 3),
        "avg_sum_stats": round(sum(p["sum_stats"] for p in profiles) / n, 1),
        "avg_aligned_sum_stats": round(sum(p["aligned_sum_stats"] for p in profiles) / n, 1),
        "avg_max_stats": round(sum(p["max_stats"] for p in profiles) / n, 1),
        "avg_hsreplay_core_score": round(sum(p["hsreplay_core_score"] for p in profiles) / n, 4),
        "avg_hsreplay_core_progress": round(sum(p["hsreplay_core_progress"] for p in profiles) / n, 4),
        "avg_hsreplay_commitment": round(sum(p["hsreplay_commitment"] for p in profiles) / n, 4),
        "hsreplay_comps": dict(Counter(p["hsreplay_comp"] or "none" for p in profiles)),
        "comp": dict(Counter(p["comp"] for p in profiles)),
    }


def load_policy(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw = payload["model_config"]
    cfg = ModelConfig(**{f.name: raw[f.name] for f in fields(ModelConfig) if f.name in raw})
    model = TavernBCPolicy(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


def load_policy_from_payload(payload, device="cpu"):
    raw = payload["model_config"]
    cfg = ModelConfig(**{f.name: raw[f.name] for f in fields(ModelConfig) if f.name in raw})
    model = TavernBCPolicy(cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload


def save_policy(path, model, base_payload, extra):
    model_config = dict(base_payload["model_config"])
    # 把输入是否压缩写进权重，线上 runtime 据此选择一致的预处理。
    model_config["input_compression"] = bool(getattr(model.cfg, "input_compression", False))
    torch.save({
        "model_type": base_payload.get("model_type", "TavernBCPolicy"),
        "model_config": model_config,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ruleset_id": base_payload.get("ruleset_id"),
        "catalog_sha256": base_payload.get("catalog_sha256"),
        "taverngym_build_info": taverngym.build_info(),
        "train_args": base_payload.get("train_args"),
        "metrics": base_payload.get("metrics"),
        "league": extra,
    }, path)


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, 256), nn.GELU(), nn.Linear(256, 1)
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)


def shape_logits(game, seat, mask, logits, ctx):
    """Guide + article shaping, only used by the guided opponent."""
    global _SHAPE_FAILED
    if _SHAPE_FAILED:
        return logits
    try:
        shaped, _tags = guide_shapings(game, seat, mask, logits, ctx)
        view = ctx.snapshot(game, seat, int(game.turn)) or {}
        return article_shaping(view, int(game.turn), mask, shaped)
    except Exception as exc:  # shaping must never break a training run
        _SHAPE_FAILED = True
        print(f"[league] guided shaping disabled: {exc}", file=sys.stderr, flush=True)
        return logits


class Opponent:
    def __init__(self, name, category, kind, model=None, guided=False,
                 library=None, quantile=0.5):
        self.name = name
        self.category = category
        self.kind = kind              # bot | end | policy | lib
        self.model = model
        self.guided = guided
        self.library = library        # real-human board library for kind == "lib"
        self.quantile = quantile
        self.games = 0
        self.top4 = 0
        self.sum_place = 0

    def difficulty_weight(self):
        if self.games < 4:
            return 1.0
        top4 = self.top4 / self.games
        return float(np.clip((1.0 - top4) ** 2 + 0.10, 0.15, 3.0))

    def record(self, learner_place):
        self.games += 1
        self.top4 += int(learner_place <= 4)
        self.sum_place += learner_place

    def stats(self):
        return {
            "name": self.name, "category": self.category, "games": self.games,
            "learner_top4": round(self.top4 / self.games, 3) if self.games else None,
            "learner_avg_place": round(self.sum_place / self.games, 3) if self.games else None,
            "weight": round(self.difficulty_weight(), 3),
        }


class Pool:
    def __init__(self):
        self.categories = defaultdict(list)
        self.by_name = {}

    def add(self, opponent):
        if opponent.name in self.by_name:
            raise ValueError(f"duplicate opponent {opponent.name}")
        self.categories[opponent.category].append(opponent)
        self.by_name[opponent.name] = opponent

    def add_snapshot(self, model, name, keep):
        snapshots = self.categories["snap"]
        while len(snapshots) >= keep:
            old = snapshots.pop(0)
            self.by_name.pop(old.name, None)
        self.add(Opponent(name, "snap", "policy", model=model))

    def sample_lineup(self, rng, mix, n_seats=NUM_SEATS - 1):
        cats = [c for c in mix if mix[c] > 0 and self.categories.get(c)]
        total = sum(mix[c] for c in cats)
        if not cats or total <= 0:
            raise ValueError("opponent mixture has no populated category")
        probs = np.asarray([mix[c] / total for c in cats])
        lineup = []
        for ci in rng.choice(len(cats), size=n_seats, p=probs):
            members = self.categories[cats[ci]]
            if len(members) == 1:
                lineup.append(members[0])
                continue
            weights = np.asarray([m.difficulty_weight() for m in members])
            lineup.append(members[rng.choice(len(members), p=weights / weights.sum())])
        return lineup

    def record_episode(self, lineup, learner_place):
        for opponent in lineup:
            opponent.record(learner_place)

    def stats(self):
        return [opp.stats() for cat in sorted(self.categories) for opp in self.categories[cat]]


def warn_empty_categories(pool, mix, label):
    """sample_lineup renormalises over populated categories; never let that be silent."""
    empty = [cat for cat, weight in mix.items() if weight > 0 and not pool.categories.get(cat)]
    if empty:
        print(f"[league] {label} mix asks for unpopulated categories {empty}; "
              "their weight is redistributed", flush=True)


def build_pool(payload, device, *, guided=True, pool_snapshots=(), pool_manifest=None,
               library=None):
    pool = Pool()
    # The shared library is attached to every opponent (not just the `lib`
    # category) so rollout can inject real-human boards into bot/end/policy
    # seats too, when --synth-board=1.
    pool.add(Opponent("bot", "bot", "bot", library=library))
    pool.add(Opponent("end", "end", "end", library=library))
    if library is not None:
        for name, quantile in (("lib:aligned", 0.45), ("lib:hard", 0.80), ("lib:top", 0.95)):
            pool.add(Opponent(name, "lib", "lib", library=library, quantile=quantile))
    frozen, _ = load_policy_from_payload(payload, device)
    pool.add(Opponent("bc3m", "bc3m", "policy", model=frozen, library=library))
    if guided:
        guided_model, _ = load_policy_from_payload(payload, device)
        pool.add(Opponent("guided", "guided", "policy", model=guided_model, guided=True,
                          library=library))
    for path in pool_snapshots:
        model, _ = load_policy(path, device)
        pool.add(Opponent(f"snap:{Path(path).stem}", "snap", "policy", model=model,
                          library=library))
    if pool_manifest:
        load_pool_manifest(pool, pool_manifest, device, payload)
    return pool


def load_pool_manifest(pool, manifest_path, device, base_payload):
    """Attach an OpenI opponent_pool.json (same manifest shape as train.py)."""
    manifest_path = Path(manifest_path)
    entries = json.loads(manifest_path.read_text())["policies"]
    if not entries:
        raise ValueError("historical policy pool is empty")
    for entry in entries:
        path = (manifest_path.parent / entry["file"]).resolve()
        if not path.is_file():
            raise ValueError(f"pool checkpoint missing: {path}")
        model, payload = load_policy(path, device)
        for key in ("ruleset_id", "catalog_sha256"):
            if payload.get(key) != base_payload.get(key):
                raise ValueError(f"{path.name} {key} mismatch with the training ruleset")
        name = entry.get("name") or path.stem
        pool.add(Opponent(f"frozen:{name}", "frozen", "policy", model=model))
    print(f"[league] frozen pool attached: {len(entries)} policies from {manifest_path}", flush=True)


def _batched_opponent_actions(opp, items, active, ctx_map):
    feats = torch.from_numpy(np.stack([it[2][0] for it in items])).float()
    cards = torch.from_numpy(np.stack([it[2][1] for it in items]).astype("int64"))
    masks = np.stack([it[2][2] for it in items])
    device = next(opp.model.parameters()).device
    with torch.no_grad():
        logits = opp.model(feats.to(device), cards.to(device)).float().cpu().numpy()
    actions = []
    for row, (i, seat, _obs, _raw_obs, _raw_mask) in enumerate(items):
        lg = logits[row]
        if opp.guided:
            lg = shape_logits(active[i], seat, masks[row], lg,
                               ctx_map.setdefault(id(active[i]), GuideContext()))
        lg = np.where(masks[row], lg, -np.inf)
        actions.append(int(np.argmax(lg)) if np.isfinite(lg).any() else int(np.argmax(masks[row])))
    return actions


def _single_opponent_action(opp, game, seat, obs, ctx_map):
    if opp.kind == "end":
        return 0 if obs[2][0] else int(np.argmax(obs[2]))
    device = next(opp.model.parameters()).device
    with torch.no_grad():
        logits = opp.model(
            torch.from_numpy(obs[0]).unsqueeze(0).float().to(device),
            torch.from_numpy(obs[1]).unsqueeze(0).long().to(device),
        )[0].float().cpu().numpy()
    if opp.guided:
        logits = shape_logits(game, seat, obs[2], logits, ctx_map.setdefault(id(game), GuideContext()))
    logits = np.where(obs[2], logits, -np.inf)
    if not np.isfinite(logits).any():
        return int(np.argmax(obs[2]))
    return int(np.argmax(logits))


def _debug(game, command):
    """Apply one debug command; an unsupported card must not abort a game."""
    try:
        game.debug(json.dumps(command))
        return True
    except Exception:
        return False


def sync_library_seat(game, seat, opponent, turn, rng, split, strength=None, difficulty=1.0,
                      quantile=None):
    """Give a library seat the real board a human had on this turn.

    Three modes:
    - quantile: pick the real board at a fixed strength quantile for this turn.
    - anchored (quantile + strength): the target is the learner's own warband
      on that turn times `difficulty`, but never weaker than the ladder's
      `quantile` floor. This keeps a real-ladder anchor while still letting
      the opponent scale with the learner, so the game stays winnable enough
      for PPO to see positive advantages.
    - strength matching only (no quantile): match the learner.
    """
    target = float((strength or {}).get(turn) or 0.0) * difficulty
    if quantile is not None:
        if target > 0:
            floor = opponent.library.value_at(turn, quantile, split=split)
            target = max(target, floor)
            wanted = opponent.library.sample_near(turn, target, rng, split=split)
        else:
            wanted = opponent.library.sample(turn, rng, quantile, split=split)
    elif target > 0:
        wanted = opponent.library.sample_near(turn, target, rng, split=split)
    else:
        wanted = opponent.library.sample(turn, rng, opponent.quantile, split=split)
    me = (json.loads(game.player_view(seat)) or {}).get("me") or {}
    current = me.get("board") or []
    if [(m.get("id"), int(m.get("atk") or 0), int(m.get("hp") or 0)) for m in current] == \
       [(m["card"], m["atk"], m["hp"]) for m in wanted]:
        return
    for index in range(len(current) - 1, -1, -1):
        _debug(game, {"cmd": "remove", "p": seat, "zone": "board", "index": index})
    for minion in wanted:
        _debug(game, {"cmd": "add_minion", "p": seat, "zone": "board",
                      "card": minion["card"], "atk": minion["atk"], "hp": minion["hp"]})
    # Keep library seats alive long enough for their late boards to be seen.
    if turn < 12 and int(me.get("health") or 0) < 15:
        _debug(game, {"cmd": "set_player", "p": seat, "health": 15})


def commitment_shaping(view, turn, state, commit_coef, switch_penalty, econ_bonus):
    """Early comp choice, anti flip-flop and the "spend health to level" curve.

    Turns 4-6 are where a human commits to a comp; the reward follows the same
    logic: score the available pieces of every published comp, pay for the best
    one, and charge for changing your mind after the commit window.  Level
    checkpoints pay only when the board survives them, so selling health early
    is allowed but not free.
    """
    me = (view or {}).get("me") or {}
    board = me.get("board") or []
    hand = me.get("hand") or []
    owned = {m.get("cid") for m in board + hand if m.get("cid") is not None}
    best_race, best_potential = None, 0.0
    for race, core in core_cids().items():
        if not core:
            continue
        potential = len(core & owned) / len(core)
        if potential > best_potential:
            best_race, best_potential = race, potential
    bonus = 0.0
    if 4 <= turn <= 7 and best_race is not None:
        bonus += commit_coef * best_potential
        previous = state.get("comp")
        if turn >= 5 and previous not in (None, best_race):
            bonus -= switch_penalty
        state["comp"] = best_race
    tier = int(me.get("tier") or 0)
    health = int(me.get("health") or 0)
    if econ_bonus:
        # 血线约束：升本检查点只在血量健康时才付钱。此前 turn 7/9 无论剩多少血
        # 都付 econ_bonus，等于直接奖励"卖血冲本"，与复盘里中期血线崩溃一致。
        healthy = health >= ECON_MIN_HEALTH
        if turn == 7 and tier >= 4 and healthy:
            bonus += econ_bonus
        if turn == 9 and tier >= 5 and healthy:
            bonus += econ_bonus
        # 血量告急还硬冲 5/6 本，直接倒扣。
        if 7 <= turn <= 10 and tier >= 5 and health < ECON_MIN_HEALTH:
            bonus -= econ_bonus
        # 8-10 回合冲六本属于典型的高风险打法，轻微惩罚。
        if turn <= 10 and tier >= 6:
            bonus -= 0.5 * econ_bonus
    return bonus


def _average_strength(seen):
    """Mean learner warband total per turn, used to match library opponents."""
    buckets = defaultdict(list)
    for (_game, turn), total in seen.items():
        buckets[int(turn)].append(float(total))
    return {turn: sum(values) / len(values) for turn, values in sorted(buckets.items())}


def _turn_curve(seen_strength, seen_health):
    """逐回合的随从总身材与血量均值，用于复盘中期血线/成长曲线。"""
    buckets = defaultdict(lambda: {"health": [], "board": []})
    for key, total in seen_strength.items():
        turn = int(key[1])
        buckets[turn]["board"].append(float(total))
        buckets[turn]["health"].append(float(seen_health.get(key, 0)))
    return {turn: {"health": round(sum(v["health"]) / len(v["health"]), 1),
                   "board": round(sum(v["board"]) / len(v["board"]), 1)}
            for turn, v in sorted(buckets.items())}


def rollout(learner, critic, pool, games, seed, device, *, stochastic, mix, rules,
            record=True, fixed_lineups=None, library_split="train",
            strength=None, difficulty=1.0, synth_board=True, turn_bonus_coef=0.0,
            core_turn_bonus_coef=0.0, hp_guard_coef=0.0,
            quantile_lo=0.10, quantile_hi=0.95, commit_args=None):
    # 37.2 规则（fork taverngym-37.2 的 {"preset": "37.2"}）：赛季黑赐关闭、Timewarp 回归、
    # 无赛季饰品。旧引擎（无 preset 字段）会拒绝该 config——由 config 校验报错提示。
    rules_372 = json.dumps({"preset": "37.2"})
    active = [taverngym.Game(seed + i, rules_372) for i in range(games)]
    learner_seats = [i % NUM_SEATS for i in range(games)]
    rng = np.random.default_rng(seed ^ 0x5EED)
    lineups = fixed_lineups or [pool.sample_lineup(rng, mix) for _ in range(games)]
    # Per-game strength ladder for the library seats. Shuffled so a lobbied
    # seat is not always the dangerous one. The lo/hi band is the curriculum:
    # early rounds stay near the learner's reachable range and later rounds
    # span the real ladder distribution.
    ladder_qs = np.linspace(float(quantile_lo), float(quantile_hi), NUM_SEATS - 1)
    seat_quantiles = [list(rng.permutation(ladder_qs)) for _ in range(games)]
    rows = [[] for _ in range(games)]
    guards = [0] * games
    synced = {}
    seen_strength = {}
    seen_health = {}
    commit_coef = float(getattr(commit_args, "commit_coef", 0.0)) if commit_args else 0.0
    switch_penalty = float(getattr(commit_args, "switch_penalty", 0.0)) if commit_args else 0.0
    econ_bonus = float(getattr(commit_args, "econ_bonus", 0.0)) if commit_args else 0.0
    commit_state = [{} for _ in range(games)]
    best_core_progress = [0.0] * games
    ctx_map = {}
    learner.eval()
    critic.eval()

    while True:
        pending, observations = [], []
        batches = defaultdict(list)
        progressed = False
        for i, game in enumerate(active):
            if game.is_over():
                continue
            guards[i] += 1
            if guards[i] > GAME_GUARD:
                raise RuntimeError("league game exceeded action guard")
            turn = int(game.turn)
            for seat in range(game.num_players):
                if seat == learner_seats[i] or not game.needs_action(seat):
                    continue
                opp = lineups[i][seat if seat < learner_seats[i] else seat - 1]
                # Every non-bot/end seat gets real ladder boards so the gym
                # reproduces the live ladder's strength spread instead of
                # "everyone is as strong as the learner" (which inflates top4).
                # bot/end stay weak on purpose: they are the safety floor.
                if opp.library is not None and opp.kind in ("lib", "policy"):
                    key = (i, seat)
                    if synced.get(key) != turn:
                        idx = seat if seat < learner_seats[i] else seat - 1
                        if opp.kind == "lib" or synth_board:
                            sync_library_seat(game, seat, opp, turn, rng, library_split,
                                              strength=strength,
                                              difficulty=difficulty,
                                              quantile=float(seat_quantiles[i][idx]))
                            synced[key] = turn
                if opp.kind == "bot":
                    game.step(seat, int(game.bot_action(seat)))
                elif opp.kind == "lib":
                    mask = np.frombuffer(game.legal_mask(seat), dtype=np.uint8)
                    game.step(seat, 0 if mask[0] else int(np.argmax(mask)))
                elif opp.kind == "end":
                    mask = np.frombuffer(game.legal_mask(seat), dtype=np.uint8)
                    game.step(seat, 0 if mask[0] else int(np.argmax(mask)))
                else:
                    raw_obs, raw_mask = game.observe2(seat), game.legal_mask(seat)
                    batches[opp.name].append((i, seat, decode_obs(raw_obs, raw_mask), raw_obs, raw_mask))
                progressed = True

        for name, items in batches.items():
            opp = pool.by_name[name]
            actions = _batched_opponent_actions(opp, items, active, ctx_map)
            for row, (i, seat, obs, raw_obs, raw_mask) in enumerate(items):
                # Another seat can end combat or change this view while the batch waits.
                if active[i].is_over() or not active[i].needs_action(seat):
                    continue
                cur_obs, cur_mask = active[i].observe2(seat), active[i].legal_mask(seat)
                if cur_obs != raw_obs or cur_mask != raw_mask:
                    obs = decode_obs(cur_obs, cur_mask)
                    action = _single_opponent_action(opp, active[i], seat, obs, ctx_map)
                else:
                    action = actions[row]
                if not obs[2][action]:
                    raise RuntimeError(f"{opp.name} produced an illegal action")
                active[i].step(seat, action)

        for i, game in enumerate(active):
            if not game.is_over() and game.needs_action(learner_seats[i]):
                pending.append(i)
                observations.append(decode_obs(game.observe2(learner_seats[i]),
                                                game.legal_mask(learner_seats[i])))
        if not pending:
            if all(g.is_over() for g in active):
                break
            if not progressed:
                raise RuntimeError("league games stopped progressing")
            continue

        feat = torch.from_numpy(np.stack([o[0] for o in observations])).float().to(device)
        card = torch.from_numpy(np.stack([o[1] for o in observations]).astype("int64")).to(device)
        mask = torch.from_numpy(np.stack([o[2] for o in observations])).to(device)
        if not mask.any(dim=1).all():
            raise RuntimeError("learner empty legal mask")
        with torch.no_grad():
            logits = learner(feat, card).masked_fill(~mask, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample() if stochastic else logits.argmax(-1)
            logp = dist.log_prob(action)
            values = critic(feat)
        for j, i in enumerate(pending):
            turn_now = int(active[i].turn)
            view = None
            hp_penalty = 0.0
            new_turn = (i, turn_now) not in seen_strength
            if new_turn:
                view = json.loads(active[i].player_view(learner_seats[i]))
                me = (view or {}).get("me") or {}
                board = me.get("board") or []
                health = int(me.get("health") or 0)
                seen_strength[(i, turn_now)] = sum(
                    int(m.get("atk") or 0) + int(m.get("hp") or 0) for m in board)
                seen_health[(i, turn_now)] = health
                # 每个回合只记一次：血量低于健康线的缺口直接扣分，惩罚导致中期
                # 掉血的决策（含卖血冲本），而不是只看终局排名。
                if hp_guard_coef > 0 and HP_GUARD_FROM <= turn_now <= HP_GUARD_TO:
                    hp_penalty = -hp_guard_coef * max(
                        0.0, (HP_GUARD_SAFE - health) / float(HP_GUARD_SAFE))
            a = int(action[j])
            if not observations[j][2][a]:
                raise RuntimeError("learner illegal action")
            if record:
                # Per-turn ladder bonus: the learner gets a small shaping reward
                # for each decision on this turn equal to turn_bonus_coef * ladder_score
                # of its current board, so PPO is nudged toward the ladder median
                # curve on every turn, not only at game end.
                intermediate = hp_penalty
                if turn_bonus_coef > 0:
                    target = LADDER_TARGET_TOTAL.get(turn_now)
                    total = seen_strength[(i, turn_now)]
                    if target:
                        intermediate += turn_bonus_coef * (min(total / target, 2.0) / 2.0)
                # Reward newly assembled published composition cores once.  The
                # max-potential cache makes this robust to several decisions in
                # one turn and prevents farming reward by selling/rebuying the
                # same low-tier piece.
                if core_turn_bonus_coef > 0:
                    if view is None:
                        view = json.loads(active[i].player_view(learner_seats[i]))
                    board = ((view or {}).get("me") or {}).get("board") or []
                    current = hsreplay_composition(board)["hsreplay_core_score"]
                    delta = max(0.0, current - best_core_progress[i])
                    best_core_progress[i] = max(best_core_progress[i], current)
                    intermediate += core_turn_bonus_coef * delta
                # 阵容选择/升本检查点只在每回合第一个决策结算一次。此前对每个
                # 决策都结算，相当于把 econ-bonus 放大了几十倍，把"尽早升本"
                # 变成了唯一的最优动作（中期血线崩盘的直接原因）。
                if (commit_coef > 0 or econ_bonus > 0) and new_turn:
                    if view is None:
                        view = json.loads(active[i].player_view(learner_seats[i]))
                    intermediate += commitment_shaping(
                        view, turn_now, commit_state[i], commit_coef,
                        switch_penalty, econ_bonus)
                rows[i].append((observations[j][0], observations[j][1], observations[j][2],
                                a, float(logp[j]), float(values[j]), intermediate))
            active[i].step(learner_seats[i], a)

    placements = [int(g.placements()[learner_seats[i]]) for i, g in enumerate(active)]
    if any(not 1 <= p <= NUM_SEATS for p in placements):
        raise RuntimeError("invalid completed placement")
    profiles = [board_profile(g, learner_seats[i], rules) for i, g in enumerate(active)]
    audit = {
        "seeds": [seed + i for i in range(games)],
        "learner_seats": learner_seats,
        "lineups": [[o.name for o in lineup] for lineup in lineups],
        "decisions": sum(len(r) for r in rows),
        "learner_strength": _average_strength(seen_strength),
        "learner_curve": _turn_curve(seen_strength, seen_health),
        "peak_hsreplay_core_score": [round(score, 4) for score in best_core_progress],
    }
    return rows, placements, profiles, audit


def ppo_update(learner, critic, optimizer, rows, placements, profiles, args, ref_model=None):
    flat, returns = [], []
    episode_rewards = []
    for episode, place, profile in zip(rows, placements, profiles):
        if not episode:
            raise RuntimeError("empty episode")
        flat.extend(episode)
        guide_bonus = args.guide_coef * (0.6 * profile["comp_score"]
                                        + 0.4 * profile["position_score"])
        ladder_bonus = args.ladder_coef * profile["ladder_score"]
        core_bonus = args.core_coef * profile["hsreplay_core_score"]
        board_bonus = (args.board_coef * profile["aligned_score"]
                       + getattr(args, "stray_coef", 0.25) * profile["stray_score"])
        meta_bonus = getattr(args, "meta_coef", 0.0) * profile["meta_total"]
        terminal = (placement_reward(place, args.top4_bonus, args.first_bonus,
                                     args.second_bonus)
                    + board_bonus + guide_bonus + ladder_bonus + core_bonus
                    + meta_bonus)
        # Optional intermediate per-turn shaping reward stored per decision (7th tuple).
        intermediates = [float(step[6]) if len(step) > 6 else 0.0 for step in episode]
        shaping_total = float(sum(intermediates))
        # Clip the terminal+shaping total: with large coefs (e.g. core) a single
        # comp-aligned run produces rewards that drown placement and blow up the
        # value head. Keep placement unscaled but cap the shaping contribution.
        shaping_total = max(-20.0, min(shaping_total, 30.0))
        episode_rewards.append(terminal + shaping_total)
        targets = [0.0] * len(episode)
        gae, next_value = 0.0, 0.0
        for t in range(len(episode) - 1, -1, -1):
            value = episode[t][5]
            step_reward = terminal if t == len(episode) - 1 else 0.0
            step_reward += intermediates[t]
            delta = step_reward + next_value - value
            gae = delta + args.gae_lambda * gae
            targets[t] = gae + value
            next_value = value
        returns.extend(targets)

    feat = np.stack([r[0] for r in flat])
    cards = np.stack([r[1] for r in flat]).astype("int64")
    masks = np.stack([r[2] for r in flat])
    actions = np.asarray([r[3] for r in flat], dtype="int64")
    old_logp = np.asarray([r[4] for r in flat], dtype="float32")
    returns = np.asarray(returns, dtype="float32")
    advantage = returns - np.asarray([r[5] for r in flat], dtype="float32")
    advantage = (advantage - advantage.mean()) / max(float(advantage.std()), 1e-6)
    # Each game carries equal aggregate weight despite a variable decision count.
    weights = np.concatenate([
        np.full(len(ep), len(flat) / (len(rows) * max(1, len(ep))), dtype="float32")
        for ep in rows
    ])

    learner.eval()
    critic.eval()
    device = next(learner.parameters()).device
    losses, kls = [], []
    steps = 0
    skipped = 0
    consecutive_skips = 0
    stopped = False
    for _ in range(args.ppo_epochs):
        order = np.random.permutation(len(flat))
        for start in range(0, len(flat), args.batch_size):
            idx = order[start:start + args.batch_size]

            def t(a):
                return torch.from_numpy(a).to(device)

            f, c, m = t(feat[idx]), t(cards[idx]), t(masks[idx])
            # Skip a batch whose forward pass is non-finite instead of killing
            # the whole run: the MetaX backend occasionally returns inf/NaN for
            # one batch (see debug-metax-native-segfault.md); a crash here
            # wasted a 500-round task in 922572.
            logits = learner(f, c)
            if not torch.isfinite(logits).all():
                skipped += 1
                consecutive_skips += 1
                print(f"[ppo] non-finite logits, skipping batch (skipped={skipped})",
                      flush=True)
                optimizer.zero_grad(set_to_none=True)
                if consecutive_skips > 100:
                    raise RuntimeError("non-finite logits on 100 consecutive batches")
                continue
            consecutive_skips = 0
            dist = torch.distributions.Categorical(logits=logits.masked_fill(~m, -1e9))
            lp = dist.log_prob(t(actions[idx]))
            delta = lp - t(old_logp[idx])
            ratio = delta.exp()
            adv, w = t(advantage[idx]), t(weights[idx])
            policy_loss = -(torch.minimum(
                ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv) * w).mean()
            value_loss = ((critic(f) - t(returns[idx])).square() * w).mean()
            loss = policy_loss + 0.5 * value_loss - args.entropy_coef * (dist.entropy() * w).mean()
            if ref_model is not None and args.init_kl > 0:
                with torch.no_grad():
                    ref_dist = torch.distributions.Categorical(
                        logits=ref_model(f, c).masked_fill(~m, -1e9))
                loss = loss + args.init_kl * (torch.distributions.kl_divergence(ref_dist, dist) * w).mean()
            if not torch.isfinite(loss):
                skipped += 1
                consecutive_skips += 1
                print(f"[ppo] non-finite loss, skipping batch (skipped={skipped})",
                      flush=True)
                optimizer.zero_grad(set_to_none=True)
                if consecutive_skips > 100:
                    raise RuntimeError("non-finite loss on 100 consecutive batches")
                continue
            consecutive_skips = 0
            kl = float(((ratio - 1) - delta).mean().detach().cpu())
            if kl > args.kl_stop:
                stopped = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(learner.parameters()) + list(critic.parameters()),
                                     args.grad_clip)
            optimizer.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
            kls.append(kl)
        if stopped:
            break
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "kl": float(np.mean(kls)) if kls else None,
        "optimizer_steps": steps,
        "skipped_batches": skipped,
        "kl_stopped": stopped,
        "mean_reward": float(np.mean(episode_rewards)),
        "mean_placement_reward": float(np.mean(
            [placement_reward(p, args.top4_bonus, args.first_bonus, args.second_bonus)
             for p in placements])),
        "mean_board_bonus": float(np.mean(
            [args.board_coef * pr["aligned_score"]
             + getattr(args, "stray_coef", 0.25) * pr["stray_score"]
             for pr in profiles])),
        "mean_guide_bonus": float(np.mean(
            [args.guide_coef * (0.6 * pr["comp_score"] + 0.4 * pr["position_score"])
             for pr in profiles])),
        "mean_comp_score": float(np.mean([pr["comp_score"] for pr in profiles])),
        "mean_hsreplay_core_bonus": float(np.mean(
            [args.core_coef * pr["hsreplay_core_score"] for pr in profiles])),
        "mean_hsreplay_core_score": float(np.mean([pr["hsreplay_core_score"] for pr in profiles])),
        "mean_hsreplay_core_progress": float(np.mean(
            [pr["hsreplay_core_progress"] for pr in profiles])),
        "mean_hsreplay_commitment": float(np.mean(
            [pr["hsreplay_commitment"] for pr in profiles])),
        "mean_aligned_score": float(np.mean([pr["aligned_score"] for pr in profiles])),
        "mean_stray_score": float(np.mean([pr["stray_score"] for pr in profiles])),
        "mean_position_score": float(np.mean([pr["position_score"] for pr in profiles])),
        "mean_ladder_score": float(np.mean([pr["ladder_score"] for pr in profiles])),
        "mean_ladder_total": float(np.mean([pr["sum_stats"] for pr in profiles])),
        "mean_ladder_turn": float(np.mean([pr["ladder_turn"] for pr in profiles])),
    }


def evaluate(learner, critic, pool, games, seed, device, mix, args, rules,
             strength=None, difficulty=1.0, commit_args=None):
    if "snap" in mix and mix["snap"] > 0:
        raise ValueError("the evaluation mixture must not depend on snapshots")
    rng = np.random.default_rng(seed ^ 0xE7A1)
    lineups = [pool.sample_lineup(rng, mix) for _ in range(games)]
    _, placements, profiles, audit = rollout(
        learner, critic, pool, games, seed, device, stochastic=False, mix=mix, rules=rules,
        record=False, fixed_lineups=lineups, library_split="evaluation",
        # Exam opponents are a fixed real-ladder median (p50) human, independent
        # of the learner. That makes "top4" mean "places top 4 against a median
        # 10k+ player", which is comparable across runs; matching opponents to
        # the learner instead inflates the number.
        strength=None, difficulty=1.0,
        synth_board=False, quantile_lo=0.5, quantile_hi=0.5,
    )
    arr = np.asarray(placements)
    return {
        "games": games, "seed": seed, "mix": mix,
        "avg_place": float(arr.mean()),
        "top4": float((arr <= 4).mean()),
        "first": float((arr == 1).mean()),
        "placements": placements,
        "board": summarize_profiles(profiles),
        "curve": audit["learner_curve"],
        "lineup_categories": dict(Counter(pool.by_name[name].category
                                          for lineup in audit["lineups"] for name in lineup)),
    }


def parse_mix(text):
    mix = {}
    for part in text.split(","):
        name, _, value = part.partition(":")
        if not name or not value:
            raise ValueError(f"bad mixture entry {part!r}")
        mix[name.strip()] = float(value)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mixture must have positive mass")
    return {k: v / total for k, v in mix.items() if v > 0}


def calibrate_mix(mix, recent_top4, target_top4, library_min_mix=0.0):
    """Shift easy and hard seats while retaining the real-ladder anchor.

    ``lib`` is deliberately outside the adaptive pool.  A calibration loop
    which normalises bot/end and policy seats to 100% silently drives every
    other category toward zero; that made the real-human library fall from
    45% to 0.33% in the first library run.  Keeping its initial mass (or an
    explicit floor) makes a ladder run continue to train against its intended
    distribution throughout the job.
    """
    mix = dict(mix)
    hard_cats = [c for c in ("frozen", "snap", "guided", "bc3m") if c in mix]
    easy_cats = [c for c in ("bot", "end") if c in mix]
    if not hard_cats or not easy_cats:
        return mix
    anchor_cats = [c for c in mix if c not in hard_cats and c not in easy_cats]
    anchors = sum(mix[c] for c in anchor_cats)
    if "lib" in mix:
        anchors = max(anchors, float(library_min_mix))
    anchors = float(np.clip(anchors, 0.0, 0.95))
    dynamic = 1.0 - anchors
    if dynamic <= 0:
        return mix
    hard = sum(mix[c] for c in hard_cats)
    easy = sum(mix[c] for c in easy_cats)
    if hard + easy <= 0:
        return mix
    hard_share = hard / (hard + easy)
    shift = float(np.clip((recent_top4 - target_top4) * 0.6, -0.04, 0.04))
    new_hard = dynamic * float(np.clip(hard_share + shift, 0.25, 0.85))
    if hard > 0:
        for c in hard_cats:
            mix[c] *= new_hard / hard
    if easy > 0:
        for c in easy_cats:
            mix[c] *= (dynamic - new_hard) / easy
    # Retain relative weights among non-adaptive categories.  ``lib`` is the
    # only such category in the standard ladder configuration.
    if anchor_cats:
        original = sum(mix[c] for c in anchor_cats)
        if original > 0:
            for c in anchor_cats:
                mix[c] *= anchors / original
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


def upload_checkpoint(round_no):
    """Push the current output tree to C2Net so a crash cannot lose the run.

    Accelerator drivers can drop a long job; uploading every N rounds turns the
    platform output into a checkpoint chain instead of an all-or-nothing bet.
    """
    every = int(os.environ.get("TAVERN_UPLOAD_EVERY", "0") or 0)
    if every <= 0 or round_no % every:
        return
    try:
        from c2net.context import upload_output
        upload_output()
        print(f"[league] periodic output upload at round={round_no}", flush=True)
    except Exception as exc:  # a failed upload must not kill training
        print(f"[league] periodic upload skipped: {exc}", flush=True)


def selection_key(result):
    """Checkpoint choice: first-place rate is weighted as heavily as top4.

    The old key was (top4, -avg_place), which systematically selected the safest
    board and suppressed 吃鸡.  A 10k+ ladder seat needs both a high top4 and a
    real first-place conversion, so the two rates are summed before average
    placement breaks ties.
    """
    return (result["top4"] + result["first"], -result["avg_place"])


def rules_for(args):
    return BoardRules(stat_500=args.stat_500, stat_1000=args.stat_1000,
                      beetle_min=args.beetle_min, poison_min=args.poison_min,
                      soft=bool(args.board_soft))


def cmd_train(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshots").mkdir(exist_ok=True)
    rules = rules_for(args)

    if args.resume and (out / "last.pt").exists():
        print(f"[league] resuming from {out / 'last.pt'}", flush=True)
        learner, payload = load_policy(out / "last.pt", device)
        metrics_path = out / "metrics.json"
        start_round = json.loads(metrics_path.read_text())["rounds_completed"] if metrics_path.exists() else 0
    else:
        learner, payload = load_policy(args.init, device)
        start_round = 0
    base_payload = payload
    if Path(args.init).is_file():
        base_payload = torch.load(args.init, map_location="cpu", weights_only=False)
    if int(getattr(args, "compress", 0)):
        # 输入压缩必须与训练时一致，故由入口显式打开并写入 model_config。
        learner.cfg.input_compression = True
        print("[league] symmetric-log input compression enabled", flush=True)
    snapshots = ([p.strip() for p in args.pool_snapshots.split(",") if p.strip()]
                 if args.pool_snapshots else
                 sorted(str(p) for p in (out / "snapshots").glob("snap_*.pt"))[-args.max_snapshots:])
    library = None
    if getattr(args, "library", ""):
        from real_library import Library
        library = Library(args.library)
        print(f"[league] real-human library {args.library}: "
              f"{len(library.rows)} split/turn buckets", flush=True)
    pool = build_pool(base_payload, device, guided=not args.no_guided_opponent,
                      pool_snapshots=snapshots, pool_manifest=args.pool_manifest,
                      library=library)
    critic = ValueNet().to(device)
    if args.resume and (out / "critic_last.pt").exists():
        critic.load_state_dict(torch.load(out / "critic_last.pt", map_location=device))
    ref_model = None
    if args.init_kl > 0:
        ref_model = copy.deepcopy(learner).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.AdamW(list(learner.parameters()) + list(critic.parameters()), lr=args.lr)

    mix = parse_mix(args.mix)
    eval_mix = parse_mix(args.eval_mix)
    warn_empty_categories(pool, mix, "train")
    warn_empty_categories(pool, eval_mix, "eval")
    history, best_key = [], None
    metrics = {
        "init": args.init, "out": str(out), "config": vars(args),
        "opponent_pool": [o.name for o in pool.by_name.values()],
        "board_rules": vars(rules), "mix_initial": mix, "eval_mix": eval_mix,
        "rounds": history, "rounds_completed": start_round,
    }

    def run_eval(tag):
        started = time.time()
        result = evaluate(learner, critic, pool, args.eval_games, args.eval_seed, device,
                          eval_mix, args, rules, strength=strength, difficulty=1.0)
        result["seconds"] = round(time.time() - started, 1)
        result["tag"] = tag
        board = result["board"]
        print(f"[league] eval {tag}: avg={result['avg_place']:.3f} top4={result['top4']:.3f} "
              f"first={result['first']:.3f} 500+={board['avg_minions_500']:.2f} "
              f"1000+={board['avg_minions_1000']:.2f} score={board['avg_score']:.3f} "
              f"aligned={board['avg_aligned_score']:.3f} stray={board['avg_stray_score']:.3f} "
              f"core={board['avg_hsreplay_core_score']:.3f} "
              f"commit={board['avg_hsreplay_commitment']:.3f} "
              f"comps={board['hsreplay_comps']} ({result['seconds']}s)", flush=True)
        curve = result.get("curve") or {}
        late = {t: curve[t] for t in (6, 8, 10, 12, 14) if t in curve}
        if late:
            print("[league] eval curve (turn: health/board): "
                  + " ".join(f"T{t}:{v['health']:.0f}/{v['board']:.0f}"
                             for t, v in late.items()), flush=True)
        return result

    strength = {}
    library_difficulty = args.library_difficulty
    if library is not None:
        # One short warm-up pass measures the learner's own warband so the very
        # first exam already matches opponents to its level.
        # Measure the learner's own per-turn curve with no real pressure: all
        # bots, so the game reaches the late turns. Real ladder boards would
        # end it around turn 7 and leave the tail of the table empty.
        _, _, _, warm = rollout(
            learner, critic, pool, min(16, max(8, args.games // 2)),
            args.seed + 777, device, stochastic=False, mix={"bot": 1.0}, rules=rules,
            record=False, library_split="train", strength={},
            difficulty=library_difficulty,
            synth_board=False)
        strength.update(warm.get("learner_strength") or {})
        print(f"[league] warm-up warband by turn: "
              f"{ {t: round(v) for t, v in strength.items()} }", flush=True)
    baseline = run_eval("baseline")
    best_key = selection_key(baseline)
    best_round = start_round
    save_policy(out / "initial_eval.pt", learner, base_payload, {"round": start_round, "eval": baseline})
    started = time.time()

    for round_index in range(start_round, args.rounds):
        round_no = round_index + 1
        # Widen the real-ladder strength band as the learner improves.
        progress = min(1.0, round_no / max(1, args.rounds))
        q_lo, q_hi = QUANTILE_CURRICULUM[0], QUANTILE_CURRICULUM[1]
        if not getattr(args, "fixed_ladder_band", False):
            q_lo = QUANTILE_CURRICULUM[0] + (QUANTILE_CURRICULUM[2] - QUANTILE_CURRICULUM[0]) * progress
            q_hi = QUANTILE_CURRICULUM[1] + (QUANTILE_CURRICULUM[3] - QUANTILE_CURRICULUM[1]) * progress
        rows, placements, profiles, audit = rollout(
            learner, critic, pool, args.games, args.seed + 1000000 + round_no * args.games,
            device, stochastic=True, mix=mix, rules=rules,
            strength=strength, difficulty=library_difficulty,
            synth_board=bool(getattr(args, "synth_board", 1)),
            turn_bonus_coef=float(getattr(args, "turn_bonus_coef", 0.0)),
            core_turn_bonus_coef=float(getattr(args, "core_turn_bonus_coef", 0.0)),
            hp_guard_coef=float(getattr(args, "hp_guard_coef", 0.0)),
            quantile_lo=q_lo, quantile_hi=q_hi)
        for names, place in zip(audit["lineups"], placements):
            pool.record_episode([pool.by_name[n] for n in names], place)
        # Track the learner's current warband so strength-matched seats stay at
        # its level instead of freezing at the warm-up measurement.
        for turn_key, total in (audit.get("learner_strength") or {}).items():
            prev = strength.get(turn_key)
            strength[turn_key] = float(total) if prev is None else 0.7 * float(prev) + 0.3 * float(total)
        if round_no > 100:
            args.init_kl = 0.0
        stats = ppo_update(learner, critic, optimizer, rows, placements, profiles, args, ref_model)
        arr = np.asarray(placements)
        record = {
            "round": round_no, "games": len(placements), "decisions": audit["decisions"],
            "avg_place": float(arr.mean()), "top4": float((arr <= 4).mean()),
            "first": float((arr == 1).mean()),
            "board": summarize_profiles(profiles),
            "hp_curve": {t: v["health"] for t, v in (audit.get("learner_curve") or {}).items()},
            "mix": {k: round(v, 4) for k, v in mix.items()},
            "ladder_band": [round(q_lo, 3), round(q_hi, 3)],
            **stats,
        }
        history.append(record)
        if args.target_top4 > 0:
            recent = [r["top4"] for r in history[-3:]]
            mix = calibrate_mix(mix, float(np.mean(recent)), args.target_top4,
                                args.library_min_mix)
            record["mix_after_calibration"] = {k: round(v, 4) for k, v in mix.items()}
            # Same closed loop for the library ladder: keep the real opponents at
            # the learner's level instead of freezing them at the population median.
            if library is not None:
                gap = args.target_top4 - float(np.mean(recent))
                # 方向修正：top4 低于目标说明当前对手过强，difficulty 应该下调，
                # 让真实天梯席位贴近学习者水平；此前的加号会让弱学习者面对更强
                # 的对手（922992 就是这样一路把 difficulty 顶到上限、没有胜率梯度）。
                library_difficulty = float(np.clip(
                    library_difficulty * (1.0 - 0.08 * float(np.clip(gap, -2, 2))),
                    args.library_difficulty_min, args.library_difficulty_max))
                record["library_difficulty"] = round(library_difficulty, 3)
        measured = audit.get("learner_strength") or {}
        for turn, total in measured.items():
            strength[int(turn)] = 0.7 * strength.get(int(turn), total) + 0.3 * total
        if args.snapshot_every > 0 and round_no % args.snapshot_every == 0:
            name = f"snap:r{round_no:04d}"
            snapshot_model = copy.deepcopy(learner).eval()
            for p in snapshot_model.parameters():
                p.requires_grad_(False)
            pool.add_snapshot(snapshot_model, name, args.max_snapshots)
            snapshot_path = out / "snapshots" / f"snap_r{round_no:04d}.pt"
            save_policy(snapshot_path, snapshot_model, base_payload,
                        {"round": round_no, "kind": "league_snapshot"})
            record["snapshot"] = str(snapshot_path)
            print(f"[league] snapshot {snapshot_path}", flush=True)
        if round_no % args.eval_every == 0 or round_no == args.rounds:
            result = run_eval(f"round_{round_no}")
            record["eval"] = result
            key = selection_key(result)
            if key > best_key:
                best_key = key
                best_round = round_no
                save_policy(out / "best.pt", learner, base_payload,
                            {"round": round_no, "eval": result, "kind": "league_best"})
                print(f"[league] new best round={round_no}", flush=True)
            elif args.early_stop_rounds and round_no - best_round >= args.early_stop_rounds:
                # The learner has stopped paying for itself: no new best for the
                # whole patience window, so spend the remaining GPU quota nowhere.
                print(f"[league] early stop at round={round_no}: no new best for "
                      f"{round_no - best_round} rounds (last best round={best_round})", flush=True)
                break
        save_policy(out / "last.pt", learner, base_payload, {"round": round_no, "kind": "league_last"})
        torch.save(critic.state_dict(), out / "critic_last.pt")
        metrics["rounds_completed"] = round_no
        metrics["mix_current"] = {k: round(v, 4) for k, v in mix.items()}
        metrics["pool_stats"] = pool.stats()
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        upload_checkpoint(round_no)
        print(f"[league] round={round_no}/{args.rounds} decisions={record['decisions']} "
              f"avg={record['avg_place']:.3f} top4={record['top4']:.3f} first={record['first']:.3f} "
              f"500+={record['board']['avg_minions_500']:.2f} 1000+={record['board']['avg_minions_1000']:.2f} "
              f"score={record['board']['avg_score']:.3f} "
              f"reward={record['mean_reward']:.3f} loss={record['loss']:.4f} "
              f"elapsed={time.time() - started:.1f}s", flush=True)

    final_eval = run_eval("final")
    save_policy(out / "final.pt", learner, base_payload,
                {"round": int(metrics.get("rounds_completed") or 0), "eval": final_eval,
                 "kind": "league_final"})
    print(json.dumps({"best": best_key, "final": {
        "avg_place": final_eval["avg_place"], "top4": final_eval["top4"],
        "first": final_eval["first"], "board": final_eval["board"]}}, indent=2), flush=True)


def cmd_eval(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rules = rules_for(args)
    learner, payload = load_policy(args.checkpoint, device)
    pool = build_pool(payload, device, guided=not args.no_guided_opponent,
                      pool_snapshots=[p for p in args.pool_snapshots.split(",") if p],
                      pool_manifest=args.pool_manifest)
    critic = ValueNet().to(device)
    warn_empty_categories(pool, parse_mix(args.eval_mix), "eval")
    results = {}
    for mode, mix_text in (("mixed", args.eval_mix), ("bot", "bot:1")):
        result = evaluate(learner, critic, pool, args.games, args.seed, device,
                          parse_mix(mix_text), args, rules)
        results[mode] = result
        board = result["board"]
        print(f"[league] {mode}: avg={result['avg_place']:.3f} top4={result['top4']:.3f} "
              f"first={result['first']:.3f} 500+={board['avg_minions_500']:.2f} "
              f"1000+={board['avg_minions_1000']:.2f} comps={board['comp']}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


def cmd_bench(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    learner, payload = load_policy(args.checkpoint, device)
    pool = build_pool(payload, device, guided=not args.no_guided_opponent,
                      pool_snapshots=[p for p in args.pool_snapshots.split(",") if p],
                      pool_manifest=args.pool_manifest)
    critic = ValueNet().to(device)
    mix = parse_mix(args.mix)
    warn_empty_categories(pool, mix, "bench")
    started = time.time()
    _, placements, profiles, audit = rollout(learner, critic, pool, args.games, args.seed, device,
                                             stochastic=True, mix=mix, rules=rules_for(args),
                                             record=False)
    elapsed = time.time() - started
    print(json.dumps({
        "games": args.games, "seed": args.seed, "mix": mix,
        "seconds": round(elapsed, 2), "games_per_sec": round(args.games / elapsed, 3),
        "board": summarize_profiles(profiles), "placements": placements,
    }, indent=2), flush=True)


def add_common(parser):
    parser.add_argument("--checkpoint", default="models/tavern_ppo_final.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--top4-bonus", type=float, default=0.5)
    parser.add_argument("--commit-coef", type=float, default=0.0,
                        help="early comp-choice reward from the pieces already owned (turns 4-7)")
    parser.add_argument("--switch-penalty", type=float, default=0.0,
                        help="charge for changing the committed comp after turn 4")
    parser.add_argument("--econ-bonus", type=float, default=0.0,
                        help="pay for reaching tier 4 by turn 7 and tier 5 by turn 9 alive")
    parser.add_argument("--first-bonus", type=float, default=0.5,
                        help="additional terminal reward for first place")
    parser.add_argument("--second-bonus", type=float, default=1.0,
                        help="additional terminal reward for second place")
    parser.add_argument("--no-guided-opponent", action="store_true")
    parser.add_argument("--pool-snapshots", default="")
    parser.add_argument("--pool-manifest", default=None)
    parser.add_argument("--library-difficulty", type=float, default=0.8,
                        help="initial multiplier on the learner's warband when matching library seats")
    parser.add_argument("--library-difficulty-min", type=float, default=0.6)
    parser.add_argument("--library-difficulty-max", type=float, default=1.4)
    parser.add_argument("--library", default="",
                        help="real-human opponent library (JSONL) for kind=lib seats")
    parser.add_argument("--stat-500", type=int, default=500)
    parser.add_argument("--stat-1000", type=int, default=1000)
    parser.add_argument("--beetle-min", type=int, default=2)
    parser.add_argument("--poison-min", type=int, default=2)
    parser.add_argument("--board-soft", type=int, default=1,
                        help="1 = pay stat/threshold (dense), 0 = literal 500+/1000+ headcount")


def add_train_args(parser):
    add_common(parser)
    parser.add_argument("--init", default="models/tavern_ppo_final.pt")
    parser.add_argument("--out", default="league_runs/stage1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--mix",
                        default="bot:0.25,end:0.05,bc3m:0.15,guided:0.15,snap:0.2,frozen:0.2")
    parser.add_argument("--eval-mix", default="bot:0.35,end:0.05,bc3m:0.3,guided:0.3")
    parser.add_argument("--eval-games", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--early-stop-rounds", type=int, default=0,
                        help="stop after this many rounds without a new best; 0 disables")
    parser.add_argument("--eval-seed", type=int, default=500000)
    parser.add_argument("--target-top4", type=float, default=0.0,
                        help="closed-loop mixture target; 0 keeps the mix fixed")
    parser.add_argument("--library-min-mix", type=float, default=0.0,
                        help="minimum mass reserved for real-human library seats while "
                             "the opponent curriculum is calibrated")
    parser.add_argument("--snapshot-every", type=int, default=4)
    parser.add_argument("--max-snapshots", type=int, default=6)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--entropy-coef", type=float, default=0.002)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--kl-stop", type=float, default=0.03)
    parser.add_argument("--init-kl", type=float, default=0.02)
    parser.add_argument("--board-coef", type=float, default=0.6,
                        help="terminal comp-aligned board-size bonus weight (0 disables it)")
    parser.add_argument("--stray-coef", type=float, default=0.25,
                        help="weight for stats outside the committed comp; keeps a small "
                             "grade on stray stats while making a core comp dominate")
    parser.add_argument("--guide-coef", type=float, default=0.6,
                        help="STRATEGY_GUIDE comp/position bonus weight (0 disables it)")
    parser.add_argument("--core-coef", type=float, default=6.0,
                        help="terminal reward for assembling a HSReplay published core")
    parser.add_argument("--meta-coef", type=float, default=0.0,
                        help="terminal reward weight for bgbuddy hero/trinket/minion/comp "
                             "shaping (0 = off); magnitude <= 0.3")
    parser.add_argument("--ladder-coef", type=float, default=1.0,
                        help="weight of the turn-aware ladder-size bonus "
                             "(tracks the 10k+ human median final-board size)")
    parser.add_argument("--synth-board", type=int, default=0,
                        help="1 = also replace policy seats (bc3m/guided/snap/frozen) "
                             "with real-ladder boards. Off by default: it removes the "
                             "league's self-play gradient (beating your own past snapshots) "
                             "and leaves the learner with almost no winnable seats.")
    parser.add_argument("--turn-bonus-coef", type=float, default=0.15,
                        help="per-turn intermediate reward weight: on every turn the "
                             "learner gets this coef * ladder_score(its current board) "
                             "so the policy is nudged toward the ladder curve every turn "
                             "instead of only being graded at game end")
    parser.add_argument("--core-turn-bonus-coef", type=float, default=1.5,
                        help="one-time shaping reward when a published core gains a new piece")
    parser.add_argument("--hp-guard-coef", type=float, default=0.5,
                        help="6-13 回合血量低于 25 时按缺口扣分，抑制卖血冲本")
    parser.add_argument("--compress", type=int, default=0,
                        help="1 = 对 4017 维输入做对称对数压缩（需配套压缩训练的权重）")
    parser.add_argument("--fixed-ladder-band", action="store_true",
                        help="disable the strength curriculum and always field the full "
                             "p10..p95 ladder spread from round 1")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    add_train_args(t)

    e = sub.add_parser("eval")
    add_common(e)
    e.add_argument("--eval-mix", default="bot:0.35,end:0.05,bc3m:0.3,guided:0.3")
    e.add_argument("--games", type=int, default=128)
    e.add_argument("--out", default="")

    b = sub.add_parser("bench")
    add_common(b)
    b.add_argument("--games", type=int, default=8)
    b.add_argument("--mix", default="bot:0.4,end:0.05,bc3m:0.25,guided:0.3")
    b.set_defaults(top4_bonus=0.0)

    s = sub.add_parser("smoke")
    add_train_args(s)
    s.set_defaults(rounds=2, games=8, eval_games=8, eval_every=1, snapshot_every=1,
                   max_snapshots=2, mix="bot:0.35,end:0.05,bc3m:0.2,guided:0.2,snap:0.2")

    args = parser.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "bench": cmd_bench, "smoke": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
