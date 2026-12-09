"""Guide + article logit shaping used by league opponents.

Single source for training (local and OpenI). It mirrors the arena connector's
live adapters (tavern-arena/selfplay.py and tavern-arena/my_agent_guided.py) so
that a "guided" opponent in the league is the same policy the live agent plays.

The S-comp cores and placement bands below also drive the learner's terminal
guide bonus in ppo_league.py (visible final board only).
"""
from __future__ import annotations

import json
from pathlib import Path

ACT_END_TURN = 0
ACT_REFRESH = 1
ACT_UPGRADE = 3
ACT_HERO_POWER_0 = 4
ACT_HERO_POWER_1 = 5
ACT_DARK_GIFT = 6
ACT_BUY_BASE = 8
ACT_SELL_BASE = 16
ACT_CHOOSE_BASE = 30
ACTION_DIM = 245

# 种族强度（满分5）：5=本局核心可梭哈，4=能玩，3=凑数，1=不碰
RACE_SCORE = {
    "ELEMENTAL": 5, "UNDEAD": 5, "MECHANICAL": 5, "MURLOC": 5,
    "BEAST": 4, "DEMON": 4,
    "PIRATE": 3, "QUILBOAR": 3, "ABERRATION": 3, "NAGA": 3,
    "DRAGON": 1,
}

# One S-comp core per race, taken from tavern-arena/STRATEGY_GUIDE.md. NAGA has
# only two cross-race cards and cannot form a comp, so it is omitted. The
# terminal comp bonus grades core coverage together with race concentration.
GUIDE_CORE_NAMES = {
    "BEAST": ("狼宝宝", "香蕉猛猿", "巨狼戈德林", "阴森巨蟒", "嗡鸣害虫",
              "提图斯·瑞文戴尔"),
    "DEMON": ("愤怒编织者", "虔诚的萨特唤魔者", "提克迪奥斯", "缚魂狱卒",
              "魔焰执行者", "贪食的乌祖尔"),
    "MECHANICAL": ("多面辅助无人机", "自动起床号", "机智的机器人", "火花破坏机",
                   "达卡莱附魔师"),
    "MURLOC": ("凶饿的觅食者", "狂热变装鱼人", "合唱鱼人", "小瞎眼", "黑客鱼人",
               "布莱恩·铜须"),
    "DRAGON": ("琥珀卫士", "天诞逃生飞龙", "泰蕾苟萨", "奥术守护者卡雷苟斯",
               "赤红守备巨龙", "红衣纳迪娜"),
    "ELEMENTAL": ("火焰之地的逸火", "活化艾泽里特", "极紫外升腾者", "魔网浮灵",
                  "惊喜元素", "巴琳达·斯通赫尔斯"),
    "PIRATE": ("火药运输工", "海上勒索师", "舰长尤朵拉", "掠夺大师钩牙",
               "空军上将罗杰斯", "布莱恩·铜须"),
    "QUILBOAR": ("狂棍野猪人", "鲜血精研者", "地卜大师鲁古格", "老牌恶匪",
                 "得胜的地卜术师", "热气球测绘员"),
    "UNDEAD": ("复活的骑兵", "木乃伊工匠", "障蔽女妖", "永恒大亨", "时尚魅影",
               "提图斯·瑞文戴尔"),
    "ABERRATION": ("游荡摧心怪", "蛊心魔古厄夏", "神秘的克熙尔", "疑之影",
                   "预言者阿菲拉斯", "巴琳达·斯通赫尔斯"),
}

# Split of the graded comp score: S-core coverage versus same-race concentration.
# Race concentration alone is not a comp; a board only earns the guide term after
# at least two distinct core pieces are present.
COMP_CORE_WEIGHT = 0.8

# HSReplay comp score = core coverage + how much of the board actually belongs
# to that comp.  A pile of upgraded low-tier minions earns no comp credit.
CORE_PROGRESS_WEIGHT = 0.65
CORE_COMMITMENT_WEIGHT = 0.35

# Guide placement rule: amplifiers belong at position 5 (second from the right),
# rush / start-of-combat openers at position 0, deathrattle summons at the end.
_AMPLIFIER_NAMES = ("提图斯·瑞文戴尔", "布莱恩·铜须", "达卡莱附魔师",
                    "巴琳达·斯通赫尔斯", "小瞎眼")

_CORE_CIDS = {}
_NORMAL_CIDS = {}
_ID_TO_CID = {}
_CARD_META = {}
_HSREPLAY_CORES = None
_HSREPLAY_SNAPSHOT = Path(__file__).with_name("data") / "recommendation-20261030.json"


def _validate_core_cards():
    """Resolve every core name to a real in-pool cid; fail loudly on a stale name."""
    global _CORE_CIDS, _NORMAL_CIDS, _ID_TO_CID, _CARD_META
    try:
        import taverngym
    except Exception as exc:  # the guide only exists to drive taverngym games
        raise RuntimeError(f"guide core validation needs taverngym: {exc}") from exc
    by_name = {}
    entries = json.loads(taverngym.catalog_json())
    _NORMAL_CIDS = {entry["cid"]: entry.get("normal_id") or entry["cid"] for entry in entries}
    _ID_TO_CID = {entry["id"]: entry["cid"] for entry in entries}
    _CARD_META = {entry["cid"]: {"races": frozenset(entry.get("races") or []),
                                 "tier": int(entry.get("tier") or 0)}
                  for entry in entries}
    for entry in entries:
        if entry.get("in_pool") and entry.get("implemented", True):
            by_name.setdefault(entry.get("name_zh"), set()).add(entry.get("cid"))
    missing, cores = [], {}
    for race, names in GUIDE_CORE_NAMES.items():
        ids = set()
        for name in names:
            found = by_name.get(name)
            if not found:
                missing.append(name)
            else:
                ids |= found
        cores[race] = frozenset(ids)
    if missing:
        # 37.2 fork pool differs from the 36.x names this guide was written for;
        # degrade gracefully (empty core sets -> zero comp/guide bonus) instead of
        # aborting the whole training run. --guide-coef 0 / --commit-coef 0 keep
        # the reward clean.
        print(f"[league_guide] WARNING: {len(missing)} core names missing from pool; "
              f"guide/commit shaping degrades to 0 for those comps "
              f"(set --guide-coef 0 to silence): {sorted(missing)[:6]}...", flush=True)
    _CORE_CIDS = cores


_validate_core_cards()


def _hsreplay_cores():
    """Validated current-patch composition cores exported from HSReplay.

    The snapshot is intentionally identity-only: it does not import an online
    tier list during a run.  Golden copies are normalised before matching, and
    a composition earns no credit until at least two distinct core pieces are
    on the visible board.  This prevents a lone low-tier minion from being
    treated as a finished build.

    Also merges the local T0/T1 tier list (from community guides), which
    covers lineups missing from the HSReplay snapshot.  Local cores use a
    relaxed validator: unknown card ids are skipped instead of raising.
    """
    global _HSREPLAY_CORES
    if _HSREPLAY_CORES is None:
        data = json.loads(_HSREPLAY_SNAPSHOT.read_text(encoding="utf-8"))
        cores = []
        for guide in data["compositions"]:
            raw = set()
            for card_id in guide["core_ids"]:
                cid = _ID_TO_CID.get(card_id)
                if cid is None:
                    raise ValueError(f"stale HSReplay core card id: {card_id}")
                raw.add(cid)
            ids = frozenset(_NORMAL_CIDS.get(cid, cid) for cid in raw)
            if len(ids) < 2 or not ids.issubset(_NORMAL_CIDS):
                raise ValueError(f"stale HSReplay core: {guide['title']}")
            races = frozenset(
                race for cid in ids for race in (_CARD_META.get(cid, {}).get("races") or ())
                if race != "ALL"
            )
            cores.append((guide["title"], ids, races))

        # --- Merge local T0/T1 tier list (community guides, relaxed) ---
        local_path = Path(__file__).with_name("data") / "recommendation-local-t0t1.json"
        if local_path.exists():
            local = json.loads(local_path.read_text(encoding="utf-8"))
            for guide in local.get("compositions", []):
                raw = set()
                for card_id in guide.get("core_ids", []):
                    cid = _ID_TO_CID.get(card_id, card_id)
                    if cid in _NORMAL_CIDS:
                        raw.add(_NORMAL_CIDS.get(cid, cid))
                if len(raw) < 1:
                    continue
                ids = frozenset(raw)
                races = frozenset(
                    race for cid in ids for race in (_CARD_META.get(cid, {}).get("races") or ())
                    if race != "ALL"
                )
                cores.append((guide["title"], ids, races))

        if not cores:
            raise ValueError("HSReplay composition snapshot has no usable cores")
        _HSREPLAY_CORES = tuple(cores)
    return _HSREPLAY_CORES


def hsreplay_composition(board):
    """Best published comp on a visible board, including board commitment.

    ``hsreplay_core_score`` blends two signals:
    - core coverage: how much of the published core is actually on the board;
    - commitment: how much of the *whole* board belongs to that comp (core
      pieces or minions of the comp's races).
    A board with one or two random core pieces surrounded by unrelated
    stat-stick minions scores low, and a board with no core pair scores zero.
    """
    minions = list(board or [])
    identities = {_NORMAL_CIDS.get(m.get("cid"), m.get("cid")) for m in minions}
    empty = {"hsreplay_comp": "", "hsreplay_core_score": 0.0,
             "hsreplay_core_progress": 0.0, "hsreplay_core_hits": 0,
             "hsreplay_core_size": 0, "hsreplay_commitment": 0.0,
             "hsreplay_aligned": 0,
             "hsreplay_aligned_mask": tuple(False for _ in minions)}
    best = None
    for title, core, races in _hsreplay_cores():
        hits = len(identities & core)
        if hits < 2:
            continue
        progress = hits / len(core)
        mask = tuple(
            _NORMAL_CIDS.get(m.get("cid"), m.get("cid")) in core
            or bool(set(m.get("races") or ()) - {"ALL"} & races)
            for m in minions
        )
        aligned = sum(mask)
        commitment = aligned / len(minions) if minions else 0.0
        score = (CORE_PROGRESS_WEIGHT * progress
                 + CORE_COMMITMENT_WEIGHT * commitment)
        candidate = (score, hits, progress, commitment)
        if best is None or candidate > best[0]:
            best = (candidate, title, len(core), mask, aligned)
    if best is None:
        return empty
    (score, hits, progress, commitment), title, size, mask, aligned = best
    return {"hsreplay_comp": title,
            "hsreplay_core_score": round(score, 4),
            "hsreplay_core_progress": round(progress, 4),
            "hsreplay_core_hits": hits, "hsreplay_core_size": size,
            "hsreplay_commitment": round(commitment, 4),
            "hsreplay_aligned": aligned,
            "hsreplay_aligned_mask": mask}


def core_purchase_bonus(board_before, shop):
    """Dense per-turn reward for buying core pieces once a comp is committed.

    The terminal hsreplay_core_score only pays at end-of-game, so the policy
    never *feels* that buying a specific shop card advances its comp.  This
    bonus detects an already-started comp (>=2 core pieces on board) and pays
    0.5 for each shop card that belongs to any core of that comp.
    """
    if not shop:
        return 0.0
    prof = hsreplay_composition(board_before or [])
    if prof["hsreplay_core_hits"] < 2:
        return 0.0
    comp_title = prof["hsreplay_comp"]
    for title, core, _races in _hsreplay_cores():
        if title == comp_title:
            bonus = 0.0
            for card in shop:
                cid = _NORMAL_CIDS.get(card.get("cid"), card.get("cid"))
                if cid in core:
                    bonus += 0.5
            return bonus
    return 0.0


def hsreplay_core_score(board):
    """Return the best verified core-composition progress on a visible board."""
    profile = hsreplay_composition(board)
    profile.pop("hsreplay_aligned_mask", None)
    return profile


def _minion_text(minion):
    return " ".join(str(minion.get(k) or "") for k in
                    ("name_zh", "name", "text_zh", "text"))


def _guide_band(minion):
    name = minion.get("name_zh") or minion.get("name") or ""
    if name in _AMPLIFIER_NAMES:
        return "amplifier"
    text = _minion_text(minion)
    if "进击" in text or "战斗开始时" in text or "风怒" in text or "Rush" in text:
        return "front"
    if "甲虫" in text or "Beetle" in text:
        return "summon"
    if "亡语" in text and "召唤" in text:
        return "summon"
    return "carry"


def position_score(board):
    """0~1 match between the final board order and the guide placement bands."""
    n = len(board)
    if n < 2:
        return 0.0
    total = 0.0
    for i, minion in enumerate(board):
        p = i / (n - 1)
        band = _guide_band(minion)
        if band == "front":
            score = 1.0 - p
        elif band == "summon":
            score = p
        elif band == "amplifier":
            target = (n - 2) / (n - 1)
            score = 1.0 - abs(p - target) / max(target, 1.0 - target, 1e-6)
        else:
            score = 1.0 - abs(p - 0.5) / 0.5
        total += min(max(score, 0.0), 1.0)
    return total / n


def lineup_guide(board):
    """Comp score + placement score for one visible final board.

    The comp score is graded every game instead of gated on a coverage
    threshold: it blends how many of a comp's S-cores the board holds with how
    concentrated the board is in that comp's race (the guide's "don't spread
    across races" rule). Neutral minions such as Titus or Brann do not dilute
    the race share, because they are core to the comp too. Only board fields
    exposed by player_view() are read (cid / races / name / text), never hidden
    state.
    """
    minions = board or []
    cids = {m.get("cid") for m in minions if m.get("cid") is not None}
    raced = [m for m in minions if set(m.get("races") or []) - {"ALL"}]
    total = len(raced)
    best_race, best_score = None, 0.0
    for race, core in _CORE_CIDS.items():
        if not core:
            continue
        hits = len(core & cids)
        # Same commitment threshold as the HSReplay term: a single core piece
        # or a pure same-race pile is not a finished comp.
        if hits < 2:
            continue
        coverage = hits / len(core)
        share = (sum(1 for m in raced if race in (m.get("races") or [])) / total) if total else 0.0
        score = COMP_CORE_WEIGHT * coverage + (1.0 - COMP_CORE_WEIGHT) * share
        if score > best_score:
            best_race, best_score = race, score
    return {
        "comp": best_race,
        "comp_score": round(best_score, 4),
        "position_score": round(position_score(minions), 4),
    }


def core_cids():
    """Race -> frozenset of in-pool core cids from STRATEGY_GUIDE."""
    return _CORE_CIDS


T0_HERO = {
    "BG30_HERO_304": "marin",
    "BG31_HERO_005": "zerek",
    "TB_BaconShop_HERO_10": "gallywix",
    "TB_BaconShop_HERO_21": "akazamzarak",
    "BG25_HERO_100": "putricide",
}

GIFT_KEYWORDS = (
    ("refresh", ("刷新", "酒馆", "免费"), 1.6),
    ("economy", ("铸币", "金币", "铸币上限", "下回合", "两个回合", "经济"), 1.1),
    ("stats", ("+5/+5", "+5+5", "属性值", "身材", "抓取", "复制", "随从"), 0.8),
    ("keyword", ("圣盾", "风怒", "嘲讽", "复生", "剧毒", "潜行"), 0.45),
)


class GuideContext:
    """Cache each seat's player_view; full JSON serialization is expensive."""

    def __init__(self):
        self._cache = {}

    def snapshot(self, game, seat, turn, refresh=False):
        key = (seat, turn)
        if refresh or key not in self._cache:
            try:
                self._cache[key] = json.loads(game.player_view(seat))
            except Exception:
                self._cache[key] = None
        return self._cache[key]


def _me(view):
    return (view or {}).get("me") or {}


def _classify_gift_option(opt):
    text = " ".join(str(opt.get(k) or "") for k in ("name_zh", "text_zh", "name", "text"))
    for tag, keys, weight in GIFT_KEYWORDS:
        if any(k in text for k in keys):
            return tag, weight
    return None, 0.0


def guide_shapings(game, seat, mask, logits, ctx):
    """Tempo / dark-gift / hero / race weighting from the 10月 up-ladder guide."""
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
    mid_hp_warn = health <= 28   # 中期血线分级：放缓上本节奏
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
        if mask[ACT_DARK_GIFT]:
            l[ACT_DARK_GIFT] += 3.5
            tags[f"guide_T{tn}_dark_gift"] = True
        push(1.5, f"guide_T{tn}_refresh")

    if turn == 4:
        if tier < 3:
            up(2.0)
            tags["guide_T5_upgrade_t3"] = True
        if mask[ACT_DARK_GIFT]:
            l[ACT_DARK_GIFT] += 2.5
            tags["guide_T5_dark_gift_t3"] = True
        push(1.0, "guide_T5_refresh")

    if turn == 5 and tier < 4:
        if low_hp:
            up(-2.5)                           # 血线告急：先不升四，稳战力
            tags["guide_T6_hold_low_hp"] = True
        elif mid_hp_warn:
            up(-1.0)                           # 血量偏低：缓一回合
            tags["guide_T6_slow_low_hp"] = True
        else:
            up(2.0)
            tags["guide_T6_after_trinket_upgrade"] = True

    # ===== T7 (turn 6): 先稳战力，不急升五 =====
    # 只有血量健康且场上已有一定战力（6 随从 + 总身材 60+）才升五，否则 T8 再升
    if turn == 6 and tier < 5:
        if low_hp:
            up(-3.5)
            tags["guide_T7_hold_low_hp"] = True
        elif mid_hp_warn:
            up(-2.0)
            tags["guide_T7_slow_mid_hp"] = True
        else:
            board = me.get("board") or []
            total_stats = sum(c.get("atk", 0) + c.get("hp", 0) for c in board)
            if len(board) >= 6 and total_stats >= 60:
                up(1.5)
                tags["guide_T7_push_t5_strong"] = True
            else:
                up(-1.0)
                tags["guide_T7_stabilize"] = True
    if turn == 6:
        push(1.8, "guide_T7_refresh_stabilize")

    # ===== T8 (turn 7): 升五本为主 =====
    if turn == 7:
        if tier < 5:
            if low_hp:
                up(-1.5)
                tags["guide_T8_hold_low_hp"] = True
            elif mid_hp_warn and gold - (upgrade_price or 0) < 3:
                up(-1.0)
                tags["guide_T8_slow_poor"] = True
            else:
                up(2.0)
                tags["guide_T8_upgrade_t5"] = True
        push(1.0, "guide_T8_refresh")
        if mask[ACT_DARK_GIFT]:
            l[ACT_DARK_GIFT] += 1.0

    # ===== T9-T10 (turn 8-9): 五本搜 key 牌和经济，不升六 =====
    if 8 <= turn <= 9:
        if tier >= 6:
            up(-4.0)
            tags["guide_T9_no_t6"] = True
        elif tier >= 5:
            up(-3.0)
            tags["guide_T9_no_t6"] = True
        if low_hp:
            push(2.0, "guide_T9_refresh_stabilize")
            for bi in range(ACT_BUY_BASE, ACT_BUY_BASE + 8):
                if mask[bi]:
                    l[bi] += 0.6
        else:
            up(-0.5)
            push(1.5, "guide_T9_refresh_key")
        if mask[ACT_DARK_GIFT]:
            l[ACT_DARK_GIFT] += 0.8

    if dead_gold and turn <= 9 and mask[ACT_UPGRADE]:
        up(-2.5)
        tags["guide_no_upgrade_no_gold"] = True

    if has_choose:
        kind = ((me.get("pending") or {}).get("kind"))
        options = (me.get("pending") or {}).get("options") or []
        for i, opt in enumerate(options[:16]):
            ci = ACT_CHOOSE_BASE + i
            if ci >= ACTION_DIM or not mask[ci]:
                continue
            gtag, weight = _classify_gift_option(opt) if isinstance(opt, dict) else (None, 0.0)
            l[ci] += 0.3 + weight
            if gtag:
                tags[f"gift_{kind}_{gtag}"] = True
        if not options:
            for ci in range(ACT_CHOOSE_BASE, min(ACT_CHOOSE_BASE + 16, ACTION_DIM)):
                if mask[ci]:
                    l[ci] += 0.3

    if hero == "putricide":
        if turn == 4 and tier < 3:
            up(1.0)
            tags["hero_putricide_jump_t3"] = True
        for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
            if mask[hp]:
                l[hp] += 1.2
    elif hero == "zerek":
        if 1 <= turn <= 6:
            for hp in (ACT_HERO_POWER_0, ACT_HERO_POWER_1):
                if mask[hp]:
                    l[hp] += 2.0
        if mask[ACT_DARK_GIFT] and turn <= 6:
            l[ACT_DARK_GIFT] += 1.0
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

    l[~mask] = -float("inf")
    return l, tags


# --- 《10月上分攻略》 + HSReplay 第14赛季补充表 ---
_JUMP_T3_HEROES = ("普崔塞德", "教授", "大鸟", "曲奇")
_KEY_CARD_PARTS = (
    "手速磁力", "活体艾泽里特", "酒馆强化", "吞噬酒馆", "指向性法术",
    "自伤提升属性", "无限经济亡灵", "关键词鱼人",
    "罗杰斯", "活化艾泽里特", "巴琳达", "奥术吸收",
    "纺织工", "时尚魅影", "丧钟死灵",
    "自动起床号", "砰砰箱",
    "飞行专家",
    "美味龙虾", "猎头狮鹫", "逐亡陆行鸟", "瑞文", "香蕉猛猿", "甲虫", "深潜巨兽",
    "神秘的克熙尔", "达卡莱", "亚煞极", "腐泥侵蚀", "守门融合怪", "克苏恩",
    "邪能野猪人", "鲜血宝石弹幕", "恶魔干扰者",
    "逃脱大师", "回溯", "铜须",
    "灰烬腐蚀者", "下水道逃生鱼人", "德鲁斯特堕落屠夫",
    "疑之影", "暴虐巨蝎", "牺牲的愤怒卫士", "无面转化者",
    "热气球测绘员", "魔鳍", "炫彩机器人", "怒胆喷毒鱼人",
    "极速野猪骑士", "上进的逃兵", "剃刀沼泽舞扇者", "无羁雷暴",
    "希望信使", "永恒骑士", "梦魇侵蚀怪", "赤红守备巨龙",
    "机智的机器人", "萨满招潮者", "卡雷苟斯", "戈德林",
    "铜须", "布莱恩·铜须", "猿", "暴怒的猿",
)

# T0 阵容核心件：五本后（turn>=7 且 tier>=4）买到直接 +1.5，把学习者往成型
# 阵容上推。名单与竞技场 adapter（tavern-arena/my_agent_guided.py）一致，
# 通用词（"鱼人""食客""风怒"）已换成具体卡名，避免整族误判。
_T0_KEY_CARDS = (
    "火花破坏机", "自动起床号", "炫彩机器人", "多面辅助无人机", "自动加速机", "铁喙猫头鹰",
    "愤怒卫士", "贪食的乌祖尔", "邪能野猪人", "巴琳达", "鬼影幻术师", "提克迪奥斯",
    "灰烬腐蚀者", "逃脱大师",
    "气球猪", "亚煞极", "鲜血宝石", "宝石弹幕", "挖掘工", "摩托猪", "开拓猪",
    "健身猪", "热气球猪", "鲜血精研者", "无畏的食客",
    "狮鹫", "陆行鸟", "龙虾", "瑞文", "暴虐巨蝎", "老鼠头目", "猛猿", "巨狼戈德林",
    "深渊巨兽",
    "东风", "灯神", "小瞎眼", "无羁雷暴", "熔岩鱼人", "艾泽里特", "奥术吸收",
    "魔网浮灵", "水果商贩", "海藻护卫",
    "上进的逃兵", "勾牙", "罗杰森", "私掠者", "铜须", "南海卖艺者", "精英导航员",
    "灾变先锋", "克熙尔", "达卡莱", "黑暗傀儡师", "恩拉其工兵", "无面转化者",
    "游动催心怪", "蚀脑者", "催心招募者", "无面行动者", "预言者阿菲拉斯",
    "蛊心魔古厄夏",
    "木乃伊", "友善的恶鬼", "丧钟死灵", "德鲁斯特堕落屠夫", "时尚魅影",
    "永恒骑士", "永恒召唤者",
    "逃生鱼人", "戈姆蛴食客", "黑客鱼人", "萨满招潮者", "女王命令", "鱼人乱炖",
    "卡雷", "巢母", "诗心龙", "守备巨龙", "邪火", "希望信使",
)

_TRINKET_TIERS = {
    "S": ("永恒肖像", "加重护手", "参训证书", "血缚耳环", "多彩罗盘恶魔",
          "神圣魔杖", "猪猪储蓄罐", "暮光神锤", "野猪之神标签"),
    "A": ("朝圣小鬼标签", "多彩罗盘野猪人", "袋中旋风", "多彩罗盘畸变怪",
          "透视玻璃杯", "怨毒熏香", "集市标签", "被诅咒的水晶", "珠宝盒",
          "吞魔之爪", "摧心怪标签", "红宝石獠牙", "回溯者肖像", "蛇首之杖",
          "多彩罗盘亡灵", "不祥之石", "滑翔龙翼", "辐光护手", "鬃尖笔墨套装",
          "腐蚀的节杖", "神秘墓碑", "巨龙头骨", "神圣重槌", "狮子鱼肖像",
          "天灾之杖", "泣血之心", "华丽的时钟", "舒适的棺椁", "吸魂器"),
    "B": ("鲜活气泡", "恶魔挂毯", "典狱长标签", "精神鞭笞者肖像", "多彩罗盘鱼人",
          "好斗的斥候肖像", "废铁回收机标签", "扩音机肖像", "死亡护命匣",
          "口袋工厂", "甲虫之戒", "水车", "神秘宝珠", "熊妈妈标签",
          "副厨师长标签", "艾泽拉斯星球仪", "黄金吊坠", "多彩之泪", "战吼图腾",
          "复苏之光", "螺号肖像", "魔化血刀", "漂浮蜡烛套装", "诺米标签",
          "闪光水晶", "腐蚀的铸币肖像"),
    "D": ("龙首法杖", "点金补给", "地精钱包", "摇滚音乐盒", "伦德尔标签",
          "爱心吊坠", "调酒机器人的油壶", "牧人号角", "多彩罗盘元素",
          "法术扳手", "大教堂模型", "磁感旋刃", "沉没的船锚", "冰寒之花",
          "防护龟壳", "投球手肖像", "上锁宝箱肖像", "商贩元素肖像",
          "满当当的钱包", "老旧的烛台", "诈骗犯肖像", "积雷标签", "古神信物",
          "捣蛋鬼标签", "戏法手套", "达拉然之眼", "异变神龛", "尤格糕点",
          "应急锯刃", "多彩罗盘海盗", "复用电池"),
    "F": ("军需官的铁钩",),
}
_TRINKET_SCORE = {"S": 0.8, "A": 0.5, "B": 0.2, "C": 0.0, "D": -0.3, "F": -0.6}

_GIFT_BONUS = {
    "超凡脱俗": 0.8, "泰坦之力": 0.7, "鹰身人之爪": 0.6, "死亡之拥": 0.6,
    "战争之痕": 0.6, "法术虹吸": 0.6, "不断复制": 0.6, "时光倒转": 0.5,
    "高超效率": 0.5, "死亡之口": 0.5, "魅影匪徒": 0.5, "神明崇拜": 0.5,
    "敏捷灵动": 0.45, "无懈可击": 0.45, "回荡恐怖": 0.4,
    "顽强抗性": 0.4, "进攻献祭": 0.4, "防御献祭": 0.4, "魔像秘术": 0.4,
    "暴烈毒性": 0.4, "融合怪": 0.35, "同类亲和": 0.35, "坚韧刚毅": 0.3,
    "刷新眼界": 0.3, "托雷斯的祝福": 0.3, "泰蕾苟萨的祝福": 0.3,
    "稳健成长": -0.2, "隐秘鬼祟": -0.1, "倾心于左": -0.1,
}


def article_shaping(view, turn, mask, logits):
    """Tempo, trinket, dark-gift and key-card rules the base shaper misses."""
    me = (view or {}).get("me") or {}
    hero = ((me.get("hero") or {}).get("name_zh") or "")
    hp = int(me.get("health") or 0) + int(me.get("armor") or 0)
    tier = int(me.get("tier") or 1)
    gold = int(me.get("gold") or 0)
    upgrade_price = int(me.get("upgrade_price") or 0)
    l = logits

    if mask[ACT_UPGRADE]:
        if turn == 2 and tier < 3 and not any(k in hero for k in _JUMP_T3_HEROES):
            l[ACT_UPGRADE] -= 2.5
        if turn == 3 and tier < 3:
            l[ACT_UPGRADE] += 2.0
        # 中期血线分级 + 新节奏（和 guide_shapings 对齐）：T7 稳 / T8 升五
        low_hp = hp <= 15
        mid_hp_warn = hp <= 28
        board = me.get("board") or []
        total_stats = sum(c.get("atk", 0) + c.get("hp", 0) for c in board)
        if turn == 5 and tier < 4:
            if low_hp:
                l[ACT_UPGRADE] -= 2.5
            elif mid_hp_warn:
                l[ACT_UPGRADE] -= 1.0
        if turn == 6 and tier < 5:
            if low_hp:
                l[ACT_UPGRADE] -= 3.5
            elif mid_hp_warn:
                l[ACT_UPGRADE] -= 2.0
            elif len(board) >= 6 and total_stats >= 60:
                l[ACT_UPGRADE] += 1.5
            else:
                l[ACT_UPGRADE] -= 1.0
        if turn == 7 and tier < 5:
            if low_hp:
                l[ACT_UPGRADE] -= 1.5
            elif mid_hp_warn and gold - upgrade_price < 3:
                l[ACT_UPGRADE] -= 1.0
            else:
                l[ACT_UPGRADE] += 2.0
        if 8 <= turn <= 9 and tier >= 5:
            l[ACT_UPGRADE] -= 3.0
        if turn >= 10 and tier == 5 and upgrade_price and gold - upgrade_price < 3:
            l[ACT_UPGRADE] -= 2.5
        if hp <= 15 and turn < 6 and tier < 4:
            l[ACT_UPGRADE] -= 3.0

    if turn in (5, 8) or "trinket" in str((me.get("pending") or {}).get("kind") or ""):
        pending = me.get("pending") or {}
        kind = str(pending.get("kind") or "")
        for i, opt in enumerate((pending.get("options") or [])[:16]):
            ci = ACT_CHOOSE_BASE + i
            if ci >= len(mask) or not mask[ci] or not isinstance(opt, dict):
                continue
            name = opt.get("name_zh") or ""
            if "trinket" in kind or turn in (5, 8):
                for tier_name, names in _TRINKET_TIERS.items():
                    if any(n == name or n in name or name in n for n in names):
                        l[ci] += _TRINKET_SCORE[tier_name]
                        break
                cost = opt.get("cost")
                if turn == 5 and cost is not None:
                    if cost <= 2:
                        l[ci] += 0.3
                    elif cost == 3:
                        l[ci] += 0.1
                    else:
                        l[ci] -= 0.4
            else:
                for key, bonus in _GIFT_BONUS.items():
                    if key in name:
                        l[ci] += bonus
                        break

    races = set((view or {}).get("lobby_races") or [])
    for i, card in enumerate((me.get("shop") or [])[:8]):
        ai = ACT_BUY_BASE + i
        if ai >= len(mask) or not mask[ai] or not isinstance(card, dict):
            continue
        name = card.get("name_zh") or ""
        if turn >= 3 and any(k in name for k in _KEY_CARD_PARTS):
            card_races = set(card.get("races") or [])
            if not card_races or card_races & races:
                l[ai] += 0.5
        if turn >= 7 and tier >= 4:
            for k in _T0_KEY_CARDS:
                if k in name or (len(name) >= 3 and name in k):
                    l[ai] += 1.5
                    break
        if card.get("owned") == 2:
            l[ai] += 0.25
    return l
