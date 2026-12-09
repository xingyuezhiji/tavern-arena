"""Local runtime for checkpoints produced by AutoTavern `train.py`.

Usage with the previously created arena connector directory:

  export TAVERN_BC_CHECKPOINT=/path/to/tavern_bc_policy.pt
  export TAVERN_POLICY_RUNTIME="tavern_bc_runtime:predict"
  ./run_local.sh practice-policy
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn as nn

from action_limits import limit_action_mask


@dataclass
class ModelConfig:
    feature_dim: int = 4017
    card_dim: int = 447
    action_dim: int = 245
    card_vocab: int = 4096
    card_emb: int = 32
    hidden: int = 512
    dropout: float = 0.05
    action_identity: bool = False
    architecture: str = "mlp"
    transformer_dim: int = 384
    transformer_layers: int = 8
    transformer_heads: int = 8
    input_compression: bool = False


class TavernBCPolicy(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.architecture == "entity_transformer":
            from entity_policy import build_entity_policy
            self.entity = build_entity_policy(nn, torch, cfg)
            return
        self.card_emb = nn.Embedding(cfg.card_vocab, cfg.card_emb, padding_idx=0)
        self.feature_net = nn.Sequential(
            nn.LayerNorm(cfg.feature_dim),
            nn.Linear(cfg.feature_dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden + cfg.card_emb, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.action_dim),
        )
        if cfg.action_identity:
            from action_identity import build_identity_head
            self.identity_head = build_identity_head(nn, torch, cfg)

    def forward(self, features, cards):
        if self.cfg.architecture == "entity_transformer":
            return self.entity(features, cards)
        cards = cards.clamp(min=0, max=self.cfg.card_vocab - 1)
        emb = self.card_emb(cards)
        present = (cards != 0).float().unsqueeze(-1)
        pooled = (emb * present).sum(dim=1) / present.sum(dim=1).clamp_min(1.0)
        f = features.float()
        # Symmetric log compression: sign(x) * ln(1 + |x|), paper §C.
        # 由 checkpoint 的 model_config.input_compression 决定，保证线上推理与
        # 训练时的输入分布一致；旧权重（如 r40）没有该字段，默认不压缩。
        # TAVERN_BC_COMPRESS=1 / TAVERN_BC_NO_COMPRESS=1 可临时强制开关。
        compress = self.cfg.input_compression
        if os.environ.get("TAVERN_BC_COMPRESS") == "1":
            compress = True
        if os.environ.get("TAVERN_BC_NO_COMPRESS") == "1":
            compress = False
        if compress:
            f = f.sign() * torch.log1p(f.abs())
        x = self.feature_net(f)
        logits = self.head(torch.cat([x, pooled], dim=-1))
        if self.cfg.action_identity:
            logits = logits + self.identity_head(x, emb, cards, pooled)
        return logits


_MODEL = None
_DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    path = os.getenv("TAVERN_BC_CHECKPOINT", "outputs/tavern_bc_policy.pt")
    payload = torch.load(path, map_location=_DEVICE)
    raw = payload["model_config"]
    cfg = ModelConfig(**{f.name: raw[f.name] for f in fields(ModelConfig) if f.name in raw})
    model = TavernBCPolicy(cfg).to(_DEVICE)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    _MODEL = model
    return model


def _no_move_guard(mask: np.ndarray) -> np.ndarray:
    """屏蔽 Move 动作 196-244（参考 delivery_20261103/docs/CHANGELOG_nomove_20261029.md）。"""
    m = mask.copy()
    m[196:245] = False
    return m


def predict(observation, context):
    model = _load_model()
    features = torch.from_numpy(np.array(observation["features"], dtype=np.float32, copy=True)).unsqueeze(0).to(_DEVICE)
    cards = torch.from_numpy(np.array(observation["cards"], dtype=np.int64, copy=True)).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        logits = model(features, cards)[0].detach().cpu().numpy()
    mask = limit_action_mask(observation["features"],
                             np.asarray(observation["action_mask"], dtype=bool))
    mask = _no_move_guard(mask)
    return np.where(mask, logits, -np.inf)
