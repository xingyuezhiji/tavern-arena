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
    handoff_embedding: int = 16
    handoff_hidden: tuple = (256, 256)
    transformer_dim: int = 384
    transformer_layers: int = 8
    transformer_heads: int = 8
    input_compression: bool = False


class TavernBCPolicy(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.architecture == "handoff":
            # AutoTavern handoff checkpoint: stable observe2 prefix + 16-d card
            # embeddings through 2x256 Tanh layers (1.53M parameters).
            self.embedding = nn.Embedding(cfg.card_vocab, cfg.handoff_embedding, padding_idx=0)
            width = 3227 + 124 * cfg.handoff_embedding
            layers = []
            for hidden in cfg.handoff_hidden:
                layers.extend([nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.Tanh()])
                width = hidden
            self.encoder = nn.Sequential(*layers)
            self.actor = nn.Linear(width, cfg.action_dim)
            return
        if cfg.architecture == "entity_transformer":
            from entity_policy import build_entity_policy
            self.entity = build_entity_policy(nn, torch, cfg)
            return
        if cfg.architecture != "mlp":
            raise ValueError("unsupported policy architecture")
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
        if self.cfg.architecture == "handoff":
            f = features.float()[:, :3227]
            f = f.sign() * f.abs().log1p()
            c = cards[:, :124].clamp(0, self.cfg.card_vocab - 1)
            x = torch.cat((f, self.embedding(c).flatten(start_dim=1)), dim=1)
            return self.actor(self.encoder(x))
        if self.cfg.architecture == "entity_transformer":
            return self.entity(features, cards)
        cards = cards.clamp(min=0, max=self.cfg.card_vocab - 1)
        emb = self.card_emb(cards)
        present = (cards != 0).float().unsqueeze(-1)
        pooled = (emb * present).sum(dim=1) / present.sum(dim=1).clamp_min(1.0)
        f = features.float()
        if self.cfg.input_compression:
            # 对称对数压缩: sign(x) * ln(1 + |x|)，与论文 §C 一致。
            # 仅当 checkpoint 的 model_config 显式开启时才生效，避免训练与
            # 线上推理的输入分布不一致（r40 等旧权重保持不压缩）。
            f = f.sign() * torch.log1p(f.abs())
        x = self.feature_net(f)
        logits = self.head(torch.cat([x, pooled], dim=-1))
        if self.cfg.action_identity:
            logits = logits + self.identity_head(x, emb, cards, pooled)
        return logits


_MODEL = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _torch_load(path: str):
    """兼容 torch>=2.6 默认 weights_only=True：老 checkpoint 可能有非张量字段。"""
    try:
        return torch.load(path, map_location=_DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=_DEVICE)


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    path = os.getenv("TAVERN_BC_CHECKPOINT", "outputs/tavern_bc_policy.pt")
    payload = _torch_load(path)
    raw_cfg = dict(payload["model_config"])
    known = {f.name for f in fields(ModelConfig)}
    unknown = sorted(set(raw_cfg) - known)
    if unknown:
        print(f"[tavern_bc_runtime] WARN unknown model_config keys ignored: {unknown}", flush=True)
    cfg = ModelConfig(**{k: v for k, v in raw_cfg.items() if k in known})
    model = TavernBCPolicy(cfg).to(_DEVICE)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    _MODEL = model
    return model


def predict(observation, context):
    model = _load_model()
    features = torch.from_numpy(np.array(observation["features"], dtype=np.float32, copy=True)).unsqueeze(0).to(_DEVICE)
    cards = torch.from_numpy(np.array(observation["cards"], dtype=np.int64, copy=True)).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        logits = model(features, cards)[0].detach().cpu().numpy()
    mask = limit_action_mask(observation["features"],
                             np.asarray(observation["action_mask"], dtype=bool))
    return np.where(mask, logits, -np.inf)
