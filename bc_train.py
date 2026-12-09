#!/usr/bin/env python3
"""
行为克隆（Behavior Cloning）训练脚本

数据源: selfplay.py 输出的 jsonl（每行含 features, cards, action_mask, action, placement）

特点:
- 直接读 jsonl，支持多文件合并
- Masked CrossEntropy: 利用 action_mask 只在合法动作上算 loss（和 arena inference 一致）
- 可加权: placement 好（排名靠前）的样本权重更高
- 热启动: 从已有 checkpoint 接续训练，也能从头训

Usage:
  python3 bc_train.py \
    --data guided_rollouts.jsonl data_r0240_greedy.jsonl \
    --checkpoint models/tavern_guide_r0240.pt \
    --output models/bc_r0240_il/ \
    --epochs 5 --batch 256 --lr 1e-5
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

AUTO_TAVERN = Path(os.environ.get("AUTO_TAVERN", "/Users/jusbinzhong/python_project/project/AutoTavern"))
sys.path.insert(0, str(AUTO_TAVERN))
sys.path.insert(0, str(Path(__file__).parent))

FEATURE_DIM = 4017
CARD_DIM = 447
ACTION_DIM = 245


class JsonlDataset(Dataset):
    """从一个或多个 jsonl 文件加载 (features, cards, mask, action) 样本。"""

    def __init__(self, jsonl_paths: list[str], max_samples: int = 0):
        super().__init__()
        self.samples: list[dict] = []
        self.weights: list[float] = []

        for p in jsonl_paths:
            path = Path(p)
            if not path.exists():
                print(f"  [WARN] {path} not found, skip")
                continue
            print(f"  Loading {path} ...")
            t0 = time.time()
            loaded = 0
            with open(path, "r") as f:
                for line in tqdm(f, desc=f"  {path.name}", unit="line"):
                    if max_samples > 0 and loaded >= max_samples:
                        break
                    try:
                        entry = json.loads(line.strip())
                        feats = np.array(entry.get("features", []), dtype=np.float32)
                        cards = np.array(entry.get("cards", []), dtype=np.int32)
                        action = int(entry.get("action", 0))
                        mask = np.array(entry.get("action_mask", []), dtype=np.uint8).astype(bool)
                        placement = int(entry.get("placement", 8))

                        if (feats.shape[0] != FEATURE_DIM or cards.shape[0] != CARD_DIM
                                or mask.shape[0] != ACTION_DIM or action >= ACTION_DIM):
                            continue
                        if not mask[action]:
                            continue  # 标签动作非法则跳过

                        self.samples.append({
                            "features": feats,
                            "cards": cards,
                            "mask": mask,
                            "action": action,
                            "placement": placement,
                        })
                        # 权重: 排名越靠前权重越大（吃鸡样本更值钱）
                        # placement 1=吃鸡, 8=老八
                        if placement <= 4:
                            w = 2.0
                        elif placement <= 6:
                            w = 1.0
                        else:
                            w = 0.5
                        self.weights.append(w)
                        loaded += 1
                    except Exception:
                        continue
            print(f"  -> {loaded} valid samples in {time.time()-t0:.1f}s")

        if not self.samples:
            raise RuntimeError("No valid samples loaded!")

        self._w_arr = np.array(self.weights, dtype=np.float64)
        print(f"✅ Total: {len(self.samples)} samples, "
              f"weight sum={self._w_arr.sum():.0f}, "
              f"weighted effective n={self._w_arr.sum()/self._w_arr.mean():.0f}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            torch.from_numpy(s["features"]),
            torch.from_numpy(s["cards"]).long(),
            torch.from_numpy(s["mask"]),
            torch.tensor(s["action"], dtype=torch.long),
            torch.tensor(s["placement"], dtype=torch.float32),
        )


def masked_cross_entropy(logits: torch.Tensor, action: torch.Tensor,
                         mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Masked cross-entropy: 只在合法动作上算 softmax + CE。

    logits:  [B, A]
    action:  [B]
    mask:    [B, A] bool
    weight:  [B] 每个样本的权重（可选）
    """
    # 非法动作设为 -inf，不参与 softmax
    l = logits.masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(l, dim=-1)
    nll = -log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
    # 安全起见，确保 label 动作在 mask 内
    valid = mask.gather(1, action.unsqueeze(1)).squeeze(1).float()
    nll = nll * valid
    if weight is not None:
        nll = nll * weight
    return nll.sum() / (valid.sum() + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    help="一个或多个 jsonl 文件路径（selfplay 输出）")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="热启动 checkpoint；不指定则从头训")
    ap.add_argument("--output", type=str, default="./models/bc_il")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-samples", type=int, default=0,
                    help="每个文件最多加载多少样本，0=全部")
    ap.add_argument("--no-weight", action="store_true",
                    help="不使用 placement 加权采样")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--val-split", type=float, default=0.02)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(out_dir / "tb_logs")

    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available()
                             else "cpu")
    print(f"Device: {device}")

    # --- Dataset ---
    dataset = JsonlDataset(args.data, args.max_samples)

    n_val = max(1, int(len(dataset) * args.val_split))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])

    # 采样策略
    if args.no_weight:
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                  num_workers=0, pin_memory=False)
    else:
        indices = train_ds.indices
        sampler = WeightedRandomSampler(
            [dataset.weights[i] for i in indices],
            num_samples=len(train_ds), replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                                  num_workers=0, pin_memory=False)

    val_loader = DataLoader(val_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0)

    # --- Model ---
    sys.path.insert(0, str(AUTO_TAVERN))
    sys.path.insert(0, str(Path(__file__).parent))
    from tavern_bc_runtime import _load_model, _DEVICE as rt_dev
    saved_cfg_dict = None  # 训练中使用原始 config 保存
    if args.checkpoint:
        os.environ["TAVERN_BC_CHECKPOINT"] = args.checkpoint
        # 先读 checkpoint 的 model_config，确保保存时结构一致
        raw = torch.load(args.checkpoint, map_location="cpu")
        saved_cfg_dict = raw.get("model_config")
        model = _load_model()  # eval mode; we'll set train() below
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        from tavern_bc_runtime import TavernBCPolicy, ModelConfig
        cfg = ModelConfig()
        saved_cfg_dict = {f.name: getattr(cfg, f.name) for f in ModelConfig.__dataclass_fields__.values()}
        model = TavernBCPolicy(cfg)
        print("Training from scratch")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e6:.2f}M params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    use_scaler = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if hasattr(torch, "cuda") else None

    # 算样本权重 tensor
    train_sample_weights = None
    if not args.no_weight:
        # 为 train loader 的每个样本准备权重
        # 但 WeightedRandomSampler 已经隐式做了，这里用 1.0 即可
        pass

    best_val_acc = 0.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        acc_sum = 0.0
        n_sum = 0

        for f, c, m, a, p in tqdm(train_loader, desc=f"Epoch {epoch} train", unit="b"):
            f = f.to(device, non_blocking=False)
            c = c.to(device, non_blocking=False)
            m = m.to(device, non_blocking=False)
            a = a.to(device, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            logits = model(f, c)
            loss = masked_cross_entropy(logits, a, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # acc: 只在合法动作内 argmax
            l_masked = logits.masked_fill(~m, -1e9)
            pred = l_masked.argmax(dim=-1)
            acc = (pred == a).float().mean()

            bs = f.shape[0]
            loss_sum += loss.item() * bs
            acc_sum += acc.item() * bs
            n_sum += bs

            writer.add_scalar("Loss/train", loss.item(), global_step)
            writer.add_scalar("Acc/train", acc.item(), global_step)
            global_step += 1

        train_loss = loss_sum / n_sum
        train_acc = acc_sum / n_sum

        # --- Validation ---
        model.eval()
        v_loss_sum = v_acc_sum = v_n_sum = 0
        with torch.no_grad():
            for f, c, m, a, p in val_loader:
                f = f.to(device)
                c = c.to(device)
                m = m.to(device)
                a = a.to(device)
                logits = model(f, c)
                loss = masked_cross_entropy(logits, a, m)
                l_masked = logits.masked_fill(~m, -1e9)
                pred = l_masked.argmax(dim=-1)
                acc = (pred == a).float().mean()
                bs = f.shape[0]
                v_loss_sum += loss.item() * bs
                v_acc_sum += acc.item() * bs
                v_n_sum += bs

        val_loss = v_loss_sum / v_n_sum
        val_acc = v_acc_sum / v_n_sum

        print(f"\nEpoch {epoch}: train_loss={train_loss:.4f} acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} acc={val_acc:.4f}")

        writer.add_scalar("Loss/val", val_loss, global_step)
        writer.add_scalar("Acc/val", val_acc, global_step)

        # --- Save ---
        # 保存完整 checkpoint（用原始 model_config，state_dict 匹配）
        save_path = out_dir / f"epoch_{epoch}.pt"
        payload = {"model_config": saved_cfg_dict, "state_dict": model.state_dict()}
        torch.save(payload, save_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = out_dir / "best.pt"
            torch.save(payload, best_path)
            print(f"  ✅ New best → {best_path}  acc={best_val_acc:.4f}")

    print(f"\n🎉 Done! Best val acc: {best_val_acc:.4f}")
    writer.close()


if __name__ == "__main__":
    main()
