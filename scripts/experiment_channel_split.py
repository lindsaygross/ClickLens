"""
experiment_channel_split.py — does the model work on channels it has not seen?

The original pipeline splits train/val/test by video. The dataset has 3,480
videos from only 119 channels, and a channel's thumbnails share a visual
style and mostly share a label, so a per-video split lets the model score by
recognising channels.

This script trains the same EfficientNet-B0 recipe as train_efficientnet.py
(blocks 5-6 and the classifier head fine-tuned, everything else frozen,
Adam 1e-4, early stopping on validation loss) under two 5-fold protocols:

    video    folds are stratified by label and niche, channels are mixed
    channel  every channel sits wholly inside one fold

and scores the checkpoint shipped in models/ on the original test split,
broken down no further because that split has no unseen channels.

To make ten training runs practical on a CPU, the frozen layers are run once
per image and cached, so there is no random-crop or colour augmentation, only
a horizontal flip. Both protocols get the same treatment.

Usage:
    python scripts/experiment_channel_split.py --thumbs data/raw_flat \
        --pretrained path/to/efficientnet_b0_ra-3dd342df.pth

    --thumbs      folder of <video_id>.jpg files (or use thumbnail_path from features.csv)
    --pretrained  timm efficientnet_b0 ImageNet weights; omit to let timm download them

Output: data/outputs/channel_split_metrics.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"
SHIPPED = PROJECT_ROOT / "models" / "efficientnet_best.pth"
OUT = PROJECT_ROOT / "data" / "outputs" / "channel_split_metrics.json"

LABELS = {"Low": 0, "Medium": 1, "High": 2}
SEED, BATCH, EPOCHS, PATIENCE, LR, FOLDS = 42, 32, 30, 5, 1e-4, 5
FROZEN_BLOCKS = 5  # blocks 0-4 stay frozen, 5-6 are fine-tuned

EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build(pretrained: str | None) -> nn.Module:
    """EfficientNet-B0 with the project's classifier head."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained is None)
    if pretrained:
        model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.classifier = nn.Sequential(
        nn.Linear(model.num_features, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3),
    )
    return model


def trunk(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The frozen part: stem and blocks 0-4."""
    x = model.bn1(model.conv_stem(x))
    return model.blocks[:FROZEN_BLOCKS](x)


def tail(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The fine-tuned part: blocks 5-6, head convolution, pooling, classifier."""
    x = model.blocks[FROZEN_BLOCKS:](x)
    x = model.bn2(model.conv_head(x))
    return model.classifier(model.global_pool(x))


def load_images(df: pd.DataFrame, thumbs: Path | None) -> tuple[torch.Tensor, np.ndarray]:
    """Return a tensor of preprocessed thumbnails and the row indices that loaded."""
    tensors, kept = [], []
    for i, row in enumerate(df.itertuples()):
        path = thumbs / f"{row.video_id}.jpg" if thumbs else PROJECT_ROOT / row.thumbnail_path
        try:
            tensors.append(EVAL_TF(Image.open(path).convert("RGB")))
            kept.append(i)
        except (FileNotFoundError, OSError):
            continue
    return torch.stack(tensors), np.array(kept)


@torch.no_grad()
def cache_trunk(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Run the frozen layers once. Returns (N, 2, C, H, W): original and flipped."""
    model.eval()
    out = []
    for i in range(0, len(images), 64):
        x = images[i:i + 64]
        out.append(torch.stack([trunk(model, x), trunk(model, torch.flip(x, dims=[3]))], dim=1).half())
        print(f"  cached {min(i + 64, len(images))}/{len(images)}", end="\r")
    print()
    return torch.cat(out)


def scores(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    hi, lo = probs[y == 2, 2], probs[y == 0, 2]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        # How often a High thumbnail gets a higher P(High) than a Low one: the
        # comparison the app actually makes when it ranks candidates.
        "high_beats_low": float((hi[:, None] > lo[None, :]).mean()),
        "auc_high_vs_rest": float(roc_auc_score(y == 2, probs[:, 2])),
    }


def train_fold(pretrained, feats, y, tr, va, te, seed) -> np.ndarray:
    """Fine-tune the tail on cached features. Returns test-set probabilities."""
    torch.manual_seed(seed)
    model = build(pretrained)
    for p in model.parameters():
        p.requires_grad = False
    for p in list(model.blocks[FROZEN_BLOCKS:].parameters()) + list(model.classifier.parameters()):
        p.requires_grad = True
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.from_numpy(y)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def predict(idx):
        model.eval()
        logits = torch.cat([tail(model, feats[idx[i:i + 128], 0].float()) for i in range(0, len(idx), 128)])
        return logits

    best, best_state, stale = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            if len(b) < 2:
                continue
            flip = torch.from_numpy(rng.integers(0, 2, len(b)))
            x = feats[b, flip].float()
            opt.zero_grad()
            loss_fn(tail(model, x), yt[b]).backward()
            opt.step()
        val_loss = loss_fn(predict(va), yt[va]).item()
        sched.step(val_loss)
        if val_loss < best:
            best, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return torch.softmax(predict(te), 1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thumbs", type=Path, default=None)
    ap.add_argument("--pretrained", type=str, default=None)
    args = ap.parse_args()
    torch.manual_seed(SEED)

    df = pd.read_csv(FEATURES_CSV)
    images, kept = load_images(df, args.thumbs)
    print(f"Loaded {len(kept)} of {len(df)} thumbnails")
    y_all = df["CTR_label"].map(LABELS).to_numpy()
    result = {
        "n_videos": int(len(df)), "n_thumbnails_available": int(len(kept)),
        "n_channels": int(df["channel_id"].nunique()),
        "same_label_share_within_channel": float(
            (df.groupby("channel_id")["CTR_label"].agg(lambda s: s.value_counts().iloc[0]).sum()) / len(df)
        ),
    }

    # --- the shipped checkpoint on the original (per-video) test split ---
    if SHIPPED.exists():
        strat = df["CTR_label"] + "_" + df["niche"].astype(str)
        _, test_df = train_test_split(df, test_size=0.15, random_state=SEED, stratify=strat)
        pos = {row: i for i, row in enumerate(kept)}
        test_rows = [r for r in test_df.index if r in pos]
        shipped = build(args.pretrained)
        shipped.load_state_dict(torch.load(SHIPPED, map_location="cpu", weights_only=True))
        shipped.eval()
        with torch.no_grad():
            x = images[[pos[r] for r in test_rows]]
            probs = torch.cat([torch.softmax(shipped(x[i:i + 64]), 1) for i in range(0, len(x), 64)]).numpy()
        result["shipped_checkpoint_original_test_split"] = {"n": len(test_rows), **scores(y_all[test_rows], probs)}
        print("Shipped checkpoint:", result["shipped_checkpoint_original_test_split"])

    # --- retrain under both protocols ---
    print("Caching frozen-layer features...")
    feats = cache_trunk(build(args.pretrained), images)
    sub = df.iloc[kept].reset_index(drop=True)
    y = sub["CTR_label"].map(LABELS).to_numpy()
    strat = (sub["CTR_label"] + "_" + sub["niche"].astype(str)).to_numpy()
    groups = sub["channel_id"].to_numpy()

    protocols = {
        "video": list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, strat)),
        "channel": list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y, groups)),
    }
    for name, splits in protocols.items():
        folds, probs_all = [], np.zeros((len(y), 3))
        test_sets = [te for _, te in splits]
        for k in range(FOLDS):
            te, va = test_sets[k], test_sets[(k + 1) % FOLDS]
            tr = np.setdiff1d(np.arange(len(y)), np.concatenate([te, va]))
            probs = train_fold(args.pretrained, feats, y, tr, va, te, SEED + k)
            probs_all[te] = probs
            folds.append(scores(y[te], probs))
            print(f"  {name} fold {k + 1}: acc {folds[-1]['accuracy']:.3f}  high>low {folds[-1]['high_beats_low']:.3f}")
        result[f"retrained_{name}_split"] = {
            "pooled": scores(y, probs_all),
            "fold_accuracy": [f["accuracy"] for f in folds],
            "fold_accuracy_std": float(np.std([f["accuracy"] for f in folds])),
            "by_niche": {n: scores(y[sub["niche"] == n], probs_all[(sub["niche"] == n).to_numpy()])
                         for n in sorted(sub["niche"].unique())},
        }
        print(name, result[f"retrained_{name}_split"]["pooled"])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, indent=2))

    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
