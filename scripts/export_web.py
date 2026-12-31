"""
export_web.py — package the trained model so it runs in a browser tab.

Writes everything the static site in docs/ needs:

    docs/model/clicklens.onnx     EfficientNet-B0 + classifier, with three outputs:
                                    probs      (1, 3)       Low / Medium / High
                                    cams       (1, 3, 7, 7) Grad-CAM map per class
                                    embedding  (1, 1280)    pooled backbone features
    docs/data/embeddings.bin      the reference set's embeddings, L2-normalised, int8
    docs/data/library.json        video id, niche, label, title, channel, held-out flag per row
    docs/data/metrics.json        copied from data/outputs/channel_split_metrics.json

Grad-CAM is normally computed with autograd, which ONNX Runtime Web does not
have. For this architecture the gradient has a closed form, so it is written
into the exported graph. After the last activation the network is

    pooled = mean over the 7x7 grid of A        A: (1280, 7, 7)
    logits = W2 . relu(W1 . pooled + b1) + b2

so d logit_c / d A[k, i, j] = (W2[c] * (hidden > 0)) . W1[:, k] / 49 at every
position, and the map is relu(sum_k weight[c, k] * A[k]). The maps are taken
at the last activation, where the original backend hooked the convolution
just before it.

Usage:
    python scripts/export_web.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = PROJECT_ROOT / "models" / "efficientnet_best.pth"
EMBEDDINGS = PROJECT_ROOT / "data" / "processed" / "embeddings.npy"
FEATURES = PROJECT_ROOT / "data" / "processed" / "features.csv"
METRICS = PROJECT_ROOT / "data" / "outputs" / "channel_split_metrics.json"
DOCS = PROJECT_ROOT / "docs"


class WebModel(nn.Module):
    """The classifier with Grad-CAM and the embedding as extra outputs."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.fc1, self.fc2 = net.classifier[0], net.classifier[3]

    def forward(self, x: torch.Tensor):
        feats = self.net.forward_features(x)                 # (B, 1280, 7, 7)
        pooled = feats.mean(dim=(2, 3))                      # (B, 1280)
        hidden = self.fc1(pooled)                            # (B, 256)
        logits = self.fc2(torch.relu(hidden))                # (B, 3)
        mask = (hidden > 0).to(feats.dtype)                  # (B, 256)
        # (B, 3, 256) @ (256, 1280) -> per-class channel weights (B, 3, 1280)
        weights = (self.fc2.weight.unsqueeze(0) * mask.unsqueeze(1)) @ self.fc1.weight
        cams = torch.relu(torch.einsum("bck,bkhw->bchw", weights, feats))
        return torch.softmax(logits, dim=1), cams, pooled


def load_net() -> nn.Module:
    net = timm.create_model("efficientnet_b0", pretrained=False)
    net.classifier = nn.Sequential(
        nn.Linear(net.num_features, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3),
    )
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return net.eval()


def check_gradcam(net: nn.Module, web: WebModel) -> float:
    """Largest difference between the closed-form maps and autograd."""
    x = torch.randn(2, 3, 224, 224)
    _, cams, _ = web(x)
    feats = net.forward_features(x).detach().requires_grad_(True)
    logits = net.classifier(feats.mean(dim=(2, 3)))
    worst = 0.0
    for c in range(3):
        grad, = torch.autograd.grad(logits[:, c].sum(), feats, retain_graph=True)
        ref = torch.relu((grad.sum(dim=(2, 3), keepdim=True) * feats).sum(dim=1))
        worst = max(worst, float((ref - cams[:, c]).abs().max()))
    return worst


def main() -> None:
    net = load_net()
    web = WebModel(net).eval()
    print(f"Grad-CAM closed form vs autograd, max abs difference: {check_gradcam(net, web):.2e}")

    (DOCS / "model").mkdir(parents=True, exist_ok=True)
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    onnx_path = DOCS / "model" / "clicklens.onnx"
    torch.onnx.export(
        web, torch.randn(1, 3, 224, 224), str(onnx_path),
        input_names=["image"], output_names=["probs", "cams", "embedding"],
        opset_version=17, dynamo=False,
    )

    import onnxruntime as ort
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        want = [t.numpy() for t in web(x)]
    got = ort.InferenceSession(str(onnx_path)).run(None, {"image": x.numpy()})
    print("ONNX vs PyTorch, max abs difference:",
          ", ".join(f"{n} {np.abs(a - b).max():.2e}" for n, a, b in zip(["probs", "cams", "embedding"], want, got)))
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # Reference library for "similar thumbnails": unit vectors stored as int8.
    emb = np.load(EMBEDDINGS).astype(np.float32)
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    scale = 127.0 / np.abs(unit).max()
    q = np.round(unit * scale).astype(np.int8)
    q.tofile(DOCS / "data" / "embeddings.bin")
    # How much does int8 change the neighbours? Compare top-5 lists on a sample.
    idx = np.random.default_rng(0).choice(len(unit), 200, replace=False)
    exact = np.argsort(-(unit[idx] @ unit.T), axis=1)[:, 1:6]
    qf = q.astype(np.float32)
    approx = np.argsort(-(qf[idx] @ qf.T), axis=1)[:, 1:6]
    overlap = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(exact, approx)])
    print(f"int8 embeddings keep {overlap:.1%} of exact top-5 neighbours")

    df = pd.read_csv(FEATURES)
    assert len(df) == len(emb), "features.csv and embeddings.npy are out of step"
    # Mark the rows train_efficientnet.py held out as its test set, so the
    # site's spot check can draw only from thumbnails the model did not train on.
    from sklearn.model_selection import train_test_split
    strat = df["CTR_label"] + "_" + df["niche"].astype(str)
    _, test_df = train_test_split(df, test_size=0.15, random_state=42, stratify=strat)
    held_out = set(test_df.index)
    library = {
        "dim": int(emb.shape[1]), "count": int(len(emb)), "scale": float(scale),
        "niches": sorted(df["niche"].unique().tolist()),
        "rows": [
            [r.video_id, r.niche, r.CTR_label, str(r.title)[:90], str(r.channel_title)[:40],
             1 if r.Index in held_out else 0]
            for r in df.itertuples()
        ],
    }
    (DOCS / "data" / "library.json").write_text(json.dumps(library, ensure_ascii=False, separators=(",", ":")))
    if METRICS.exists():
        shutil.copy(METRICS, DOCS / "data" / "metrics.json")
    print("Wrote docs/data/embeddings.bin, library.json" + (", metrics.json" if METRICS.exists() else ""))


if __name__ == "__main__":
    main()
