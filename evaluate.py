"""
Evaluate a trained checkpoint on the held-out test split.

    python evaluate.py
    python evaluate.py --checkpoint outputs/models/best_model.pt --manifest outputs/test_split.json

The test split is the one train.py saved (outputs/test_split.json), so the
numbers are always measured on audio the model never saw during training.
Results are written to outputs/metrics.json plus confusion-matrix and ROC plots.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix, roc_curve)

project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from src.pipeline import (load_config, load_trained_model, feature_params, compute_eer,
                          FAKE_LABEL)
from detectvoice_adversarial.src.utils.dataloader import AudioDeepfakeDataset


def save_plots(cm, labels_is_fake, scores_fake, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["Fake", "Real"])
    ax.set_yticks([0, 1], ["Fake", "Real"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if len(set(labels_is_fake)) == 2:
        fpr, tpr, _ = roc_curve(labels_is_fake, scores_fake)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr)
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC (positive = fake)")
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150)
        plt.close(fig)


def main(args):
    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, info = load_trained_model(Path(args.checkpoint), device=device, config=config)
    print(f"Loaded '{info['model_name']}' ({info['feature_type']}) from {args.checkpoint}")

    manifest = Path(args.manifest)
    if not manifest.exists():
        sys.exit(f"Error: {manifest} not found. Run train.py first (it writes the test split).")

    data_cfg = config.get("data", {})
    dataset = AudioDeepfakeDataset(
        metadata_file=manifest,
        sample_rate=data_cfg.get("sample_rate", 16000),
        duration=data_cfg.get("duration", 3.0),
        feature_type=info["feature_type"],
        augment=False,
        normalize=data_cfg.get("normalization", {}).get("enabled", True),
        feature_params=feature_params(config),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    labels, preds, p_fake = [], [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.softmax(model(x.to(device)), dim=1).cpu()
            labels.extend(y.tolist())
            preds.extend(probs.argmax(dim=1).tolist())
            p_fake.extend(probs[:, FAKE_LABEL].tolist())

    labels_is_fake = [int(l == FAKE_LABEL) for l in labels]
    metrics = {
        "model": info["model_name"],
        "feature_type": info["feature_type"],
        "n_test": len(labels),
        "accuracy": accuracy_score(labels, preds),
        "precision_fake": precision_score(labels, preds, pos_label=FAKE_LABEL, zero_division=0),
        "recall_fake": recall_score(labels, preds, pos_label=FAKE_LABEL, zero_division=0),
        "f1_fake": f1_score(labels, preds, pos_label=FAKE_LABEL, zero_division=0),
    }
    if len(set(labels_is_fake)) == 2:
        metrics["roc_auc"] = roc_auc_score(labels_is_fake, p_fake)
        metrics["eer"] = compute_eer(labels_is_fake, p_fake)
    cm = confusion_matrix(labels, preds, labels=[FAKE_LABEL, 1 - FAKE_LABEL])
    metrics["confusion_matrix"] = cm.tolist()

    for k, v in metrics.items():
        print(f"{k:>16}: {v:.4f}" if isinstance(v, float) else f"{k:>16}: {v}")

    out_dir = Path(config.get("paths", {}).get("outputs_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plots_dir = Path(config.get("paths", {}).get("plots_dir", "outputs/plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_plots(cm, labels_is_fake, p_fake, plots_dir)
    print(f"Saved {out_dir / 'metrics.json'} and plots in {plots_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DetectVoice evaluation")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/models/best_model.pt")
    parser.add_argument("--manifest", default="outputs/test_split.json")
    parser.add_argument("--batch-size", type=int, default=16)
    main(parser.parse_args())
