"""
Training entry point.

Examples:
    python train.py --model cnn_2d
    python train.py --model bilstm --feature-type mfcc --epochs 30
    python train.py --model cnn_2d --data-dir data/raw --epochs 5   # quick run

Expected data layout (any depth below real/ and fake/ is fine):
    <data-dir>/real/**/*.wav|flac|mp3
    <data-dir>/fake/**/*.wav|flac|mp3
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split

project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from src.pipeline import load_config, feature_params
from src.models.model_factory import create_model, MODEL_REGISTRY
from src.training.train_master import MasterTrainer
from detectvoice_adversarial.src.utils.dataloader import AudioDeepfakeDataset, create_dataloaders


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(args):
    config = load_config(args.config)

    # CLI overrides
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    seed = config.get("project", {}).get("seed", 42)
    set_seed(seed)

    data_cfg = config.get("data", {})
    aug_cfg = data_cfg.get("augmentation", {})
    dataset_path = Path(args.data_dir or config["data_source"]["local"]["path"])
    if not (dataset_path / "real").is_dir() or not (dataset_path / "fake").is_dir():
        sys.exit(f"Error: expected '{dataset_path}/real' and '{dataset_path}/fake'. See README > Datos.")

    full_dataset = AudioDeepfakeDataset(
        data_dir=dataset_path,
        sample_rate=data_cfg.get("sample_rate", 16000),
        duration=data_cfg.get("duration", 3.0),
        feature_type=args.feature_type,
        augment=aug_cfg.get("enabled", False),
        spec_augment=aug_cfg.get("spec_augment", {}).get("enabled", False),
        normalize=data_cfg.get("normalization", {}).get("enabled", True),
        feature_params=feature_params(config),
    )
    total = len(full_dataset)
    if total < 10:
        sys.exit(f"Error: only {total} audio files found in '{dataset_path}'.")

    train_size = int(total * data_cfg.get("train_split", 0.7))
    val_size = int(total * data_cfg.get("val_split", 0.15))
    test_size = total - train_size - val_size
    print(f"Split: {train_size} train / {val_size} val / {test_size} test")

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_size, val_size, test_size], generator=gen)

    # Persist the held-out test split so evaluate.py measures on unseen audio
    out_dir = Path(config.get("paths", {}).get("outputs_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    test_manifest = out_dir / "test_split.json"
    test_manifest.write_text(json.dumps([full_dataset.samples[i] for i in test_ds.indices], indent=2))
    print(f"Test split saved to {test_manifest}")

    train_loader, val_loader = create_dataloaders(
        train_dataset=train_ds,
        val_dataset=val_ds,
        batch_size=config.get("training", {}).get("batch_size", 32),
        num_workers=args.num_workers if args.num_workers is not None else config.get("hardware", {}).get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
    )

    model = create_model(model_name=args.model, feature_type=args.feature_type, config=config)
    # Stored inside the checkpoint so the API/evaluator rebuild the same model
    config["run"] = {"model_name": args.model, "feature_type": args.feature_type}

    device = config.get("hardware", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    trainer = MasterTrainer(model=model, config=config, device=device)
    trainer.train(train_loader=train_loader, val_loader=val_loader)
    print("Training finished. Next: python evaluate.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DetectVoice training runner")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY), help="Model to train")
    parser.add_argument("--feature-type", default="mel_spectrogram",
                        choices=["mel_spectrogram", "mfcc", "spectrogram", "waveform"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-dir", default=None, help="Overrides data_source.local.path")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    main(parser.parse_args())
