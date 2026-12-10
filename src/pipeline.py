"""
Shared pipeline helpers.

Training, evaluation and the API all go through these functions so that the
audio is loaded and turned into features in exactly the same way everywhere.
A mismatch here (different n_fft, normalisation, duration...) is the most
common reason a model that scores well offline fails in production.
"""
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml

from detectvoice_adversarial.src.utils.audio import AudioFeatureExtractor, load_audio

# Label convention used across the project
FAKE_LABEL = 0
REAL_LABEL = 1
LABEL_NAMES = {FAKE_LABEL: "fake", REAL_LABEL: "real"}


def load_config(config_path: str = "configs/config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def feature_params(config: Dict) -> Dict:
    """STFT / mel parameters taken from `data.features` in the config."""
    feats = config.get("data", {}).get("features", {})
    return {
        "n_fft": feats.get("n_fft", 512),
        "hop_length": feats.get("hop_length", 256),
        "n_mels": feats.get("n_mels", 128),
        "n_mfcc": feats.get("n_mfcc", 40),
    }


def build_feature_extractor(config: Dict) -> AudioFeatureExtractor:
    sr = config.get("data", {}).get("sample_rate", 16000)
    return AudioFeatureExtractor(sample_rate=sr, **feature_params(config))


def preprocess_file(
    audio_path: Path,
    config: Dict,
    feature_type: str = "mel_spectrogram",
    extractor: Optional[AudioFeatureExtractor] = None,
) -> torch.Tensor:
    """Load one audio file and return a (1, ...) feature tensor ready for a model.

    Mirrors AudioDeepfakeDataset.__getitem__ (without augmentation).
    """
    data_cfg = config.get("data", {})
    extractor = extractor or build_feature_extractor(config)
    waveform, _ = load_audio(
        audio_path,
        sample_rate=data_cfg.get("sample_rate", 16000),
        duration=data_cfg.get("duration", 3.0),
    )

    if feature_type == "waveform":
        features = waveform.squeeze(0)
    elif feature_type == "mel_spectrogram":
        features = extractor.extract_mel_spectrogram(waveform).squeeze(0)
    elif feature_type == "spectrogram":
        features = extractor.extract_spectrogram(waveform).squeeze(0)
    elif feature_type == "mfcc":
        features = extractor.extract_mfcc(waveform).squeeze(0)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

    if data_cfg.get("normalization", {}).get("enabled", True):
        features = extractor.normalize(features)

    return features.unsqueeze(0)  # add batch dimension


def load_trained_model(checkpoint_path: Path, device: str = "cpu", config: Optional[Dict] = None):
    """Rebuild a model from a checkpoint saved by MasterTrainer.

    Returns (model, run_info) where run_info has model_name / feature_type.
    The architecture is taken from the checkpoint itself, so the API and the
    evaluator always load what was actually trained.
    """
    from src.models.model_factory import create_model

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_config = ckpt.get("config") or config or {}
    run = ckpt_config.get("run", {})
    model_name = run.get("model_name") or ckpt_config.get("inference", {}).get("single_model_name", "cnn_2d")
    feature_type = run.get("feature_type") or ckpt_config.get("inference", {}).get("feature_type", "mel_spectrogram")

    model = create_model(model_name, feature_type, ckpt_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    info = {
        "model_name": model_name,
        "feature_type": feature_type,
        "epoch": ckpt.get("epoch"),
        "metric_name": ckpt.get("metric_name"),
        "metric_value": ckpt.get("metric_value"),
        "config": ckpt_config,
    }
    return model, info


def compute_eer(labels_is_fake, scores_fake) -> float:
    """Equal Error Rate, the standard metric in anti-spoofing (ASVspoof)."""
    import numpy as np
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels_is_fake, scores_fake)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2)
