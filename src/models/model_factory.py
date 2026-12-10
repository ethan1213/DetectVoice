"""
Model Factory

Builds any registered model from `configs/config.yaml`. Every model returned
here accepts the batches produced by AudioDeepfakeDataset for 2D features,
i.e. tensors shaped (batch, n_features, time), and outputs (batch, 2) logits
with the project convention 0 = fake, 1 = real.
"""
import inspect
from typing import Dict

import torch.nn as nn

from src.models.deep_learning.cnn_models import CNN1D, CNN2D
from src.models.deep_learning.rnn_models import LSTMDetector, BiLSTMDetector, GRUDetector, BiGRUDetector
from src.models.deep_learning.hybrid_models import CRNNDetector
from src.models.advanced.resnet_audio import ResNetAudioDetector
from src.models.advanced.harmonic_cnn import HarmonicCNN
from src.models.advanced.ecapa_tdnn import ECAPATDNNDetector
from src.models.advanced.conformer import ConformerDetector
from src.models.advanced.quartznet import QuartzNetDetector

# Models wired into train.py / evaluate.py / the API.
MODEL_REGISTRY = {
    "cnn_1d": CNN1D,
    "cnn_2d": CNN2D,
    "lstm": LSTMDetector,
    "bilstm": BiLSTMDetector,
    "gru": GRUDetector,
    "bigru": BiGRUDetector,
    "crnn": CRNNDetector,
    "resnet_audio": ResNetAudioDetector,
    "harmonic_cnn": HarmonicCNN,
    "ecapa_tdnn": ECAPATDNNDetector,
    "conformer": ConformerDetector,
    "quartznet": QuartzNetDetector,
}

# Sequence models that read (batch, time, features) instead of (batch, features, time)
_TIME_MAJOR = {"lstm", "bilstm", "gru", "bigru"}
# 2D models that expect an explicit channel axis (batch, 1, features, time)
_NEEDS_CHANNEL = {"crnn", "resnet_audio", "harmonic_cnn"}
# Models whose first layer is a 1D conv over the feature axis
_FEATURE_CHANNELS = {"ecapa_tdnn", "quartznet"}


class _InputAdapter(nn.Module):
    """Reshapes (batch, features, time) into what the wrapped model expects.

    state_dict/load_state_dict pass straight through, so checkpoints contain
    the bare model weights.
    """

    def __init__(self, model: nn.Module, mode: str):
        super().__init__()
        self.model = model
        self.mode = mode

    def forward(self, x):
        if self.mode == "time_major":
            x = x.transpose(1, 2)
        elif self.mode == "channel" and x.dim() == 3:
            x = x.unsqueeze(1)
        return self.model(x)

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        return self.model.load_state_dict(state_dict, strict=strict, **kwargs)


def get_input_size(feature_type: str, config: Dict) -> int:
    """Size of the feature axis for a given feature type."""
    feature_config = config.get("data", {}).get("features", {})
    if feature_type == "mel_spectrogram":
        return feature_config.get("n_mels", 128)
    if feature_type == "mfcc":
        return feature_config.get("n_mfcc", 40)
    if feature_type == "spectrogram":
        return feature_config.get("n_fft", 512) // 2 + 1
    return 1  # raw waveform


def _model_config(model_name: str, config: Dict) -> Dict:
    for category in ["deep_learning", "transformers", "advanced", "classical", "generative"]:
        block = config.get("models", {}).get(category, {})
        if model_name in block.get("models", []):
            return dict(block.get(model_name, {}) or {})
    return {}


def create_model(model_name: str, feature_type: str, config: Dict) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_REGISTRY)}")

    model_class = MODEL_REGISTRY[model_name]
    params = _model_config(model_name, config)
    n_feats = get_input_size(feature_type, config)

    if model_name in _TIME_MAJOR:
        params["input_size"] = n_feats
    elif model_name in _FEATURE_CHANNELS:
        params["in_channels"] = n_feats
    elif model_name == "conformer":
        params["input_dim"] = n_feats
    elif model_name == "cnn_1d" and feature_type != "waveform":
        params["in_channels"] = n_feats

    # Drop config keys the class does not accept (documented in config.yaml
    # for future variants) instead of crashing.
    accepted = set(inspect.signature(model_class.__init__).parameters) - {"self"}
    ignored = sorted(set(params) - accepted)
    if ignored:
        print(f"Note: '{model_name}' ignores config keys {ignored}")
    params = {k: v for k, v in params.items() if k in accepted}

    model = model_class(**params)
    if model_name in _TIME_MAJOR:
        model = _InputAdapter(model, "time_major")
    elif model_name in _NEEDS_CHANNEL:
        model = _InputAdapter(model, "channel")
    return model
