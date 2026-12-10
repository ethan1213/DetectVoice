"""
End-to-end smoke test: synthetic audio -> train -> evaluate -> API.

It does not measure detection quality (the audio is synthetic); it checks
that the three entry points work together and agree on features and labels.
"""
import argparse
import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
SR = 16000


def _make_dataset(root: Path, n: int = 12) -> None:
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    for label in ("real", "fake"):
        (root / label).mkdir(parents=True)
        for i in range(n):
            f0 = rng.uniform(100, 220)
            if label == "real":
                x = np.sin(2 * np.pi * f0 * t) + 0.1 * rng.standard_normal(len(t))
            else:
                x = np.sign(np.sin(2 * np.pi * f0 * t))
            sf.write(root / label / f"{i}.wav", (0.3 * x).astype("float32"), SR)


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    _make_dataset(tmp_path / "data")
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["duration"] = 1.0
    cfg["data"]["augmentation"]["enabled"] = False
    cfg["training"].update(epochs=1, batch_size=4, early_stopping={"enabled": False})
    cfg["logging"]["tensorboard"]["enabled"] = False
    cfg["logging"]["mlflow"]["enabled"] = False
    cfg["models"]["deep_learning"]["cnn_2d"]["channels"] = [8, 16]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_train_evaluate_api(workspace, monkeypatch):
    import train
    import evaluate

    train.main(argparse.Namespace(model="cnn_2d", feature_type="mel_spectrogram", config="configs/config.yaml",
                                  data_dir="data", epochs=None, batch_size=None, num_workers=0))
    ckpt = workspace / "outputs" / "models" / "best_model.pt"
    manifest = workspace / "outputs" / "test_split.json"
    assert manifest.exists()

    assert ckpt.exists()

    evaluate.main(argparse.Namespace(config="configs/config.yaml", checkpoint=str(ckpt),
                                     manifest=str(manifest), batch_size=4))
    metrics = json.loads((workspace / "outputs" / "metrics.json").read_text())
    assert metrics["n_test"] == len(json.loads(manifest.read_text()))
    assert 0.0 <= metrics["accuracy"] <= 1.0

    monkeypatch.setenv("DETECTVOICE_CHECKPOINT", str(ckpt))
    monkeypatch.setenv("DETECTVOICE_CONFIG", str(workspace / "configs" / "config.yaml"))
    import main_api
    main_api = importlib.reload(main_api)
    from fastapi.testclient import TestClient

    with TestClient(main_api.app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        with open(workspace / "data" / "fake" / "0.wav", "rb") as f:
            r = client.post("/predict", files={"file": ("../../evil.wav", f, "audio/wav")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["label"] in {"fake", "real"}
        assert 0.0 <= body["probability_fake"] <= 1.0
        assert body["filename"] == "evil.wav"
        assert client.post("/predict", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 400


def test_api_without_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("DETECTVOICE_CHECKPOINT", str(tmp_path / "missing.pt"))
    monkeypatch.delenv("DETECTVOICE_CONFIG", raising=False)
    import main_api
    main_api = importlib.reload(main_api)
    from fastapi.testclient import TestClient

    with TestClient(main_api.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        r = client.post("/predict", files={"file": ("a.wav", b"RIFF", "audio/wav")})
        assert r.status_code == 503


@pytest.mark.parametrize("name", ["cnn_1d", "cnn_2d", "lstm", "bilstm", "gru", "bigru", "crnn",
                                  "resnet_audio", "harmonic_cnn", "ecapa_tdnn", "conformer"])
def test_registry_models_accept_dataset_batches(name):
    import torch
    from src.pipeline import load_config
    from src.models.model_factory import create_model

    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    model = create_model(name, "mfcc", cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, cfg["data"]["features"]["n_mfcc"], 32))
    assert out.shape == (2, 2)
