"""
DetectVoice API (FastAPI) + web UI.

    python main_api.py                       # http://127.0.0.1:8000
    DETECTVOICE_CHECKPOINT=path/to/best_model.pt python main_api.py

Endpoints:
    GET  /health   -> model status
    POST /predict  -> multipart upload of an audio file, returns fake/real + probability

If no trained checkpoint is found the API starts, but /predict answers 503.
It never returns a made-up prediction.
"""
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

from src.pipeline import (FAKE_LABEL, REAL_LABEL, build_feature_extractor, load_config,
                          load_trained_model, preprocess_file)

CONFIG_PATH = os.getenv("DETECTVOICE_CONFIG", str(project_root / "configs" / "config.yaml"))
CHECKPOINT = os.getenv("DETECTVOICE_CHECKPOINT", str(project_root / "outputs" / "models" / "best_model.pt"))
MAX_UPLOAD_MB = float(os.getenv("DETECTVOICE_MAX_UPLOAD_MB", "20"))
ALLOWED_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
ALLOWED_ORIGINS = os.getenv("DETECTVOICE_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")

STATE = {"config": None, "model": None, "info": None, "extractor": None, "device": "cpu"}


def startup() -> None:
    config = load_config(CONFIG_PATH)
    device = "cuda" if torch.cuda.is_available() and config.get("inference", {}).get("device") == "cuda" else "cpu"
    STATE.update(config=config, device=device, extractor=build_feature_extractor(config))
    ckpt = Path(CHECKPOINT)
    if ckpt.exists():
        model, info = load_trained_model(ckpt, device=device, config=config)
        STATE.update(model=model, info=info)
        print(f"Model '{info['model_name']}' loaded from {ckpt} on {device}")
    else:
        print(f"WARNING: no checkpoint at {ckpt}. Train one with `python train.py --model cnn_2d`. "
              "/predict will return 503 until then.")


@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


app = FastAPI(
    title="DetectVoice API",
    description="Detección de voz sintética (audio deepfake) a partir de un archivo de audio.",
    version="2.1.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health", tags=["Status"])
def health():
    info = STATE["info"] or {}
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "model": info.get("model_name"),
        "feature_type": info.get("feature_type"),
        "device": STATE["device"],
    }


@app.post("/predict", tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="No hay un modelo entrenado cargado. Ver README > Entrenamiento.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Formato no soportado. Usa: {', '.join(sorted(ALLOWED_SUFFIXES))}")

    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Archivo sobre {MAX_UPLOAD_MB:.0f} MB")
    if not data:
        raise HTTPException(status_code=400, detail="Archivo vacío")

    # Write to a server-generated temp name: the client filename is never used as a path.
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        info = STATE["info"]
        try:
            features = preprocess_file(Path(tmp.name), STATE["config"], info["feature_type"], STATE["extractor"])
        except Exception:
            raise HTTPException(status_code=400, detail="No se pudo decodificar el audio")
        with torch.no_grad():
            probs = torch.softmax(STATE["model"](features.to(STATE["device"])), dim=1)[0].cpu()
    finally:
        os.unlink(tmp.name)

    p_fake = float(probs[FAKE_LABEL])
    p_real = float(probs[REAL_LABEL])
    return {
        "filename": Path(file.filename).name,
        "is_fake": p_fake > p_real,
        "label": "fake" if p_fake > p_real else "real",
        "probability_fake": round(p_fake, 4),
        "confidence": round(max(p_fake, p_real), 4),
        "model": info["model_name"],
        "analyzed_seconds": STATE["config"].get("data", {}).get("duration", 3.0),
    }


# Static web UI (must be mounted last so it does not shadow the API routes)
app.mount("/", StaticFiles(directory=str(project_root / "frontend"), html=True), name="frontend")

if __name__ == "__main__":
    print("DetectVoice UI: http://127.0.0.1:8000  |  API docs: http://127.0.0.1:8000/docs")
    uvicorn.run("main_api:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
