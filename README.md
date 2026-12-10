# DetectVoice

**Detección de voz sintética (audio deepfake) para prevenir estafas por clonación de voz.**

[![CI](https://github.com/ethan1213/DetectVoice/actions/workflows/ci.yml/badge.svg)](https://github.com/ethan1213/DetectVoice/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Hoy basta con unos segundos de audio de una persona para clonar su voz y llamar a su familia pidiendo dinero. DetectVoice es un framework open source para **entrenar, evaluar y desplegar detectores que distinguen una voz humana de una generada por IA** (TTS y conversión de voz), con una interfaz web pensada para que cualquier persona, sin saber de IA, pueda subir un audio y recibir una alerta.

Incluye además una **suite de robustez adversarial**: ataques que intentan engañar al detector (FGSM, PGD, Carlini-Wagner, DeepFool, perturbaciones espectrales) y entrenamiento adversarial para endurecerlo, porque un detector que se rompe con ruido imperceptible no sirve en el mundo real.

---

## Qué incluye

| Componente | Descripción |
|---|---|
| **Pipeline de features** | Audio → mel-espectrograma, MFCC, espectrograma o forma de onda. Mismo preprocesamiento en entrenamiento, evaluación y API (`src/pipeline.py`). |
| **12 arquitecturas integradas** | CNN 1D/2D, LSTM, BiLSTM, GRU, BiGRU, CRNN, ResNet-Audio, Harmonic CNN, ECAPA-TDNN, Conformer, QuartzNet. Se eligen con `--model`. |
| **Entrenamiento** | AdamW, cosine annealing, early stopping, gradient clipping, checkpoint del mejor modelo, split train/val/test reproducible (semilla fija). TensorBoard y MLflow opcionales. |
| **Evaluación** | Accuracy, precision/recall/F1 sobre la clase *fake*, ROC-AUC y **EER** (métrica estándar de ASVspoof) sobre un test set que el modelo nunca vio. Guarda `metrics.json`, matriz de confusión y curva ROC. |
| **API + Web** | FastAPI (`/predict`, `/health`, docs en `/docs`) y una interfaz web en español para subir audios. |
| **Suite adversarial** | `detectvoice_adversarial/`: ataques, entrenamiento adversarial, evaluación de robustez, exportación a TorchScript/ONNX. Ver su [README](detectvoice_adversarial/README.md). |
| **Módulos experimentales** | Detectores con Wav2Vec2, HuBERT y AST (transformers), modelos clásicos (SVM, XGBoost, RF), ensambles y variante en Huawei MindSpore. Implementados como módulos, aún no conectados al runner de entrenamiento. |

```mermaid
flowchart LR
    A[Audio<br/>wav · flac · mp3] --> B[Carga + resample 16 kHz<br/>mono, 3 s]
    B --> C[Features<br/>mel · MFCC · STFT]
    C --> D[Modelo<br/>CNN · RNN · ECAPA · Conformer…]
    D --> E{P fake}
    E --> F[API /predict<br/>+ interfaz web]
    D -. ataques FGSM/PGD/C&W .-> G[Suite adversarial<br/>robustez + adv. training]
```

## Estado del proyecto

- ✅ Pipeline completo y probado de punta a punta: datos → entrenamiento → evaluación → API → web (tests automáticos en CI).
- ✅ Suite adversarial con tests.
- ⏳ **Pesos pre-entrenados y resultados de benchmark aún no publicados.** El repo no incluye un modelo entrenado; para usar la API hay que entrenar uno (instrucciones abajo). Las métricas que obtengas dependen del dataset que uses.
- 🔜 Integrar los detectores basados en transformers al runner, publicar pesos y resultados sobre ASVspoof 2019 LA, y análisis en tiempo real por fragmentos.

## Instalación

```bash
git clone https://github.com/ethan1213/DetectVoice.git
cd DetectVoice
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Solo CPU (más liviano):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Opcionales (MLflow, TensorBoard, transformers, ONNX…):
pip install -r requirements-extra.txt
```

Para MP3/M4A necesitas `ffmpeg` instalado en el sistema. WAV y FLAC funcionan sin nada extra.

## Datos

Organiza los audios así (se aceptan subcarpetas):

```
data/raw/
├── real/   # voz humana   (.wav .flac .mp3)
└── fake/   # voz generada con IA
```

Convención de etiquetas: `0 = fake`, `1 = real`. Ver más abajo la lista de datasets recomendados.

## Entrenamiento

```bash
python train.py --model cnn_2d                         # mel-espectrograma (por defecto)
python train.py --model ecapa_tdnn --feature-type mfcc
python train.py --model bilstm --epochs 30 --data-dir /ruta/a/mis/datos
```

Esto guarda `outputs/models/best_model.pt` (incluye arquitectura y features usadas) y `outputs/test_split.json` con los audios reservados para test. Toda la configuración está en `configs/config.yaml`.

## Evaluación

```bash
python evaluate.py
```

Mide sobre el test split guardado y deja `outputs/metrics.json`, `outputs/plots/confusion_matrix.png` y `outputs/plots/roc_curve.png`.

## API e interfaz web

```bash
python main_api.py
# Web:  http://127.0.0.1:8000
# Docs: http://127.0.0.1:8000/docs
```

```bash
curl -F "file=@llamada.wav" http://127.0.0.1:8000/predict
```

```json
{"filename": "llamada.wav", "is_fake": true, "label": "fake",
 "probability_fake": 0.93, "confidence": 0.93, "model": "cnn_2d", "analyzed_seconds": 3.0}
```

Variables de entorno: `DETECTVOICE_CHECKPOINT`, `DETECTVOICE_CONFIG`, `DETECTVOICE_MAX_UPLOAD_MB` (20 por defecto), `DETECTVOICE_CORS_ORIGINS`, `HOST`, `PORT`. Si no hay un modelo entrenado, `/predict` responde `503`: la API nunca inventa una predicción. Los archivos subidos se procesan en un temporal y se borran de inmediato.

## Tests

```bash
pip install pytest httpx
pytest -q
```

Incluye un test de punta a punta (audio sintético → entrenamiento → evaluación → API), pruebas de cada arquitectura integrada y de los ataques adversariales.

## Estructura

```
├── train.py · evaluate.py · main_api.py   # puntos de entrada
├── configs/config.yaml                    # toda la configuración
├── src/
│   ├── pipeline.py                        # carga de audio, features, carga de modelos
│   ├── models/                            # deep_learning, advanced, transformers, classical, ensemble
│   ├── training/train_master.py           # loop de entrenamiento
│   ├── preprocessing/ · visualization/
├── detectvoice_adversarial/               # ataques, adv. training, robustez, export
├── frontend/index.html                    # interfaz web
└── tests/
```

## Datasets recomendados

Datasets públicos de voz real y sintética recomendados para entrenar y evaluar:

### ASVspoof 2019 — Real + Sintética (TTS, VC, Replay)
Dataset clásico y base de investigación para detección de audio falsificado.

- Sitio oficial: https://www.asvspoof.org/index2019.html
- Info completa: https://cisaad.umbc.edu/asvspoof-2019-a-large-scale-public-database-of-synthesized-converted-and-replayed-speech/
- MOS / Listening tests: https://zenodo.org/records/8412617

### DSD-Corpus — Diverse Synthesizer for Deepfake Voice Detection
Dataset moderno de voces reales y sintetizadas por múltiples TTS.

- Descarga: https://zenodo.org/records/13788455

### LibriTTS — Voces Reales (Multi-Speaker)
Corpus ampliamente usado para TTS y como base de voces reales.

- LibriTTS (SLR60): https://us.openslr.org/60/
- LibriTTS-R (restaurado – SLR141): https://www.openslr.org/141/
- Información extra: https://korshakov.com/datasets/libritts-r

### AUDETER — Deepfake Audio Detection Dataset (Alta Realidad)
Dataset de gran escala con sintetizadores modernos (2024–2025).

- Paper: https://arxiv.org/abs/2509.04345

### Recursos Adicionales (Reales + Sintéticos)
Útiles para robustez y testing:

#### FoR: Fake-or-Real Speech Dataset
- Info: https://cisaad.umbc.edu/for-fake-or-real-dataset-for-synthetic-speech-detection/

#### DEEP-VOICE Dataset (Voice Conversion / Deepfake Recognition)
- HuggingFace: https://huggingface.co/datasets/DynamicSuperb/DeepFakeVoiceRecognition_DEEP-VOICE

#### Half-Truth HAD Dataset (Audio parcialmente sintetizado)
- Paper / Info: https://arxiv.org/abs/2104.03617

#### ELAD-SVDSR Dataset (Long recordings + deepfake)
- Info: https://arxiv.org/abs/2510.00218

### Recomendación de combinación
Para máxima robustez del sistema *DetectVoice*, utilizar combinaciones de:

- **Real:** LibriTTS, LibriTTS-R  
- **Sintética:** DSD-Corpus, FoR, DEEP-VOICE  
- **Adversarial / Deepfake:** ASVspoof 2019/2021, AUDETER, HAD  
- **Larga duración:** ELAD-SVDSR  

Estas bases cubren **TTS de baja calidad → alta calidad**, **Voice Conversion**, **deepfakes de última generación**, **audios adversariales**, y **grabaciones reales**.

Respeta las licencias y condiciones de uso de cada dataset. Los datos no se incluyen en el repositorio.

## Uso responsable

DetectVoice es una herramienta **defensiva**: su objetivo es detectar voces sintéticas para proteger a las personas de fraudes, suplantación e ingeniería social. No está permitido usar este código, sus modelos ni los datos asociados para crear deepfakes, suplantar identidades, evadir sistemas biométricos o tratar voces de terceros sin su consentimiento. El generador de juguete de la suite adversarial produce audio de baja fidelidad a propósito y solo sirve para probar discriminadores.

Un resultado de DetectVoice es una estimación estadística, no una prueba forense. Ante una llamada sospechosa, la recomendación sigue siendo cortar y devolver la llamada por un canal oficial.

El tratamiento de voz es tratamiento de datos personales: quien despliegue esta herramienta es responsable de cumplir la normativa aplicable (en Chile, la Ley 19.628 y la Ley 21.719 de protección de datos personales).

## Autor

**Ethan Astorga Contreras** · Santiago, Chile
Desarrollador de sistemas de IA (RAG, agentes, pipelines de datos y visión computacional). Estudiante de Ingeniería en Informática en DuocUC y miembro de la Comisión I+D+i de la Cámara Chilena de Inteligencia Artificial (CCHIA).

¿Ideas, issues o quieres colaborar? Abre un [issue](https://github.com/ethan1213/DetectVoice/issues) o un pull request.

## Licencia

[MIT](LICENSE) © 2025 Ethan Astorga Contreras
