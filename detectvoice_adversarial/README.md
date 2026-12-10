# DetectVoice · Adversarial Suite

Módulo de robustez adversarial de DetectVoice: ataques sobre el detector, entrenamiento adversarial, evaluación de robustez y exportación de modelos (PyTorch, TorchScript, ONNX).

Todo se importa desde la raíz del repo como `detectvoice_adversarial.src...`. Tests: `pytest detectvoice_adversarial/tests`.

## 📊 Adversarial Attacks

### Implemented Attacks

1. **FGSM** (Fast Gradient Sign Method)
   - Fast single-step attack
   - Epsilon parameter controls perturbation magnitude

2. **PGD** (Projected Gradient Descent)
   - Iterative version of FGSM
   - Stronger and more effective

3. **C&W** (Carlini & Wagner)
   - Optimization-based attack
   - Minimizes L2 perturbation

4. **DeepFool**
   - Finds minimal perturbation to decision boundary
   - Geometry-based approach

5. **Spectral Perturbations**
   - Audio-specific attacks
   - Time warping, frequency masking

### Example Usage

```python
from detectvoice_adversarial.src.attacks import FGSM, PGD

# FGSM attack
fgsm = FGSM(model=detector, epsilon=0.03)
adv_examples, metrics = fgsm.generate(inputs, labels)

# PGD attack
pgd = PGD(model=detector, epsilon=0.03, alpha=0.01, num_iter=10)
adv_examples, metrics = pgd.generate(inputs, labels)
```

---

## 🛡️ Adversarial Training

Train robust models using adversarial examples:

```python
from detectvoice_adversarial.src.training.adv_train import AdversarialTrainer

trainer = AdversarialTrainer(
    model=model,
    optimizer=optimizer,
    adv_ratio=0.5,  # 50% adversarial examples
    attack_type='pgd',
    attack_params={'epsilon': 0.03, 'alpha': 0.01, 'num_iter': 7}
)

history = trainer.train(train_loader, val_loader, num_epochs=50)
```

---

## 📦 Model Export

Export models to multiple formats:

```python
from detectvoice_adversarial.src.export.export_utils import ModelExporter

exporter = ModelExporter(save_dir='artifacts/models', model_name='CNN_Detector')

# Export to all formats
export_paths = exporter.export_all(
    model=model,
    example_input=example_tensor,
    optimizer=optimizer,
    metrics=metrics
)

# Exports:
# - model.pt (PyTorch checkpoint)
# - model_frozen.pt (Frozen model)
# - model.ts (TorchScript)
# - model.onnx (ONNX)
```

---

## 🎯 Ensemble Detection

Combine multiple models for robust detection:

```python
from detectvoice_adversarial.src.models.ensemble.ensemble import EnsembleDetector

ensemble = EnsembleDetector(
    models=[cnn_detector, rnn_detector, transformer_detector],
    weights=[0.4, 0.3, 0.3],
    voting='soft'
)

# Predict with explanation
result = ensemble.predict_with_explanation(input_audio)
print(result['prediction'])
print(result['confidence'])
print(result['explanation'])
```

---

## 📈 Evaluation and Metrics

Comprehensive robustness evaluation:

- **Clean Accuracy**: Performance on unmodified samples
- **Adversarial Accuracy**: Performance on adversarial examples
- **Robustness Drop**: Difference between clean and adversarial accuracy
- **AUROC, Precision, Recall, F1**
- **Confusion Matrices**
- **ROC Curves**

All metrics are automatically saved to:
- `metrics.json`
- `metrics.csv`
- Visualization plots

---


## ⚠️ Disclaimer de Uso Responsable

Este proyecto, **DetectVoice**, tiene fines **exclusivamente académicos, científicos y de ciberseguridad defensiva**.  
Su objetivo es **detectar voces sintetizadas, deepfakes de audio, ataques adversariales y cualquier forma de audio manipulado**, con el fin de:

- proteger a usuarios frente a fraudes, estafas y suplantación de identidad,  
- fortalecer sistemas de verificación biométrica,  
- apoyar investigaciones de seguridad digital y forense de audio,  
- evaluar robustez de modelos frente a ataques generados por IA.

**NO está permitido** utilizar este proyecto, su código, sus modelos o cualquier dataset asociado para:

- crear deepfakes, audios falsificados o imitaciones de voz,  
- realizar ingeniería social, estafas, suplantación o manipulación,  
- actividades que vulneren privacidad, derechos de autor o integridad de personas u organizaciones,  
- usos con intención de evadir sistemas biométricos reales.

El autor no se responsabiliza por usos indebidos derivados de terceros.  
El usuario final es el único responsable de cumplir las leyes de su país, regulaciones sobre biometría, protección de datos personales, derechos de imagen y normas éticas de investigación.

**Este repositorio debe usarse únicamente con fines legítimos y de investigación responsable.**
