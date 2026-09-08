"""Demo de investigación CPU: no clasifica voces reales ni mide precisión forense."""
import json
from pathlib import Path
import torch
from src.models.cnn.detector import CNNDetector
from src.attacks import FGSM, PGD

torch.manual_seed(42)
torch.set_num_threads(1)
model = CNNDetector().eval()
x = torch.rand(2, 32, 32)
with torch.no_grad():
    labels = model(x).argmax(1)
results = {}
for name, attack in [("FGSM", FGSM(model, epsilon=0.03)), ("PGD", PGD(model, epsilon=0.03, num_iter=3))]:
    adv, metrics = attack.generate(x, labels)
    maximum = (adv-x).abs().max().item()
    assert adv.shape == x.shape and torch.isfinite(adv).all()
    assert maximum <= 0.03001
    results[name] = {"maximum_linf": maximum, "l2_mean": metrics["l2_norm"]}
report = {"status": "MVP de investigación", "seed": 42, "device": "cpu", "samples": 2, "data": "Tensores sintéticos; no son voces", "model": "CNNDetector con pesos aleatorios; sin entrenamiento", "claim": "Verifica ejecución y límites de perturbación; no precisión en deepfakes", "results": results}
output = Path(__file__).resolve().parents[1] / "artifacts"
output.mkdir(exist_ok=True)
(output / "research-demo.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
