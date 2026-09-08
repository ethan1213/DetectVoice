# DetectVoice · MVP de investigación

La demo mínima ejecuta el CNNDetector del repositorio y perturbaciones FGSM/PGD en CPU. Usa dos tensores sintéticos y pesos aleatorios: demuestra ejecución y límites de perturbación, no detección fiable de deepfakes.

## Reproducir

Python 3.10–3.12, entorno virtual limpio:

```bash
python -m pip install -r requirements-mvp.txt
python -m pytest detectvoice_adversarial/tests/test_attacks.py -q
python detectvoice_adversarial/demo_mvp.py
```

Salida: `artifacts/research-demo.json` con semilla, alcance y métricas. La demo comprueba formas, valores finitos y perturbación máxima. La suite verifica también C&W por lote y cruce de una frontera lineal conocida con DeepFool. Se corrigieron el archivo con codificación inválida, la pérdida no escalar de C&W y el gradiente/dirección de DeepFool.

## Presentar en 90 segundos

Explicar la hipótesis de robustez, mostrar comando y resultado, abrir las regresiones de frontera conocida y cerrar con la limitación de datos/pesos. Los comandos de entrenamiento del repositorio siguen disponibles como trabajo ampliado; no son parte de esta demo mínima validada.

## Siguiente experimento

Obtener un corpus autorizado con licencia, congelar particiones por hablante y origen, entrenar una baseline, evaluar EER y ROC-AUC sobre conjunto retenido y repetir bajo perturbación. Publicar errores e intervalos, no solo el mejor resultado. Hasta entonces no presentar cifras de precisión real ni uso forense validado.
