# MELCHIOR

Control del computador mediante gestos de la mano, en tiempo real, con la cámara web.

**Pipeline:** cámara → YOLO pose (21 keypoints de la mano) → ventana de 30 frames → transformer → gesto → macro del sistema.

Proyecto final de Programación 2026-II · Universidad Nacional de Colombia.
La propuesta completa está en [`docs/Propuesta_MELCHIOR.docx`](docs/Propuesta_MELCHIOR.docx).

## Estructura

```
melchior/
├── config.yaml              # cámara, FPS, umbrales, clases, cooldown
├── macros.json              # tabla gesto -> acción (editable sin reentrenar)
├── data/                    # muestras grabadas: data/<gesto>/*.npy  (30, 21, 2)
├── models/                  # pesos (.pt) — no se suben a git
├── notebooks/
│   └── 01_train_yolo_pose.ipynb   # entrenamiento del detector (Colab)
├── scripts/
│   ├── test_camera.py       # paso 2: verificar keypoints en vivo
│   ├── record.py            # paso 3: grabar gestos
│   ├── train.py             # paso 5: entrenar el transformer   (pendiente)
│   └── infer.py             # paso 6: tiempo real + acciones    (pendiente)
├── src/melchior/
│   ├── keypoints.py         # extractor YOLO pose
│   ├── preprocessing.py     # interpolación y normalización de secuencias
│   ├── model.py             # GestureTransformer
│   └── macros.py            # registro y ejecución de acciones
├── tests/
└── docs/
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Hoja de ruta

- [ ] 1. Entrenar YOLO pose en Colab (`notebooks/01_train_yolo_pose.ipynb`) y guardar `models/yolo_hand_pose.pt`
- [ ] 2. Verificar con `python scripts/test_camera.py` (FPS, orden de los 21 puntos)
- [ ] 3. Grabar gestos con `python scripts/record.py --gesto puno` (100+ muestras por clase, incluida `ninguno`)
- [ ] 4. Preprocesamiento (`src/melchior/preprocessing.py`, listo; falta validarlo con datos reales)
- [ ] 5. Entrenar el transformer y un baseline (reglas geométricas o LSTM) para compararlos
- [ ] 6. Tiempo real: ventana deslizante, umbral, cooldown, gesto de armado, modo reposo/activo
- [ ] 7. Aplicación de escritorio (ícono en bandeja, agregar/quitar gestos)
- [ ] 8. Evaluación: latencia, falsos positivos por minuto y prueba con otra persona

## Estado

Estructura inicial. Implementados y sin probar con datos reales: preprocesamiento, modelo, macros, test de cámara y grabación.
