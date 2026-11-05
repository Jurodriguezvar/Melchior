"""Paso 5: entrenar el transformer con las muestras de data/ (pendiente de implementar).

Plan:
  1. Cargar data/<clase>/*.npy, aplicar fill_gaps + normalize_sequence.
  2. Dividir por sesión (nombre de archivo) en train/val/test.
  3. Entrenar GestureTransformer (AdamW, lr 1e-3, cross-entropy, early stopping).
  4. Guardar models/transformer_vN.pt y models/labels_vN.json.
  5. Mostrar matriz de confusión por clase.
"""
raise SystemExit("TODO: implementar entrenamiento")
