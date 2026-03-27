# AlexNet – CIFAR-10 | Taller 2 Visión por Computadora

Implementación de la arquitectura **AlexNet** usando **TensorFlow/Keras**, entrenada sobre el dataset **CIFAR-10**.

---

## 📂 Estructura del Proyecto

```
AlexNet/
├── src/
│   ├── model.py        # Definición de la arquitectura AlexNet
│   ├── train.py        # Entrenamiento con data augmentation y callbacks
│   └── evaluate.py     # Evaluación, métricas y visualizaciones
├── results/
│   ├── metrics.json                  # Métricas globales
│   ├── classification_report.txt     # Reporte por clase
│   ├── training_log.csv              # Log epoch por epoch
│   └── plots/
│       ├── training_history.png      # Curvas accuracy y loss
│       └── confusion_matrix.png      # Matriz de confusión
├── requirements.txt
└── .gitignore
```

---

## 🏗️ Arquitectura

AlexNet fue diseñado originalmente para imágenes de 224×224 (ImageNet). Esta versión está **adaptada para CIFAR-10 (32×32)**, manteniendo la estructura de 5 capas convolucionales + 3 capas densas.

| Capa | Tipo | Configuración |
|------|------|---------------|
| conv1 | Conv2D + BN + MaxPool | 96 filtros, 3×3 |
| conv2 | Conv2D + BN + MaxPool | 256 filtros, 3×3 |
| conv3 | Conv2D | 384 filtros, 3×3 |
| conv4 | Conv2D | 384 filtros, 3×3 |
| conv5 | Conv2D + MaxPool | 256 filtros, 3×3 |
| fc1   | Dense + Dropout(0.5) | 4096 unidades |
| fc2   | Dense + Dropout(0.5) | 4096 unidades |
| output | Dense (Softmax) | 10 clases |

---

## ⚙️ Instalación

```bash
pip install -r requirements.txt
```

---

## 🚀 Uso

**1. Entrenar el modelo:**
```bash
python src/train.py
```

**2. Evaluar y generar métricas:**
```bash
python src/evaluate.py
```

---

## 📊 Resultados

| Métrica | Valor |
|---------|-------|
| Test Accuracy | **83.00%** |
| Test Loss | 0.5076 |
| Weighted Precision | 0.8357 |
| Weighted Recall | 0.8300 |
| Weighted F1-Score | 0.8306 |

### Por clase

| Clase | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| airplane | 0.7881 | 0.9000 | 0.8403 |
| automobile | 0.9102 | 0.9320 | 0.9209 |
| bird | 0.8396 | 0.7170 | 0.7735 |
| cat | 0.6310 | 0.7420 | 0.6820 |
| deer | 0.8076 | 0.8100 | 0.8088 |
| dog | 0.7998 | 0.7150 | 0.7550 |
| frog | 0.8226 | 0.9230 | 0.8699 |
| horse | 0.8952 | 0.8200 | 0.8559 |
| ship | 0.9247 | 0.8840 | 0.9039 |
| truck | 0.9387 | 0.8570 | 0.8960 |

---

## 📦 Dataset

- **CIFAR-10**: 60,000 imágenes de 32×32 en 10 clases
  - 50,000 entrenamiento / 10,000 prueba
  - Clases: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
  - Cargado automáticamente via `keras.datasets.cifar10`

---

## 🧪 Parámetros de Entrenamiento

| Parámetro | Valor |
|-----------|-------|
| Batch Size | 64 |
| Epochs máx. | 30 |
| Optimizer | Adam (lr=0.001) |
| Loss | Categorical Crossentropy |
| Early Stopping | patience=7 |
| Data Augmentation | Flip + Rotation + Shift |
