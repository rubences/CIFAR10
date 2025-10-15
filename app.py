import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

st.set_page_config(layout="wide")

# Título de la aplicación
st.title('Resultados del Entrenamiento de la CNN (CIFAR-10)')

# --- Cargar Recursos ---
# Se asume que estos archivos existen después de correr main.py
model_architecture_img = 'model_plot.png'
training_history_img = 'training_history.png'

# --- Layout de la Aplicación ---

# Columna 1: Arquitectura y Rendimiento
st.header("Visualización del Modelo")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Arquitectura del Modelo")
    st.image(model_architecture_img, caption="Estructura de la Red Neuronal Convolucional")

with col2:
    st.subheader("Rendimiento del Entrenamiento")
    st.image(training_history_img, caption="Precisión y Pérdida durante el Entrenamiento")

# --- Sección de Análisis ---
st.header("Análisis del Modelo")
st.markdown("""
**Pregunta de Análisis 1:** El documento "Áreas de aplicación" muestra un diagrama del procesamiento de visión artificial tradicional (página 9). ¿Qué partes de tu modelo de Keras corresponden a los pasos 1-3 ("Input, Preprocessing, Feature extraction") y qué parte corresponde al paso 4 ("Classifier")? ¿Cómo ha automatizado la CNN el proceso de "Feature extraction"?

**Respuesta:**

*   **Pasos 1-3 (Input, Preprocessing, Feature Extraction):** Corresponden a los bloques convolucionales de la CNN.
    *   El **Input** es la imagen (32x32x3).
    *   El **Preprocessing** (normalización de 0-1) se realiza en el código antes del entrenamiento.
    *   La **Feature Extraction** es realizada automáticamente por las capas `Conv2D` y `MaxPooling2D`. Estas capas aprenden patrones relevantes (bordes, texturas) directamente de los píxeles, eliminando la necesidad de ingeniería de características manual.

*   **Paso 4 (Classifier):** Corresponde a la sección final del modelo tras la capa `Flatten`. Las capas `Dense` actúan como un clasificador que toma las características extraídas y determina la clase de la imagen.

La CNN automatiza la extracción de características al aprender los filtros en las capas convolucionales durante el entrenamiento. En lugar de definir manualmente qué buscar, la red aprende por sí misma la jerarquía de características visuales para la tarea de clasificación.
""")
