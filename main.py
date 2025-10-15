
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical, plot_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import matplotlib.pyplot as plt

# Fase 1: Preparación del Dataset Visual (CIFAR-10)
# Carga y Explora los Datos
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Preprocesamiento para la CNN
# Normaliza los valores de los píxeles
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Convierte las etiquetas a formato one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Fase 2: Arquitectura del "Córtex Visual" (Construcción del Modelo)
model = Sequential()

# Construye el Extractor de Características
# Bloque Convolucional 1
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Bloque Convolucional 2
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Construye el Clasificador
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.summary()

# Visualiza el modelo
plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True)


# Fase 3: Entrenamiento y Evaluación
# Compila el Modelo
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Entrena el Modelo
history = model.fit(x_train, y_train, epochs=10, validation_split=0.1)

# Visualiza el Aprendizaje
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Precisión de Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión de Validación')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()
plt.title('Precisión a lo largo de las Épocas')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Pérdida de Entrenamiento')
plt.plot(history.history['val_loss'], label='Pérdida de Validación')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()
plt.title('Pérdida a lo largo de las Épocas')
plt.savefig("training_history.png")


# Evalúa el Rendimiento Final
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f'\nPrecisión en el conjunto de prueba: {test_acc}')
