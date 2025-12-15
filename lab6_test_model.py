import tensorflow as tf
import cv2
import numpy as np

model = tf.keras.models.load_model("shapes_model.h5")
print("Модель загружена.")

file_path = "C:/Users/user/PycharmProjects/LabsMO/dataset/square/img_41.png"

img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (64, 64))
img = img.reshape(1, 64, 64, 1) / 255.0

pred = model.predict(img)[0]
cls = np.argmax(pred)

labels = ["circle", "square", "triangle"]

print("Класс:", labels[cls])
print("Вероятность:", pred[cls])
