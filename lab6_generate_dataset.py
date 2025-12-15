import os
import cv2
import numpy as np
import random

IMG_SIZE = 64
COUNT = 500

def make_dirs():
    os.makedirs("dataset/circle", exist_ok=True)
    os.makedirs("dataset/square", exist_ok=True)
    os.makedirs("dataset/triangle", exist_ok=True)

def gen_circle(path):
    img = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    r = random.randint(15, 25)
    cv2.circle(img, (32, 32), r, (255,), -1)
    cv2.imwrite(path, img)

def gen_square(path):
    img = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    s = random.randint(20, 30)
    x1 = 32 - s//2
    x2 = 32 + s//2
    cv2.rectangle(img, (x1, x1), (x2, x2), (255,), -1)
    cv2.imwrite(path, img)

def gen_triangle(path):
    img = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    scale = random.uniform(0.8, 1.2)
    x = random.randint(-5, 5)
    y = random.randint(-5, 5)
    pts = np.array([
        [32, 10],
        [10, 54],
        [54, 54]
    ], dtype=np.float32)
    pts = pts * scale
    pts[:, 0] += x
    pts[:, 1] += y
    pts = np.clip(pts, 0, IMG_SIZE - 1).astype(np.int32)
    cv2.fillPoly(img, [pts], (255,))
    cv2.imwrite(path, img)


make_dirs()

for i in range(COUNT):
    gen_circle(f"dataset/circle/img_{i}.png")
    gen_square(f"dataset/square/img_{i}.png")
    gen_triangle(f"dataset/triangle/img_{i}.png")

print("Датасет создан!")
