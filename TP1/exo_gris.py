from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def normalize_histogram(img_gray: np.ndarray):
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    return hist


def display_histogram(img: np.ndarray, title: str, ax):
    hist = normalize_histogram(img)
    ax.plot(hist, color="black")
    ax.set_title(title)
    ax.set_xlim(0, 256)
    ax.set_xlabel("Niveau de gris")
    ax.set_ylabel("Nombre de pixels")

# Exercice 1 : Analyse de la matrice en niveaux de gris (à partir de deux images)

def exercice_gris():
    img_b = cv2.imread(str(BASE_DIR / "usthbc.jpg"), cv2.IMREAD_GRAYSCALE)
    img_s = cv2.imread(str(BASE_DIR / "usthbs.jpg"), cv2.IMREAD_GRAYSCALE)

    for name, img in [("usthbc.jpg", img_b), ("usthbs.jpg", img_s)]:
        print(f"{name}: forme = {img.shape}, type = {img.dtype}, min = {img.min()}, max = {img.max()}")