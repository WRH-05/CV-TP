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

# Exercice 7 : Égalisation d'histogramme

def exercice_7():
    img = cv2.imread(str(BASE_DIR / "usthbc.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Image usthbc.jpg introuvable")

    equalized = cv2.equalizeHist(img)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Image originale")
    axes[0, 0].axis("off")
    display_histogram(img, "Histogramme original", axes[1, 0])

    axes[0, 1].imshow(equalized, cmap="gray")
    axes[0, 1].set_title("Image égalisée")
    axes[0, 1].axis("off")
    display_histogram(equalized, "Histogramme égalisé", axes[1, 1])

    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_7.png", dpi=200)
    plt.close(fig)