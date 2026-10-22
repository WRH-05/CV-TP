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

# Exercice 9 : Seuillage

def exercice_9():
    img = cv2.imread(str(BASE_DIR / "usthbc.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Image usthbc.jpg introuvable")

    _, thresholded = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(thresholded, cmap="gray")
    axes[1].set_title("Image seuillée (seuil = 127)")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_9.png", dpi=200)
    plt.close(fig)
