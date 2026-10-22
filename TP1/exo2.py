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

# Exercice 2 : Échantillonnage / réduction de résolution

def exercice_2():
    img = cv2.imread(str(BASE_DIR / "usthbc.jpg"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("Image usthbc.jpg introuvable")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scales = [0.5, 0.25, 0.125]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Originale")
    axes[0].axis("off")

    for ax, scale in zip(axes[1:], scales):
        resized = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ax.imshow(resized, cmap="gray")
        ax.set_title(f"Échantillonnage {scale}")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_2.png", dpi=200)
    plt.close(fig)