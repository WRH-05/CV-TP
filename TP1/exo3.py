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

# Exercice 3 : Quantification en niveaux de gris

def exercice_3():
    img = cv2.imread(str(BASE_DIR / "usthbs.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Image usthbs.jpg introuvable")

    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("8 bits")
    axes[0, 0].axis("off")
    display_histogram(img, "Histogramme 8 bits", axes[1, 0])

    for idx, bit_count in enumerate([4, 2, 1], start=1):
        if bit_count == 1:
            q = np.where(img >= 128, 255, 0).astype(np.uint8)
        else:
            step = 256 / (2 ** bit_count)
            q = (img // step) * step
            q = np.clip(q, 0, 255).astype(np.uint8)

        axes[0, idx].imshow(q, cmap="gray")
        axes[0, idx].set_title(f"{bit_count} bits")
        axes[0, idx].axis("off")
        display_histogram(q, f"Histogramme {bit_count} bits", axes[1, idx])

    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_3.png", dpi=200)
    plt.close(fig)