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

# Exercice 10 : Correction gamma

def exercice_10():
    img = cv2.imread(str(BASE_DIR / "usthbs.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Image usthbs.jpg introuvable")

    gamma = 0.5
    gamma_corrected = np.array(255 * (img / 255.0) ** gamma, dtype="uint8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(gamma_corrected, cmap="gray")
    axes[1].set_title("Correction gamma (γ = 0.5)")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_10.png", dpi=200)
    plt.close(fig)