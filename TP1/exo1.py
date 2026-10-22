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


# Exercice 1 : Lecture et analyse d'une image couleur

def exercice_1():
    img = cv2.imread(str(BASE_DIR / "rgb.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("Image rgb.png introuvable dans le dossier TP1 VA")

    print("Exercice 1")
    print(f"Taille : {img.shape[0]} x {img.shape[1]} x {img.shape[2]}")
    print(f"Type : {img.dtype}")

    b, g, r = cv2.split(img)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes[0, 0].imshow(rgb_img)
    axes[0, 0].set_title("Image originale")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(r, cmap="Reds")
    axes[0, 1].set_title("Canal R")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(g, cmap="Greens")
    axes[0, 2].set_title("Canal G")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(b, cmap="Blues")
    axes[1, 0].set_title("Canal B")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(rgb_img[:, :, 0], cmap="gray")
    axes[1, 1].set_title("Composante Rouge (R)")
    axes[1, 1].axis("off")

    axes[1, 2].remove()
    fig.tight_layout()
    fig.savefig(BASE_DIR / "exercice_1.png", dpi=200)
    plt.close(fig)