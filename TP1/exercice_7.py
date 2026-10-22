from pathlib import Path

import cv2
import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 7 : Égalisation d'histogramme

def exercice_7():
    img = cv2.imread("usthbs.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_equalized = cv2.equalizeHist(img)

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_equalized = cv2.calcHist([img_equalized], [0], None, [256], [0, 256])

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(img_equalized, cmap="gray", vmin=0, vmax=255)
    plt.title("Image égalisée")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_equalized)
    plt.title("Histogramme égalisé")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_7.png", dpi=200)
    plt.show()
