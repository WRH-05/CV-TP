from pathlib import Path

import cv2
import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 9 : Seuillage

def exercice_9():
    img = cv2.imread("TP1/cour2.png")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, img_bin = cv2.threshold(img, 110, 255, cv2.THRESH_BINARY)

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_bin = cv2.calcHist([img_bin], [0], None, [256], [0, 256])

    #plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(img_bin, cmap="gray", vmin=0, vmax=255)
    plt.title("Image seuillée (seuil = 127)")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_bin)
    plt.title("Histogramme après seuillage")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_9.png", dpi=200)
    plt.show()

exercice_9()
