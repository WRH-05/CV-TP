from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 10 : Gamma

def exercice_10():
    img = cv2.imread("TP1/usthbc.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gamma = 20
    gamma_corrected = np.array(255 * (img / 255) ** gamma, dtype="uint8")

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_gamma = cv2.calcHist([gamma_corrected], [0], None, [256], [0, 256])

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(gamma_corrected, cmap="gray", vmin=0, vmax=255)
    plt.title("Correction gamma (gamma = 0.5)")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_gamma)
    plt.title("Histogramme après correction gamma")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_10.png", dpi=200)
    plt.show()

exercice_10()