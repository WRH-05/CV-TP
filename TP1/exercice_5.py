from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 5 : Étirement d'histogramme (expansion dynamique)

def exercice_5():
    img = cv2.imread("usthbc.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    imin = np.min(img)
    imax = np.max(img)
    img_out = (img.astype(np.float64) - imin) * 255 / (imax - imin)
    img_out = img_out.astype(np.uint8)

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_out = cv2.calcHist([img_out], [0], None, [256], [0, 256])

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(img_out, cmap="gray", vmin=0, vmax=255)
    plt.title("Image après étirement")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_out)
    plt.title("Histogramme après étirement")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_5.png", dpi=200)
    plt.show()

