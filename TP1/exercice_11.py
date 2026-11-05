from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 11 : Transformation logarithmique

def exercice_11():
    img = cv2.imread("usthbs.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img_f = img.astype(np.float64)
    c = 255 / np.log(1 + np.max(img_f))
    log_img = c * np.log(1 + img_f)
    log_img = np.array(log_img, dtype="uint8")

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_log = cv2.calcHist([log_img], [0], None, [256], [0, 256])

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(log_img, cmap="gray", vmin=0, vmax=255)
    plt.title("Transformation logarithmique")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_log)
    plt.title("Histogramme après transformation")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_11.png", dpi=200)
    plt.show()


exercice_11()