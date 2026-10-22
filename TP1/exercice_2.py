from pathlib import Path

import cv2
import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 2 : Échantillonnage (réduction de résolution)

def exercice_2():
    img = cv2.imread("usthbc.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    for i, facteur in enumerate([0.5, 0.25, 0.125], start=2):
        img_small = cv2.resize(img, None, fx=facteur, fy=facteur)
        print(f"Facteur {facteur} : {img_small.shape}")

        plt.subplot(1, 4, i)
        plt.imshow(img_small, cmap="gray", vmin=0, vmax=255)
        plt.title(f"Résolution {facteur}")
        plt.axis("off")

    # Comparaison : plus la résolution diminue, plus les détails fins disparaissent.
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_2.png", dpi=200)
    plt.show()
