from pathlib import Path

import cv2
import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 3 : Quantification

def exercice_3():
    img = cv2.imread("usthbc.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img_4 = (img // 16) * 16      # 4 bits
    img_2 = (img // 64) * 64      # 2 bits
    img_1 = (img // 128) * 128    # 1 bit

    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("8 bits")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(img_4, cmap="gray", vmin=0, vmax=255)
    plt.title("4 bits")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(img_2, cmap="gray", vmin=0, vmax=255)
    plt.title("2 bits")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(img_1, cmap="gray", vmin=0, vmax=255)
    plt.title("1 bit")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_3.png", dpi=200)
    plt.show()
