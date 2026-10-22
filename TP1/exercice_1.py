from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# Exercice 1 : Lecture et analyse d'une image

def exercice_1():
    # 1. Lire l'image couleur et afficher sa taille et son type
    img = cv2.imread("rgb.png")
    print("Taille :", img.shape)
    print("Type :", img.dtype)

    # 2. Afficher l'image originale et chaque canal (R, G, B)
    b, g, r = cv2.split(img)
    zeros = np.zeros_like(r)

    # Chaque canal est affiché en couleur : seule sa composante est conservée.
    rouge = np.dstack([r, zeros, zeros])
    vert = np.dstack([zeros, g, zeros])
    bleu = np.dstack([zeros, zeros, b])

    # 3. Lire les deux images couleur
    img_c = cv2.imread("usthbc.jpg")
    img_s = cv2.imread("usthbs.jpg")

    # 4. Convertir les images en niveaux de gris
    gray_c = cv2.cvtColor(img_c, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)

    # 5. Vérifier que l'image en gris est une matrice M x N
    print("usthbc.jpg en gris :", gray_c.shape)
    print("usthbs.jpg en gris :", gray_s.shape)

    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(rouge)
    plt.title("Canal R")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(vert)
    plt.title("Canal G")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(bleu)
    plt.title("Canal B")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(gray_c, cmap="gray", vmin=0, vmax=255)
    plt.title("usthbc.jpg en niveaux de gris")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(gray_s, cmap="gray", vmin=0, vmax=255)
    plt.title("usthbs.jpg en niveaux de gris")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exercice_1.png", dpi=200)
    plt.show()
