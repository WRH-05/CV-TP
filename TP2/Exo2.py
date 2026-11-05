import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Créer le dossier de sortie
os.makedirs("tp2/outputs", exist_ok=True)

# 1. Lecture et conversion en niveaux de gris
image_path = "tp2/usthb.jpg" if os.path.exists("tp2/usthb.jpg") else "usthb.jpg"
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image '{image_path}' non trouvée.")

Gimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Masques de dérivées de l'exercice 1
hx = np.array([[-1, 0, 1]], dtype=np.float32)
hy = np.array([[-1], [0], [1]], dtype=np.float32)

# Définition des filtres de lissage
H_moyen = np.ones((3, 3), dtype=np.float32) / 9.0

H_gauss = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32) / 16.0

filtres = [
    ("Filtre Moyen", H_moyen, "tp2/outputs/exo2_moyen.png"),
    ("Filtre Gaussien", H_gauss, "tp2/outputs/exo2_gaussien.png")
]

for nom_filtre, H, output_filename in filtres:
    # Étape A : Lissage préalable de l'image
    img_lisse = cv2.filter2D(Gimg, -1, H)

    # Étape B : Calcul du gradient sur l'image lissée
    Gx = cv2.filter2D(img_lisse, cv2.CV_32F, hx)
    Gy = cv2.filter2D(img_lisse, cv2.CV_32F, hy)

    # Étape C : Norme du gradient
    G = np.sqrt(Gx**2 + Gy**2)
    G_uint8 = np.uint8(np.clip(G, 0, 255))

    # Étape D : Seuillage binaire s1=80 et s2=160
    _, Ib1 = cv2.threshold(G_uint8, 80, 255, cv2.THRESH_BINARY)
    _, Ib2 = cv2.threshold(G_uint8, 160, 255, cv2.THRESH_BINARY)

    # Étape E : Affichage (grille 2x3)
    plt.figure(figsize=(14, 8))

    plt.subplot(2, 3, 1)
    plt.imshow(img_lisse, cmap='gray')
    plt.title(f"Image lissée ({nom_filtre})")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(Gx, cmap='gray')
    plt.title("Dérivée horizontale Gx")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(Gy, cmap='gray')
    plt.title("Dérivée verticale Gy")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(G_uint8, cmap='gray')
    plt.title("Norme du gradient G")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(Ib1, cmap='gray')
    plt.title("Seuillage s1=80")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(Ib2, cmap='gray')
    plt.title("Seuillage s2=160")
    plt.axis("off")

    plt.suptitle(f"Exercice 2 : {nom_filtre} + Gradient", fontsize=15)
    plt.tight_layout()
    plt.savefig(output_filename, bbox_inches='tight')
    plt.show()

print("Exercice 2 terminé. Images sauvegardées dans tp2/outputs/")