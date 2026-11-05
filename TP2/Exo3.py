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

# 2. Définition des masques de Roberts (2x2)
hx = np.array([
    [1,  0],
    [0, -1]
], dtype=np.float32)

hy = np.array([
    [ 0, 1],
    [-1, 0]
], dtype=np.float32)

# 3. Convolution avec les filtres de Roberts
Gx = cv2.filter2D(Gimg, cv2.CV_32F, hx)
Gy = cv2.filter2D(Gimg, cv2.CV_32F, hy)

# 4. Calcul de la norme du gradient : G = sqrt(Gx^2 + Gy^2)
G = np.sqrt(Gx**2 + Gy**2)
G_uint8 = np.uint8(np.clip(G, 0, 255))

# 5. Seuillage binaire pour s1 = 80 et s2 = 160
_, Ib1 = cv2.threshold(G_uint8, 80, 255, cv2.THRESH_BINARY)
_, Ib2 = cv2.threshold(G_uint8, 160, 255, cv2.THRESH_BINARY)

# 6. Affichage des résultats en grille 2x3
plt.figure(figsize=(14, 8))

plt.subplot(2, 3, 1)
plt.imshow(Gimg, cmap='gray')
plt.title("Image origine (Gris)")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(Gx, cmap='gray')
plt.title("Dérivée diagonale Gx (Roberts)")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(Gy, cmap='gray')
plt.title("Dérivée diagonale Gy (Roberts)")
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

plt.suptitle("Exercice 3 : Opérateur de Roberts (2x2)", fontsize=15)
plt.tight_layout()

# Sauvegarde
plt.savefig("tp2/outputs/exo3_roberts.png", bbox_inches='tight')
plt.show()

print("Exercice 3 terminé. Résultat sauvegardé dans tp2/outputs/exo3_roberts.png")