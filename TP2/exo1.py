import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("tp2/outputs", exist_ok=True)

image_path = "tp2/usthb.jpg" if os.path.exists("tp2/usthb.jpg") else "usthb.jpg"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(f"Impossible de trouver l'image '{image_path}'. Vérifie son emplacement.")

Gimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

hx = np.array([[-1, 0, 1]], dtype=np.float32)       # Horizontal
hy = np.array([[-1], [0], [1]], dtype=np.float32)   # Vertical

Gx = cv2.filter2D(Gimg, cv2.CV_32F, hx)
Gy = cv2.filter2D(Gimg, cv2.CV_32F, hy) 

G = np.sqrt(Gx**2 + Gy**2)

G_uint8 = np.uint8(np.clip(G, 0, 255))

_, Ib1 = cv2.threshold(G_uint8, 80, 255, cv2.THRESH_BINARY)
_, Ib2 = cv2.threshold(G_uint8, 160, 255, cv2.THRESH_BINARY)

plt.figure(figsize=(14, 8))

# Ligne 1
plt.subplot(2, 3, 1)
plt.imshow(Gimg, cmap='gray')
plt.title("Image origine (Gris)")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(Gx, cmap='gray')
plt.title("Dérivée horizontale Gx")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(Gy, cmap='gray')
plt.title("Dérivée verticale Gy")
plt.axis("off")

# Ligne 2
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

plt.tight_layout()

# 8. Sauvegarde dans tp2/outputs/ et affichage
plt.savefig("tp2/outputs/exo1_gradient.png", bbox_inches='tight')
plt.show()