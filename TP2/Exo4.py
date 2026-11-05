import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("tp2/outputs", exist_ok=True)

image_path = "tp2/usthb.jpg" if os.path.exists("tp2/usthb.jpg") else "usthb.jpg"
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image '{image_path}' non trouvée.")

Gimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

hx = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=np.float32)

hy = np.array([
    [ 1,  1,  1],
    [ 0,  0,  0],
    [-1, -1, -1]
], dtype=np.float32)

Gx = cv2.filter2D(Gimg, cv2.CV_32F, hx)
Gy = cv2.filter2D(Gimg, cv2.CV_32F, hy)

G = np.sqrt(Gx**2 + Gy**2)
G_uint8 = np.uint8(np.clip(G, 0, 255))

_, Ib1 = cv2.threshold(G_uint8, 80, 255, cv2.THRESH_BINARY)
_, Ib2 = cv2.threshold(G_uint8, 160, 255, cv2.THRESH_BINARY)

plt.figure(figsize=(14, 8))

plt.subplot(2, 3, 1)
plt.imshow(Gimg, cmap='gray')
plt.title("Image origine (Gris)")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(Gx, cmap='gray')
plt.title("Dérivée horizontale Gx (Prewitt)")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(Gy, cmap='gray')
plt.title("Dérivée verticale Gy (Prewitt)")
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

plt.suptitle("Exercice 4 : Opérateur de Prewitt (3x3)", fontsize=15)
plt.tight_layout()

# Sauvegarde
plt.savefig("tp2/outputs/exo4_prewitt.png", bbox_inches='tight')
plt.show()

print("Exercice 4 terminé. Résultat sauvegardé dans tp2/outputs/exo4_prewitt.png")