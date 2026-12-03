import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

# Répertoire où se trouve le script actuel
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def lucas(img1_gris, img2_gris, taille=8, pas=4):
  hauteur, largeur = img1_gris.shape
  m = taille // 2

  Ix = cv2.Sobel(img1_gris.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3)
  Iy = cv2.Sobel(img1_gris.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3)
  It = img2_gris.astype(np.float64) - img1_gris.astype(np.float64)

  X, Y, U, V = [], [], [], []

  for y in range(m, hauteur - m, pas):
    for x in range(m, largeur - m, pas):
      fx = Ix[y - m : y + m + 1, x - m : x + m + 1].flatten()
      fy = Iy[y - m : y + m + 1, x - m : x + m + 1].flatten()
      ft = It[y - m : y + m + 1, x - m : x + m + 1].flatten()

      A = np.array(
          [[np.sum(fx**2), np.sum(fx * fy)], [np.sum(fx * fy), np.sum(fy**2)]]
      )
      b = np.array([-np.sum(fx * ft), -np.sum(fy * ft)])

      if abs(np.linalg.det(A)) < 1e-6:
        continue

      u, v = np.linalg.solve(A, b)
      d = np.sqrt(u**2 + v**2)

      if d < 1 or d > 30:
        continue

      X.append(x)
      Y.append(y)
      U.append(u)
      V.append(v)

  return X, Y, U, V


if __name__ == "__main__":
  # 1. Lire les deux images avec le chemin absolu dynamique
  img1_path = os.path.join(SCRIPT_DIR, "image1.bmp")
  img2_path = os.path.join(SCRIPT_DIR, "image2.bmp")

  img1 = cv2.imread(img1_path)
  img2 = cv2.imread(img2_path)

  if img1 is None or img2 is None:
    raise FileNotFoundError(
        f"Impossible de trouver :\n  - {img1_path}\n  - {img2_path}"
    )

  if img1.shape != img2.shape:
    raise ValueError("Les deux images doivent avoir la meme taille.")

  # Conversion en niveaux de gris et en float
  IG1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
  IG2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)

  # 2. Calcul des gradients
  Ix = cv2.Sobel(IG1, cv2.CV_64F, 1, 0, ksize=3)
  Iy = cv2.Sobel(IG1, cv2.CV_64F, 0, 1, ksize=3)
  It = IG2 - IG1

  # 3. Parametres
  taille = 8
  m = taille // 2
  pas = 4

  X = []
  Y = []
  U = []
  V = []
  hauteur, largeur = IG1.shape

  # Lucas-Kanade
  for y in range(m, hauteur - m, pas):
    for x in range(m, largeur - m, pas):
      fx = Ix[y - m : y + m + 1, x - m : x + m + 1].flatten()
      fy = Iy[y - m : y + m + 1, x - m : x + m + 1].flatten()
      ft = It[y - m : y + m + 1, x - m : x + m + 1].flatten()

      # A [u v]T = b
      A = np.array(
          [[np.sum(fx**2), np.sum(fx * fy)], [np.sum(fx * fy), np.sum(fy**2)]]
      )
      b = np.array([-np.sum(fx * ft), -np.sum(fy * ft)])

      if abs(np.linalg.det(A)) < 1e-6:
        continue

      u, v = np.linalg.solve(A, b)

      d = np.sqrt(u**2 + v**2)
      if d < 1 or d > 30:
        continue

      X.append(x)
      Y.append(y)
      U.append(u)
      V.append(v)

  # Affichage
  img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
  plt.imshow(img2_rgb)

  plt.quiver(
      X,
      Y,
      U,
      V,
      color="red",
      angles="xy",
      scale_units="xy",
      scale=1,
  )

  plt.title(f"Vecteurs de mouvement - Lucas-Kanade ({len(X)} vecteurs)")
  plt.xlim(0, largeur)
  plt.ylim(hauteur, 0)
  plt.tight_layout()
  plt.show()