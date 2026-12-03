import glob
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def lucas(img1_gris, img2_gris, taille=8, pas=4):
  """Fonction Lucas-Kanade utilisable pour une paire d'images ou dans la vidéo (exo2)."""
  I1 = img1_gris.astype(np.float64)
  I2 = img2_gris.astype(np.float64)

  Ix = cv2.Sobel(I1, cv2.CV_64F, 1, 0, ksize=3)
  Iy = cv2.Sobel(I1, cv2.CV_64F, 0, 1, ksize=3)
  It = I2 - I1

  m = taille // 2
  hauteur, largeur = I1.shape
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
  # 1. Lire les deux images (cherche d'abord image1/image2, sinon prend les deux premières images trouvées)
  if os.path.exists("image1.png") and os.path.exists("image2.png"):
    img1 = cv2.imread("image1.png")
    img2 = cv2.imread("image2.png")
  else:
    fichiers = sorted(glob.glob("*.png") + glob.glob("*.jpg"))
    if len(fichiers) >= 2:
      img1 = cv2.imread(fichiers[0])
      img2 = cv2.imread(fichiers[1])
    else:
      img1 = None
      img2 = None

  if img1 is None or img2 is None:
    raise FileNotFoundError("Verifier les noms des images dans le repertoire.")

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

      # Gradients dans la fenetre locale
      fx = Ix[y - m : y + m + 1, x - m : x + m + 1].flatten()
      fy = Iy[y - m : y + m + 1, x - m : x + m + 1].flatten()
      ft = It[y - m : y + m + 1, x - m : x + m + 1].flatten()

      # A [u v]T = b
      # 4. Construire les matrices A et b
      A = np.array(
          [[np.sum(fx**2), np.sum(fx * fy)], [np.sum(fx * fy), np.sum(fy**2)]]
      )
      b = np.array([-np.sum(fx * ft), -np.sum(fy * ft)])

      if abs(np.linalg.det(A)) < 1e-6:
        continue

      # calculer u et v par la méthode des moindres carrés
      u, v = np.linalg.solve(A, b)

      # Norme du deplacement en pixels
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

  plt.title(f"Vecteurs de mouvement - Lucas-Kanade ({len(X)} vecteurs valides)")
  plt.xlim(0, largeur)
  plt.ylim(hauteur, 0)
  plt.tight_layout()
  plt.show()