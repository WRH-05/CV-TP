import glob
import os
import cv2
import numpy as np

# Importation de la fonction implémentée à l'exercice 1
try:
  from exo1 import lucas
except ImportError:

  def lucas(img1_gris, img2_gris, taille=6, pas=6):
    I1 = img1_gris.astype(np.float64)
    I2 = img2_gris.astype(np.float64)
    Ix = cv2.Sobel(I1, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(I1, cv2.CV_64F, 0, 1, ksize=3)
    It = I2 - I1
    m = taille // 2
    hauteur, largeur = I1.shape
    x_pts, y_pts, u_pts, v_pts = [], [], [], []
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
        if 1.0 <= d <= 30.0:
          x_pts.append(x)
          y_pts.append(y)
          u_pts.append(u)
          v_pts.append(v)
    return x_pts, y_pts, u_pts, v_pts


# 1. Ouvrir la vidéo (détecte automatiquement le fichier vidéo dans le dossier)
video_files = (
    glob.glob("*.mp4")
    + glob.glob("*.avi")
    + glob.glob("*.mov")
    + glob.glob("*.mkv")
)
video_path = video_files[0] if len(video_files) > 0 else "video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  print("Erreur : impossible d'ouvrir la vidéo")
  exit()

# Récupérer la fréquence de la vidéo (FPS)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or np.isnan(fps):
  fps = 25.0
print("FPS =", fps)

numero_image = 0
image_precedente = None
cv2.namedWindow("Video", cv2.WINDOW_NORMAL)

cv2.setWindowProperty("Video", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
  # Lire l'image
  ret, image = cap.read()

  if not ret:
    break

  # Convertir en niveaux de gris
  image_grise = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

  # Comparer deux images successives
  if image_precedente is not None:
    # image_precedente : image n - 1
    # image_grise      : image n
    x, y, u, v = lucas(image_precedente, image_grise, 6, 6)

    for i in range(len(x)):
      debut = (int(x[i]), int(y[i]))
      fin = (int(x[i] + u[i]), int(y[i] + v[i]))
      cv2.arrowedLine(image, debut, fin, (0, 0, 255), 1, tipLength=0.1)

    if len(x) > 0:
      dmoy = np.mean(np.sqrt(np.array(u) ** 2 + np.array(v) ** 2))
      vitesse_px_s = dmoy * fps
      cv2.putText(
          image,
          f"Vitesse apparente : {vitesse_px_s:.1f} px/s",
          (30, 40),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.8,
          (0, 255, 0),
          2,
      )

  cv2.imshow("Video", image)

  # Sauvegarder l'image actuelle
  image_precedente = image_grise.copy()

  # Appuyer sur une touche pour passer à l'image suivante (ou 'q' pour quitter)
  touche = cv2.waitKey(0)

  if touche == ord("q"):
    break

# Libérer les ressources
cap.release()
cv2.destroyAllWindows()