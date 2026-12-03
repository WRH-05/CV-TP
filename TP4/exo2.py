import cv2
from exo1 import lucas  # Appel de la fonction définie dans l'exercice 1
import numpy as np

# 1 Ouvrir la vidéo
cap = cv2.VideoCapture("traffic.avi")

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

    # Calcul et affichage de la vitesse apparente en pixels/seconde
    if len(x) > 0:
      dmoy = np.mean(np.sqrt(np.array(u) ** 2 + np.array(v) ** 2))
      vitesse_px_s = dmoy * fps
      cv2.putText(
          image,
          f"Vitesse : {vitesse_px_s:.1f} px/s",
          (30, 50),
          cv2.FONT_HERSHEY_SIMPLEX,
          1.0,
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