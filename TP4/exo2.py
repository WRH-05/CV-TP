import os
import cv2
from exo1 import lucas
import numpy as np

# Répertoire du script et chemin de la vidéo
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(SCRIPT_DIR, "traffic.avi")

# 1. Ouvrir la vidéo
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  print(f"Erreur : impossible d'ouvrir la vidéo : {video_path}")
  exit()

# Cadence de la vidéo (FPS)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or np.isnan(fps):
  fps = 15.0
print("FPS =", fps)

# Calcul du délai par trame en millisecondes pour un défilement fluide
delai_ms = int(1000 / fps)

# Création d'une seule fenêtre fixe
cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video", 800, 600)

image_precedente = None
en_pause = False

while True:
  if not en_pause:
    # Lire l'image
    ret, image = cap.read()

    if not ret:
      print("Fin de la vidéo.")
      break

    # Convertir en niveaux de gris
    image_grise = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Comparer avec l'image précédente
    if image_precedente is not None:
      x, y, u, v = lucas(image_precedente, image_grise, taille=6, pas=6)

      # Dessiner les flèches sur l'image courante
      for i in range(len(x)):
        debut = (int(x[i]), int(y[i]))
        fin = (int(x[i] + u[i] * 1.5), int(y[i] + v[i] * 1.5))
        cv2.arrowedLine(image, debut, fin, (0, 0, 255), 1, tipLength=0.2)

      # Afficher la vitesse
      if len(x) > 0:
        dmoy = np.mean(np.sqrt(np.array(u) ** 2 + np.array(v) ** 2))
        vitesse_px_s = dmoy * fps
        cv2.putText(
            image,
            f"Vitesse : {vitesse_px_s:.1f} px/s",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    # Affichage dans l'unique fenêtre
    cv2.imshow("Video", image)

    # Sauvegarder pour l'itération suivante
    image_precedente = image_grise.copy()

  # Gestion des touches clavier :
  # - Touche 'q' : quitter
  # - Touche Espace : mettre en pause / reprendre
  touche = cv2.waitKey(0 if en_pause else delai_ms) & 0xFF

  if touche == ord("q"):
    break
  elif touche == 32:  # Barre d'espace pour pause / lecture
    en_pause = not en_pause

cap.release()
cv2.destroyAllWindows()