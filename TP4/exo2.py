import os
import cv2
from exo1 import lucas
import numpy as np

# Répertoires
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Crée automatiquement le dossier output

video_path = os.path.join(SCRIPT_DIR, "traffic.avi")
output_video_path = os.path.join(OUTPUT_DIR, "traffic_output.avi")

# 1. Ouvrir la vidéo source
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  print(f"Erreur : impossible d'ouvrir la vidéo : {video_path}")
  exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or np.isnan(fps):
  fps = 15.0
print("FPS =", fps)

delai_ms = int(1000 / fps)

# Dimensions pour l'enregistreur vidéo
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 2. Initialiser le VideoWriter pour sauvegarder la vidéo de sortie
fourcc = cv2.VideoWriter_fourcc(*"XVID")
out = cv2.VideoWriter(output_video_path, fourcc, fps, (largeur, hauteur))

cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video", 800, 600)

image_precedente = None
en_pause = False
frame_count = 0

while True:
  if not en_pause:
    ret, image = cap.read()

    if not ret:
      print("Fin de la vidéo.")
      break

    frame_count += 1
    image_grise = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image_precedente is not None:
      x, y, u, v = lucas(image_precedente, image_grise, taille=6, pas=6)

      for i in range(len(x)):
        debut = (int(x[i]), int(y[i]))
        fin = (int(x[i] + u[i] * 1.5), int(y[i] + v[i] * 1.5))
        cv2.arrowedLine(image, debut, fin, (0, 0, 255), 1, tipLength=0.2)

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

      # Sauvegarder une trame d'exemple pour le rapport (vers l'image 10)
      if frame_count == 10:
        sample_path = os.path.join(OUTPUT_DIR, "sample_frame_exo2.png")
        cv2.imwrite(sample_path, image)
        print(f"[OK] Trame échantillon enregistrée sous : {sample_path}")

    # Écriture dans le fichier vidéo de sortie
    out.write(image)

    cv2.imshow("Video", image)
    image_precedente = image_grise.copy()

  touche = cv2.waitKey(0 if en_pause else delai_ms) & 0xFF

  if touche == ord("q"):
    break
  elif touche == 32:  # Espace pour pause/lecture
    en_pause = not en_pause

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"[OK] Vidéo finale enregistrée avec succès sous : {output_video_path}")