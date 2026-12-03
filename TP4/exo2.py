
import cv2
import numpy as np
from exo2 import lucas

# 1 Ouvrir la vidéo
cap = "TP4/traffic.avi"

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la vidéo")
    exit()

# Récupérer la fréquence de la vidéo (FPS) .
fps = cap.get(cv2.CAP_PROP_FPS)
print("FPS =", fps)

numero_image = 0
image_precedente = None       
cv2.namedWindow("Video", cv2.WINDOW_NORMAL)

cv2.setWindowProperty(
    "Video",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


while True:

    # Lire l'image 
    ret, image = cap.read() 

    if not ret:
        break

   

    # Convertir en niveaux de gris
    image_grise = .........
   
   
    # Comparer deux images successives
    if image_precedente is not None:

        # image_precedente : image n -1
        # image_grise      : image n
        
        x, y, u, v = lucas(image_precedente, image_grise, 6, 6 )
        for i in range(len(x)):
            debut = (x[i], y[i])
            fin = (int(x[i] + u[i]), int(y[i] + v[i]))
            cv2.arrowedLine(image, debut, fin, (0, 0, 255), 1,
                            tipLength=0.1)
            
        pass
    cv2.imshow("Video", image) 
    
    # Sauvegarder l'image actuelle 
    image_precedente = ..............

    # Appuyer sur une touche pour passer à l'image suivante
    touche = cv2.waitKey(0)

    if touche == ord('q'):
        break

# Libérer les ressources
cap.release()
cv2.destroyAllWindows()
