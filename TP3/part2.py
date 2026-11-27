import argparse
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parentc
def main():
    parser = argparse.ArgumentParser(description="Detection manuelle des coins de Harris.")
    parser.add_argument("--display", action="store_true", help="Afficher le résultat dans une fenêtre OpenCV.")
    args = parser.parse_args()
    image_path = BASE_DIR / "5.jpg"
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Impossible de charger l'image : {image_path}")

    image_float = np.float32(image)
# 2. Calculer les gradients Ix et Iy
    Ix = cv2.Sobel(image_float, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image_float, cv2.CV_32F, 0, 1, ksize=3)

    Ix2 = Ix ** 2
    Iy2 = Iy ** 2
    Ixy = Ix * Iy

# 4. Appliquer un filtre gaussien sur les composantes de la matrice M
# (Dans le PDF, le filtre gaussien lisse les produits de dérivées avec sigma = 1)
    Sxx = cv2.GaussianBlur(Ix2, (3, 3), 1)
    Syy = cv2.GaussianBlur(Iy2, (3, 3), 1)
    Sxy = cv2.GaussianBlur(Ixy, (3, 3), 1)

# 5. Calculer la réponse de Harris R
    k = 0.04
    det_M = (Sxx * Syy) - (Sxy ** 2)
    trace_M = Sxx + Syy
    R = det_M - k * (trace_M ** 2)

# 6. Détecter les coins (seuillage)
    seuil = 0.01 * R.max()
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result[R > seuil] = [0, 0, 255]
    output_path = BASE_DIR / "part2_harris.png"
    if not cv2.imwrite(str(output_path), result):
        raise OSError(f"Impossible d'enregistrer le résultat : {output_path}")
    print(f"Résultat enregistré dans : {output_path}")

    if args.display:
        cv2.imshow("Partie 2 - Harris Manuel", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()