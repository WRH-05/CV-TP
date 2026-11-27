import argparse
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Comparaison de deux implementations de Harris.")
    parser.add_argument("--display", action="store_true", help="Afficher le résultat dans une fenêtre OpenCV.")
    args = parser.parse_args()

    image_path = BASE_DIR / "5.jpg"
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Impossible de charger l'image : {image_path}")

    image_float = np.float32(image)

    # Implementation manuelle.
    Ix = cv2.Sobel(image_float, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image_float, cv2.CV_32F, 0, 1, ksize=3)
    Sxx = cv2.GaussianBlur(Ix ** 2, (3, 3), 1)
    Syy = cv2.GaussianBlur(Iy ** 2, (3, 3), 1)
    Sxy = cv2.GaussianBlur(Ix * Iy, (3, 3), 1)
    R_manuel = (Sxx * Syy - Sxy ** 2) - 0.04 * ((Sxx + Syy) ** 2)

    seuil_manuel = 0.01 * R_manuel.max()
    result_manuel = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result_manuel[R_manuel > seuil_manuel] = [0, 0, 255]

    # Implementation OpenCV.
    R_opencv = cv2.cornerHarris(image_float, 2, 3, 0.04)
    seuil_opencv = 0.01 * R_opencv.max()
    result_opencv = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result_opencv[R_opencv > seuil_opencv] = [0, 0, 255]

    print(f"Nombre de pixels détectés (Manuel) : {np.sum(R_manuel > seuil_manuel)}")
    print(f"Nombre de pixels détectés (OpenCV) : {np.sum(R_opencv > seuil_opencv)}")

    comparaison = np.hstack((result_manuel, result_opencv))
    output_path = BASE_DIR / "part3_comparaison.png"
    if not cv2.imwrite(str(output_path), comparaison):
        raise OSError(f"Impossible d'enregistrer le résultat : {output_path}")
    print(f"Résultat enregistré dans : {output_path}")

    if args.display:
        cv2.imshow("Gauche: Harris Manuel | Droite: cv2.cornerHarris()", comparaison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
