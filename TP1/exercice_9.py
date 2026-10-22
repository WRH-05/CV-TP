import cv2
import matplotlib.pyplot as plt


# Exercice 9 : Seuillage

def exercice_9():
    img = cv2.imread("rgb.png")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, img_bin = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_bin = cv2.calcHist([img_bin], [0], None, [256], [0, 256])

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(img_bin, cmap="gray", vmin=0, vmax=255)
    plt.title("Image seuillée (seuil = 127)")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.plot(hist)
    plt.title("Histogramme original")

    plt.subplot(2, 2, 4)
    plt.plot(hist_bin)
    plt.title("Histogramme après seuillage")

    plt.show()
