
import numpy as np
import matplotlib.pyplot as plt


# 1. Lire les deux images

img1 = .....
img2 = .....

if img1 is None or img2 is None:
    raise FileNotFoundError("Verifier les noms des images.")

if img1.shape != img2.shape:
    raise ValueError("Les deux images doivent avoir la meme taille.")

# Conversion en niveaux de gris et en float

IG1 =  ......
IG2 = ...... 


# 2. Calcul des gradients

Ix =....... 
Iy = ........ 
It = ........ 

# 3. Parametres
taille = 8
m = taille // 2
pas = 4

X=[]
Y=[]
U=[]
V=[]
hauteur, largeur = IG1.shape

#  Lucas-Kanade 
for y in range(m, hauteur - m, pas):
    for x in range(m, largeur - m, pas):

        # Gradients dans la fenetre locale
        fx = Ix[y-m:y+m+1, x-m:x+m+1].flatten()
        fy = Iy[y-m:y+m+1, x-m:x+m+1].flatten()
        ft = It[y-m:y+m+1, x-m:x+m+1].flatten()

        # A [u v]T = b
        # 4.	Construire les matrices A et b 
        A =............. 
        b =............ 

        if abs(np.linalg.det(A)) < 1e-6:
            continue
        # calculer u et v par la méthode des moindres carrés    
        u, v = np.linalg.solve(A, b)
        
        # Norme du deplacement en pixels
        d =............  
        if d < 1:
            continue

        X.append(x)
        Y.append(y)
        U.append(v)
        V.append(u)

        

plt.imshow(img2)

plt.quiver(
    X, Y,
    U, V,
    color="red",
    angles="xy",
    scale_units="xy",
    scale=1
)

plt.title("Vecteurs de mouvement - Lucas-Kanade")
plt.xlim(0, largeur)
plt.ylim(hauteur, 0)
plt.tight_layout()
plt.show()
