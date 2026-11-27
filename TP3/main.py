import os
import sys
import subprocess

# Dossier où se trouve main.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PARTS = {
    "1": ("Partie 2 : Implémentation manuelle de Harris", "part2.py"),
    "2": ("Partie 3 : Comparaison avec cv2.cornerHarris()", "part3.py"),
    "3": ("Partie 4 : Tracking (Harris + Lucas-Kanade)", "part4.py"),
}


def run_script(script_name):
    script_path = os.path.join(BASE_DIR, script_name)

    if not os.path.exists(script_path):
        print(f"\n[Erreur] Fichier introuvable : {script_path}")
        return

    print(f"\n--- Exécution de {script_name} ---")
    try:
        subprocess.run([sys.executable, script_path], cwd=BASE_DIR, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[Erreur] {script_name} s'est arrêté avec le code {e.returncode}.")
    except KeyboardInterrupt:
        print(f"\n[Info] Exécution de {script_name} interrompue.")


def main():
    while True:
        print("\n==========================================")
        print("   TP 3 : Détection et Suivi de Harris")
        print("==========================================")
        for key, (title, _) in PARTS.items():
            print(f"  {key}. {title}")
        print("  4. Tout exécuter (Parties 2, 3 et 4)")
        print("  0. Quitter")
        print("==========================================")

        choice = input("Votre choix : ").strip()

        if choice in PARTS:
            _, script = PARTS[choice]
            run_script(script)
        elif choice == "4":
            for key in ("1", "2", "3"):
                _, script = PARTS[key]
                run_script(script)
        elif choice == "0":
            print("Au revoir !")
            break
        else:
            print("Choix invalide. Veuillez entrer 0, 1, 2, 3 ou 4.")


if __name__ == "__main__":
    main()
    