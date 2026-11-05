from pathlib import Path
import runpy


def main():
    base_dir = Path(__file__).resolve().parent

    for exercise in ("Exo1.py", "Exo2.py", "Exo3.py", "Exo4.py", "Exo5.py"):
        runpy.run_path(str(base_dir / exercise), run_name="__main__")


if __name__ == "__main__":
    main()