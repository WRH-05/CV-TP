import os
from pathlib import Path

from exercice_1 import exercice_1
from exercice_2 import exercice_2
from exercice_3 import exercice_3
from exercice_5 import exercice_5
from exercice_7 import exercice_7
from exercice_9 import exercice_9
from exercice_10 import exercice_10
from exercice_11 import exercice_11


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    exercice_1()
    exercice_2()
    exercice_3()
    exercice_5()
    exercice_7()
    exercice_9()
    exercice_10()
    exercice_11()
