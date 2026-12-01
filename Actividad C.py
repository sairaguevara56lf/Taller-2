import numpy as np
from tqdm import tqdm

# 1. Generar 100 matrices aleatorias cuadradas (ej. 100 matrices de 20x20)
rng = np.random.default_rng(42)
n_matrices = 100
size = 20

matrices = rng.normal(loc=0.0, scale=0.1, size=(n_matrices, size, size))

# Guardaremos el resultado acumulado de cada cadena iniciada en la matriz i
resultados_cadenas = []

# 2. Para cada matriz i, multiplicar secuencialmente por las matrices siguientes (j > i)
for i in tqdm(range(n_matrices - 1), desc="Multiplicando cadenas de matrices"):
    acumulado = matrices[i]
    for j in range(i + 1, n_matrices):
        acumulado = np.dot(acumulado, matrices[j])
    resultados_cadenas.append(acumulado)

print(f"Listo: se calcularon {len(resultados_cadenas)} cadenas de multiplicación.")
print("Forma de la primera matriz resultante:", resultados_cadenas[0].shape)