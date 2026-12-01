import time
import numpy as np
import matplotlib.image as mpimg

t0 = time.perf_counter()

# Cargar imagen desde data/
img = mpimg.imread("data/cria-leopardo-nieves.png")

# Asegurar 3 canales RGB en escala 0..255 (uint8)
rgb_raw = img[..., :3]
if np.issubdtype(rgb_raw.dtype, np.floating):
    rgb = np.rint(rgb_raw * 255).astype(np.uint8)
else:
    rgb = rgb_raw.astype(np.uint8)

alto, ancho, _ = rgb.shape
pixeles = rgb.reshape(-1, 3)

# Contar frecuencias de cada color RGB único y ordenar de mayor a menor
colores, conteos = np.unique(pixeles, axis=0, return_counts=True)
orden = np.argsort(-conteos)

colores_ordenados = colores[orden]
conteos_ordenados = conteos[orden]

# 1. Color RGB más frecuente
color_mas_frecuente = colores_ordenados[0]
frecuencia_maxima = conteos_ordenados[0]
print(f"Color RGB más frecuente: {tuple(int(x) for x in color_mas_frecuente)} (aparece {frecuencia_maxima} veces)")

# 2. Reemplazar los 10 colores más frecuentes por azul RGB (0, 0, 255)
top_10 = colores_ordenados[:10]
mascara_top10 = np.all(pixeles[:, None, :] == top_10[None, :, :], axis=2).any(axis=1)

pixeles_modificados = pixeles.copy()
pixeles_modificados[mascara_top10] = np.array([0, 0, 255], dtype=np.uint8)
imagen_modificada = pixeles_modificados.reshape(alto, ancho, 3)

# 3. Tiempo de ejecución
tiempo_total = time.perf_counter() - t0
print(f"Tiempo de ejecución: {tiempo_total:.4f} segundos")