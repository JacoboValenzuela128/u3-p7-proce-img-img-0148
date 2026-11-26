# Arath Valenzuela
import importlib
import numpy as np
import matplotlib.pyplot as plt

ff = importlib.import_module("funciones-frecuencia-0148")

nombre_img = 'serpiente.png'
base = nombre_img.split('.')[0]
sobel_x, _ = ff.obtener_kernels_sobel()

img_espacial = ff.cargar_imagen_gris(nombre_img)
fft_centrada, espectro_orig = ff.calcular_fft(img_espacial)

grad_x, espectro_x = ff.aplicar_filtro_frecuencia(fft_centrada, sobel_x, img_espacial.shape)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(f'Filtro Sobel X en Frecuencia (Bordes Verticales) - {nombre_img}', fontweight='bold')

axes[0].imshow(espectro_orig, cmap='inferno')
axes[0].set_title('1. Espectro Original')

axes[1].imshow(espectro_x, cmap='inferno')
axes[1].set_title('2. Espectro Filtrado (Sobel X)')

axes[2].imshow(np.abs(grad_x), cmap='gray')
axes[2].set_title('3. Resultado Espacial (IFFT)\nBordes Verticales')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
ff.guardar_figura(fig, f'ej2_sobel_x_{base}.png')
plt.show()

print("Arath Valenzuela NC:0148")