# Arath Valenzuela
import importlib
import numpy as np
import matplotlib.pyplot as plt

ff = importlib.import_module("funciones-frecuencia-0148")

nombre_img = 'serpiente.png'
base = nombre_img.split('.')[0]
sobel_x, sobel_y = ff.obtener_kernels_sobel()

img_espacial = ff.cargar_imagen_gris(nombre_img)
fft_centrada, _ = ff.calcular_fft(img_espacial)

grad_x, _ = ff.aplicar_filtro_frecuencia(fft_centrada, sobel_x, img_espacial.shape)
grad_y, _ = ff.aplicar_filtro_frecuencia(fft_centrada, sobel_y, img_espacial.shape)

magnitud = np.hypot(grad_x, grad_y)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle(f'Magnitud del Gradiente (Detección Total de Bordes) - {nombre_img}', fontweight='bold')

axes[0].imshow(img_espacial, cmap='gray')
axes[0].set_title('Original')

axes[1].imshow(np.abs(grad_x), cmap='gray')
axes[1].set_title('Gradiente X (|Gx|)')

axes[2].imshow(np.abs(grad_y), cmap='gray')
axes[2].set_title('Gradiente Y (|Gy|)')

axes[3].imshow(magnitud, cmap='gray')
axes[3].set_title('Magnitud Total\n√(Gx² + Gy²)')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
ff.guardar_figura(fig, f'ej4_magnitud_{base}.png')
plt.show()

print("Arath Valenzuela NC:0148")