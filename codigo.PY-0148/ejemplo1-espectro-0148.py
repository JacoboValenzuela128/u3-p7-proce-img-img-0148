# Arath Valenzuela
import importlib
import matplotlib.pyplot as plt

ff = importlib.import_module("funciones-frecuencia-0148")

nombre_img = 'serpiente.png'
base = nombre_img.split('.')[0]
img_espacial = ff.cargar_imagen_gris(nombre_img)
_, espectro = ff.calcular_fft(img_espacial)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
fig.suptitle(f'Dominio Espacial vs. Frecuencia (FFT) - {nombre_img}', fontweight='bold')

axes[0].imshow(img_espacial, cmap='gray')
axes[0].set_title('Dominio Espacial (Escala de Grises)')
axes[0].axis('off')

axes[1].imshow(espectro, cmap='inferno')
axes[1].set_title('Espectro de Magnitud FFT\n(Centro = Bajas Frecuencias)')
axes[1].axis('off')

plt.tight_layout()
ff.guardar_figura(fig, f'ej1_espectro_{base}.png')
plt.show()

print("Arath Valenzuela NC:0148")