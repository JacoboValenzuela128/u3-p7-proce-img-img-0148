# Arath Valenzuela
import os
import numpy as np
from skimage import io, color, util

DIR_ACTUAL = os.path.dirname(os.path.abspath(__file__))
DIR_PROYECTO = os.path.dirname(DIR_ACTUAL)
DIR_RESULTADOS = os.path.join(DIR_PROYECTO, 'resultados-img-0148')

os.makedirs(DIR_RESULTADOS, exist_ok=True)

def cargar_imagen_gris(nombre_archivo):
    """Carga una imagen desde la raíz del proyecto y la convierte a escala de grises float."""
    ruta = os.path.join(DIR_PROYECTO, nombre_archivo)
    if not os.path.exists(ruta):
        ruta = nombre_archivo

    img = io.imread(ruta)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = color.rgb2gray(img)
    return util.img_as_float(img)

def calcular_fft(imagen_espacial):
    """Calcula la FFT centrada y su espectro logarítmico."""
    fft_img = np.fft.fft2(imagen_espacial)
    fft_centrada = np.fft.fftshift(fft_img)
    espectro = np.log1p(np.abs(fft_centrada))
    return fft_centrada, espectro

def aplicar_filtro_frecuencia(fft_centrada, kernel, shape):
    """Transforma el kernel a frecuencia (con zero-padding), filtra y regresa al espacio."""
    fft_kernel = np.fft.fftshift(np.fft.fft2(kernel, s=shape))
    fft_filtrada = fft_centrada * fft_kernel
    espectro_filtrado = np.log1p(np.abs(fft_filtrada))
    
    imagen_filtrada = np.fft.ifft2(np.fft.ifftshift(fft_filtrada)).real
    return imagen_filtrada, espectro_filtrado

def obtener_kernels_sobel():
    """Devuelve las matrices clásicas Sobel X y Sobel Y."""
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=float)
    
    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]], dtype=float)
    return sobel_x, sobel_y

def guardar_figura(fig, nombre_salida):
    """Guarda la figura dentro de la carpeta resultados-img-0148."""
    ruta_guardado = os.path.join(DIR_RESULTADOS, nombre_salida)
    fig.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
    print(f"Guardado correctamente en: {ruta_guardado}")

print("Arath Valenzuela NC:0148")