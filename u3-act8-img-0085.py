
# ==========================================
# ALUMNO: Ricardo Antonio Lopez Calderon
# NC: 0085
# ==========================================

import cv2
import numpy as np
import math

print("Ricardo Antonio Lopez Calderon")
print("NC: 0085")

# ==========================================
# 1. CARGA DE IMAGEN
# ==========================================

img = cv2.imread('golfista.jpg')

if img is None:
    print("Error: No se pudo cargar golfista.jpg")
    exit()

print("Dimensiones de la imagen:", img.shape)

cv2.imshow("Imagen original", img)

# ==========================================
# 2. CANALES DE COLOR
# ==========================================

azul = img[:, :, 0]
verde = img[:, :, 1]
rojo = img[:, :, 2]

cv2.imshow("Canal azul", azul)
cv2.imshow("Canal verde", verde)
cv2.imshow("Canal rojo", rojo)

# ==========================================
# 3. VERSION EN ESCALA DE GRISES
# ==========================================

gris = cv2.imread(
    'golfista.jpg',
    cv2.IMREAD_GRAYSCALE
)

cv2.imshow("Escala de grises", gris)

# ==========================================
# 4. DETECCION DE ROSTROS Y OJOS
# ==========================================

cara_cascada = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

ojos_cascada = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_eye.xml'
)

# Detectar caras
caras_detectadas = cara_cascada.detectMultiScale(
    gris,
    scaleFactor=1.1,
    minNeighbors=5
)

print("Caras detectadas:", len(caras_detectadas))

# Crear copia para dibujar los rectangulos
img_deteccion = img.copy()

# ==========================================
# 5. DIBUJAR RECTANGULOS EN LOS ROSTROS
# ==========================================

for (x, y, w, h) in caras_detectadas:

    cv2.rectangle(
        img_deteccion,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        1
    )

    # ======================================
    # 6. DETECCION DE OJOS
    # ======================================

    rostro_gris = gris[y:y+h, x:x+w]

    ojos = ojos_cascada.detectMultiScale(
        rostro_gris,
        scaleFactor=1.1,
        minNeighbors=5
    )

    centros_ojos = []

    for (ex, ey, ew, eh) in ojos:

        cv2.rectangle(
            img_deteccion,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            1
        )

        centro = (
            x + ex + ew // 2,
            y + ey + eh // 2
        )

        centros_ojos.append(centro)

    # ======================================
    # 7. ENDEREZAR IMAGEN
    # ======================================

    if len(centros_ojos) >= 2:

        ojo1 = centros_ojos[0]
        ojo2 = centros_ojos[1]

        dx = ojo2[0] - ojo1[0]
        dy = ojo2[1] - ojo1[1]

        angulo = math.degrees(
            math.atan2(dy, dx)
        )

        filas, columnas = img.shape[:2]

        M = cv2.getRotationMatrix2D(
            (columnas / 2, filas / 2),
            angulo,
            1
        )

        img_rotada = cv2.warpAffine(
            img,
            M,
            (columnas, filas)
        )

        cv2.imshow("Imagen enderezada", img_rotada)

    else:
        img_rotada = img.copy()
        print("No se encontraron dos ojos.")

    # ======================================
    # 8. RECORTE DE LA CARA
    # ======================================

    p = 20

    y1 = max(0, y - p)
    y2 = min(img_rotada.shape[0], y + h + p)

    x1 = max(0, x - p)
    x2 = min(img_rotada.shape[1], x + w + p)

    rostro_recortado = img_rotada[y1:y2, x1:x2]

    cv2.imshow("Cara recortada", rostro_recortado)

    cv2.imwrite("crop.jpg", rostro_recortado)

# Mostrar rostros y ojos detectados
cv2.imshow("Rostros detectados", img_deteccion)

# ==========================================
# 9. REDIMENSIONAMIENTO DE IMAGEN
# ==========================================

img_redimensionada = cv2.resize(
    img,
    (300, 300),
    interpolation=cv2.INTER_LINEAR
)

cv2.imshow(
    "Imagen redimensionada",
    img_redimensionada
)

# ==========================================
# 10. NORMALIZACION
# ==========================================

norm_img = np.zeros(
    (300, 300),
    dtype=np.uint8
)

norm_img = cv2.normalize(
    gris,
    norm_img,
    0,
    255,
    cv2.NORM_MINMAX
)

cv2.imshow("Imagen normalizada", norm_img)

# ==========================================
# 11. GUARDAR RESULTADOS
# ==========================================

cv2.imwrite("escala_grises.jpg", gris)

cv2.imwrite(
    "imagen_redimensionada.jpg",
    img_redimensionada
)

cv2.imwrite(
    "imagen_normalizada.jpg",
    norm_img
)

cv2.imwrite(
    "rostros_detectados.jpg",
    img_deteccion
)

print("Procesamiento terminado correctamente.")
print("Imagenes guardadas correctamente.")

# ==========================================
# 12. CERRAR VENTANAS
# ==========================================

cv2.waitKey(0)
cv2.destroyAllWindows()

# ==========================================
# FIN DEL PROGRAMA
# ALUMNO: Ricardo Antonio Lopez Calderon
# NC: 0085
# ==========================================

print("------------------------------------------")
print("Ricardo Antonio Lopez Calderon")
print("NC: 0085")
print("FIN DEL PROGRAMA")
print("------------------------------------------")
