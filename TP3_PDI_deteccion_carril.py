import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Parámetros
CARPETA = os.path.dirname(os.path.abspath(__file__))
VIDEOS = ["ruta_1.mp4", "ruta_2.mp4"]

MOSTRAR_VIDEO = True        # Mostrar el video procesado con cv2.imshow mientras se procesa
MOSTRAR_ETAPAS = True       # Mostrar con matplotlib las etapas del procesamiento (un frame)
FRAME_ETAPAS = 60           # Frame que se usa para ilustrar las etapas

# Funciones auxiliares
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    # Muestra una imagen con matplotlib
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap="gray")
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


def crear_roi(H, W):
    # Devuelve los vértices del polígono ROI y su máscara binaria (cv2.fillPoly)
    vertices = np.array([[
        (int(0.05 * W), H),
        (int(0.45 * W), int(0.62 * H)),
        (int(0.56 * W), int(0.62 * H)),
        (int(0.98 * W), H),
    ]], dtype=np.int32)
    mascara = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mascara, vertices, 255)
    return vertices, mascara


def detectar_bordes(frame_bgr):
    # Gris + blur + Canny.
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, ksize=(5, 5), sigmaX=1.5)
    bordes = cv2.Canny(blur, 50, 150, apertureSize=3)
    return gris, blur, bordes


def detectar_segmentos(bordes_roi):
    # Segmentos de línea mediante Hough probabilístico. Devuelve array (N, 4) o vacío.
    lineas = cv2.HoughLinesP(bordes_roi, rho=1, theta=np.pi / 180, threshold=25, lines=np.array([]), minLineLength=30, maxLineGap=100)
    if lineas is None:
        return np.empty((0, 4), dtype=int)
    return lineas.reshape(-1, 4)


def separar_segmentos(segmentos):
    # Clasifica los segmentos en izquierdos y derechos según el signo de la pendiente.
    # Con el eje y hacia abajo, la línea izquierda del carril tiene pendiente negativa
    # y la derecha positiva.
    izq, der = [], []
    for x1, y1, x2, y2 in segmentos:
        if x2 == x1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if 0.4 <= abs(m) <= 3.0:
            (izq if m < 0 else der).append((x1, y1, x2, y2))
    return np.array(izq, dtype=float).reshape(-1, 4), np.array(der, dtype=float).reshape(-1, 4)


def ajustar_recta(segs):
    # Ajusta x = a*y + b a todos los extremos de los segmentos, ponderando por la longitud
    # de cada segmento. Se parametriza x en función de y para evitar problemas con
    # pendientes grandes. Se hace un segundo ajuste sin los outliers del primero.
    # Devuelve (a, b) o None si no hay segmentos.
    if len(segs) == 0:
        return None
    ys = np.concatenate([segs[:, 1], segs[:, 3]])
    xs = np.concatenate([segs[:, 0], segs[:, 2]])
    largo = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    w = np.concatenate([largo, largo])

    if len(np.unique(ys)) < 2:
        return None
    a, b = np.polyfit(ys, xs, 1, w=w)

    # Segunda pasada sin outliers
    res = np.abs(xs - (a * ys + b))
    ok = res <= 15
    if ok.sum() >= 2 and len(np.unique(ys[ok])) >= 2:
        a, b = np.polyfit(ys[ok], xs[ok], 1, w=w[ok])
    return a, b


def recta_a_puntos(recta, y_bot, y_top):
    # Convierte x = a*y + b en dos puntos (x_bot, y_bot) y (x_top, y_top).
    a, b = recta
    return (int(round(a * y_bot + b)), int(y_bot)), (int(round(a * y_top + b)), int(y_top))


def dibujar_carril(frame_bgr, rectas, y_bot, y_top):
    # Dibuja en azul las rectas izquierda y derecha sobre una copia del frame.
    salida = frame_bgr.copy()
    for recta in rectas:
        if recta is None:
            continue
        p1, p2 = recta_a_puntos(recta, y_bot, y_top)
        cv2.line(salida, p1, p2, (255, 0, 0), 8, cv2.LINE_AA)
    return salida


class DetectorCarril:
    # Aplica el pipeline frame a frame manteniendo el estado para el suavizado temporal.

    def __init__(self, H, W):
        self.H, self.W = H, W
        self.vertices, self.mascara = crear_roi(H, W)
        self.y_bot = H - 1
        self.y_top = int(0.62 * H)
        self.rectas = [None, None]      # [izquierda, derecha], cada una (a, b)
        self.frames_sin_deteccion = [0, 0]
        self.total_frames = 0

    def procesar(self, frame_bgr):
        gris, blur, bordes = detectar_bordes(frame_bgr)
        bordes_roi = cv2.bitwise_and(bordes, self.mascara)
        segmentos = detectar_segmentos(bordes_roi)
        izq, der = separar_segmentos(segmentos)

        nuevas = [ajustar_recta(izq), ajustar_recta(der)]
        for i, nueva in enumerate(nuevas):
            if nueva is None:
                # No se detectó este lado: se conserva la recta del frame anterior
                self.frames_sin_deteccion[i] += 1
            elif self.rectas[i] is None:
                self.rectas[i] = nueva
            else:
                # Suavizado temporal de los coeficientes de la recta
                self.rectas[i] = tuple((1 - 0.2) * np.array(self.rectas[i]) + 0.2 * np.array(nueva))
        self.total_frames += 1

        resultado = dibujar_carril(frame_bgr, self.rectas, self.y_bot, self.y_top)
        etapas = dict(gris=gris, blur=blur, bordes=bordes, bordes_roi=bordes_roi,
                      segmentos=segmentos, izq=izq, der=der, nuevas=nuevas, resultado=resultado)
        return resultado, etapas


def mostrar_etapas(frame_bgr, detector, etapas, nombre_video, nro_frame):
    # Figuras con el resultado de cada etapa relevante del procesamiento.
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # ROI sobre el frame original
    frame_roi = rgb.copy()
    cv2.polylines(frame_roi, detector.vertices, True, (255, 255, 0), 3)

    # Todos los segmentos de Hough
    f_seg = rgb.copy()
    for x1, y1, x2, y2 in etapas["segmentos"]:
        cv2.line(f_seg, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Segmentos clasificados: izquierdos en rojo, derechos en cyan
    f_cls = rgb.copy()
    for x1, y1, x2, y2 in etapas["izq"].astype(int):
        cv2.line(f_cls, (x1, y1), (x2, y2), (255, 0, 0), 3)
    for x1, y1, x2, y2 in etapas["der"].astype(int):
        cv2.line(f_cls, (x1, y1), (x2, y2), (0, 255, 255), 3)

    resultado_rgb = cv2.cvtColor(etapas["resultado"], cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(14, 9))
    ax = plt.subplot(231)
    imshow(rgb, new_fig=False, color_img=True, title="1. Frame original")
    plt.subplot(232, sharex=ax, sharey=ax)
    imshow(etapas["blur"], new_fig=False, title="2. Escala de grises + Gaussiano")
    plt.subplot(233, sharex=ax, sharey=ax)
    imshow(etapas["bordes"], new_fig=False, title="3. Bordes (Canny)")
    plt.subplot(234, sharex=ax, sharey=ax)
    imshow(frame_roi, new_fig=False, color_img=True, title="4. ROI poligonal")
    plt.subplot(235, sharex=ax, sharey=ax)
    imshow(etapas["bordes_roi"], new_fig=False, title="5. Bordes dentro de la ROI")
    plt.subplot(236, sharex=ax, sharey=ax)
    imshow(f_seg, new_fig=False, color_img=True,
           title=f"6. Segmentos Hough ({len(etapas['segmentos'])})")
    plt.suptitle(f"{nombre_video} - frame {nro_frame}: etapas 1 a 6")
    plt.tight_layout()
    plt.show(block=False)

    plt.figure(figsize=(14, 5))
    ax = plt.subplot(121)
    imshow(f_cls, new_fig=False, color_img=True,
           title=f"7. Segmentos por lado (izq: {len(etapas['izq'])} en rojo, der: {len(etapas['der'])} en cyan)")
    plt.subplot(122, sharex=ax, sharey=ax)
    imshow(resultado_rgb, new_fig=False, color_img=True, title="8. Carril detectado")
    plt.suptitle(f"{nombre_video} - frame {nro_frame}: etapas 7 y 8")
    plt.tight_layout()
    plt.show(block=False)


# Procesamiento de un video
def procesar_video(nombre):
    ruta_in = os.path.join(CARPETA, nombre)
    ruta_out = os.path.join(CARPETA, os.path.splitext(nombre)[0] + "_carril.mp4")

    cap = cv2.VideoCapture(ruta_in)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir {ruta_in}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("=" * 70)
    print(f"Video: {nombre}")
    print(f"  Resolución: {width}x{height} | FPS: {fps:.1f} | Frames: {n_frames}")

    out = cv2.VideoWriter(ruta_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    detector = DetectorCarril(height, width)

    nro = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        resultado, etapas = detector.procesar(frame)
        out.write(resultado)    # El frame tiene el mismo tamaño definido al crear out

        if nro == FRAME_ETAPAS:
            print(f"  Frame {nro}: {len(etapas['segmentos'])} segmentos Hough "
                  f"({len(etapas['izq'])} izquierdos, {len(etapas['der'])} derechos)")
            if MOSTRAR_ETAPAS:
                mostrar_etapas(frame, detector, etapas, nombre, nro)

        if MOSTRAR_VIDEO:
            cv2.imshow("Deteccion de carril (q para salir)",
                       cv2.resize(resultado, (width // 2, height // 2)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        nro += 1

    cap.release()
    out.release()

    print(f"  Frames procesados: {nro}")
    for lado, sin in zip(("izquierda", "derecha"), detector.frames_sin_deteccion):
        pct = 100 * sin / max(detector.total_frames, 1)
        print(f"  Línea {lado}: sin detección directa en {sin} frames ({pct:.1f}%), "
              f"se mantuvo la recta del frame anterior")
    print(f"  Video guardado en: {ruta_out}")


# Main
if __name__ == "__main__":
    for video in VIDEOS:
        procesar_video(video)
    cv2.destroyAllWindows()
    if MOSTRAR_ETAPAS:
        plt.show()
