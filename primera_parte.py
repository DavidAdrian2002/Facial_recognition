import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import matplotlib.pyplot as plt

# Directorios
DIR_KNOWNS = 'knowns'
DIR_UNKNOWNS = 'unknowns'
DIR_RESULTS = 'results'

# Cargar modelo de detección facial de MediaPipe
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.7)

# Función para cargar imagen
def load_image(dir_path, name):
    img_path = f'{dir_path}/{name}'
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"No se pudo cargar la imagen: {img_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Función para detectar rostros
def detect_faces(image):
    img_height, img_width, _ = image.shape
    results = face_detector.process(image)

    bboxes = []
    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x_min = int(bboxC.xmin * img_width)
            y_min = int(bboxC.ymin * img_height)
            width = int(bboxC.width * img_width)
            height = int(bboxC.height * img_height)

            x_max = x_min + width
            y_max = y_min + height
            bboxes.append([x_min, x_max, y_min, y_max])

    return bboxes

# Función para dibujar bounding boxes
def draw_box(image, boxes, color=(0, 255, 0), line_width=6):
    for box in boxes:
        cv2.rectangle(image, (box[0], box[2]), (box[1], box[3]), color, line_width)
    return image

# Nombre de la imagen a analizar
name = 'unknowns/20230720_144111.jpg'  # Asegúrate de que el archivo existe en DIR_UNKNOWNS

# Cargar y procesar la imagen
image = load_image(DIR_UNKNOWNS, name)
bboxes = detect_faces(image)
image_with_boxes = draw_box(image.copy(), bboxes)

# Mostrar resultado
plt.figure(figsize=(10, 10))
plt.imshow(image_with_boxes)
plt.axis("off")
plt.show()
