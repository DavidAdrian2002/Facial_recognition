import cv2
import mediapipe as mp
import face_recognition
import os
import numpy as np

# --- CARGAR CARAS CONOCIDAS ---
path = "knowns"
known_face_encodings = []
known_face_names = []
known_face_images = {}

for filename in os.listdir(path):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image_path = os.path.join(path, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            name = os.path.splitext(filename)[0]
            known_face_names.append(name)

            img_cv = cv2.imread(image_path)
            img_cv = cv2.resize(img_cv, (100, 100))
            known_face_images[name] = img_cv

# --- INICIALIZACIÓN DE VIDEO Y MEDIAPIPE ---
cap = cv2.VideoCapture(0)
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error al capturar el fotograma")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(frame_rgb)

        recognized_face = None

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)

                # Recorte del rostro detectado
                face_crop = frame_rgb[max(y1,0):max(y2,0), max(x1,0):max(x2,0)]

                # Intentar extraer encoding si el rostro fue bien recortado
                face_encoding = None
                try:
                    encoding_list = face_recognition.face_encodings(face_crop)
                    if len(encoding_list) > 0:
                        face_encoding = encoding_list[0]
                except:
                    continue

                if face_encoding is not None:
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                    if len(face_distances) > 0:
                        best_match_index = np.argmin(face_distances)

                        if matches[best_match_index]:
                            name = known_face_names[best_match_index]
                            color = (0, 255, 0)
                            text = f"¡Reconocido! {name}"
                            recognized_face = known_face_images.get(name, None)
                        else:
                            color = (0, 0, 255)
                            text = "No reconocido"
                    else:
                        color = (0, 0, 255)
                        text = "No reconocido"
                else:
                    color = (0, 0, 255)
                    text = "No se pudo codificar"

                # Dibujar rectángulo y nombre
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if recognized_face is not None:
            frame[10:110, 10:110] = recognized_face

        cv2.imshow("Reconocimiento Facial (Mediapipe + FR)", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
