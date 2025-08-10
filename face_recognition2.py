import cv2
import face_recognition
import os
import numpy as np
import threading
import time

# --- CARGA DE CARAS CONOCIDAS ---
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

            # Miniatura de referencia
            img_cv = cv2.imread(image_path)
            img_cv = cv2.resize(img_cv, (100, 100))
            known_face_images[name] = img_cv

# --- INICIALIZACIÓN DE CÁMARA ---
cap = cv2.VideoCapture(0)

frame_process = True
face_locations = []
face_encodings = []
frame = None
recognized_face = None

# --- PROCESAMIENTO EN HILO ---
def process_frame():
    global frame_process, face_locations, face_encodings, frame

    while frame_process:
        if frame is not None:
            # Redimensionar para mejor rendimiento
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)

            face_locations_ = face_recognition.face_locations(small_frame)
            face_encodings_ = face_recognition.face_encodings(small_frame, face_locations_)

            # Reescalar coordenadas
            face_locations = [(int(t / 0.25), int(r / 0.25), int(b / 0.25), int(l / 0.25))
                              for t, r, b, l in face_locations_]
            face_encodings = face_encodings_

            time.sleep(0.1)  # Espera para evitar sobrecarga

thread = threading.Thread(target=process_frame, daemon=True)
thread.start()

# --- BUCLE PRINCIPAL ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al capturar el fotograma")
        break

    recognized_face = None

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)

            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                text = f"¡Reconocido! {name}"
                color = (0, 255, 0)
                recognized_face = known_face_images.get(name, None)
            else:
                text = "No reconocido"
                color = (0, 0, 255)

            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, text, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if recognized_face is not None:
        frame[10:110, 10:110] = recognized_face

    cv2.imshow("Reconocimiento Facial (Optimizado)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        frame_process = False
        break

cap.release()
cv2.destroyAllWindows()

