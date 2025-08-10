import cv2
import face_recognition
import os
import numpy as np

# Cargar imágenes de la carpeta "knowns"
path = "knowns"
known_face_encodings = []
known_face_names = []

for filename in os.listdir(path):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image_path = os.path.join(path, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        
        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(filename)[0])  # Guarda el nombre del archivo sin la extensión

# Capturar video desde la cámara
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al capturar el fotograma")
        break

    # Convertir a RGB (face_recognition usa RGB en lugar de BGR)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detectar rostros y calcular sus codificaciones
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        # Comparar con las caras conocidas
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        best_match_index = np.argmin(face_distances)  # Encuentra la mejor coincidencia

        if matches[best_match_index]:  # Si hay una coincidencia
            name = known_face_names[best_match_index]
            text = f"¡Reconocido! {name}"
            color = (0, 255, 0)  # Verde
        else:
            text = "No reconocido"
            color = (0, 0, 255)  # Rojo
        
        # Dibujar rectángulo y mostrar el nombre
        top, right, bottom, left = face_location
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, text, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Mostrar el video con detección
    cv2.imshow("Reconocimiento Facial", frame)

    # Salir con ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
