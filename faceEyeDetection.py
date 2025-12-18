import numpy as np
import cv2
import os

base_path = os.path.dirname(os.path.abspath(__file__))
face_path = os.path.join(base_path, "Cascades", "haarcascade_frontalface_default.xml")
eye_path = os.path.join(base_path, "Cascades", "haarcascade_eye.xml")

faceCascade = cv2.CascadeClassifier(face_path)
eyeCascade = cv2.CascadeClassifier(eye_path)

print("Face loaded:", faceCascade.empty())
print("Eye loaded:", eyeCascade.empty())

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

while True:
    ret, img = cap.read()
    img = cv2.flip(img, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]

        eyes = eyeCascade.detectMultiScale(roi_gray, 1.5, 10, minSize=(5, 5))

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

    cv2.imshow('video', img)

    if cv2.waitKey(30) & 0xff == 27:
        break

cap.release()
cv2.destroyAllWindows()
