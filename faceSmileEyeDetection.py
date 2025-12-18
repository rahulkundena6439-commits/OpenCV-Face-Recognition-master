'''
Haar Cascade Face, Smile and Eye detection with OpenCV  

Developed by Marcelo Rovai - MJRoBot.org @ 22Feb2018 
'''
import numpy as np
import cv2
import os

# Auto-corrected cascade paths
base = os.path.dirname(os.path.abspath(__file__))
face_xml = os.path.join(base, "Cascades", "haarcascade_frontalface_default.xml")
eye_xml = os.path.join(base, "Cascades", "haarcascade_eye.xml")
smile_xml = os.path.join(base, "Cascades", "haarcascade_smile.xml")

# Load cascades
faceCascade = cv2.CascadeClassifier(face_xml)
eyeCascade = cv2.CascadeClassifier(eye_xml)
smileCascade = cv2.CascadeClassifier(smile_xml)

print("Face loaded:", faceCascade.empty())
print("Eye loaded:", eyeCascade.empty())
print("Smile loaded:", smileCascade.empty())

# TEST camera index (try 0 first)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera 0 failed. Trying Camera 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ Camera 1 failed. Trying Camera 2...")
    cap = cv2.VideoCapture(2)

if not cap.isOpened():
    print("❌ No camera found.")
    exit()

cap.set(3, 640)
cap.set(4, 480)

while True:
    ret, img = cap.read()
    if not ret:
        print("❌ Cannot read camera frame.")
        break

    img = cv2.flip(img, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]

        eyes = eyeCascade.detectMultiScale(roi_gray, 1.2, 10)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)

        smiles = smileCascade.detectMultiScale(roi_gray, 1.5, 15)
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(0,255,255),2)

    cv2.imshow("Face+Eye+Smile Detection", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
