'''
Haar Cascade Face and Smile detection with OpenCV  

Developed by Marcelo Rovai - MJRoBot.org @ 22Feb2018 
'''
'''
Haar Cascade Face and Smile detection with OpenCV  
'''
'''
Smile detection + Auto-play Spotify Happy/Sad songs
'''

import numpy as np
import cv2
import os
import time

# Automatic path for cascades
base_path = os.path.dirname(os.path.abspath(__file__))
face_path = os.path.join(base_path, "Cascades", "haarcascade_frontalface_default.xml")
smile_path = os.path.join(base_path, "Cascades", "haarcascade_smile.xml")

faceCascade = cv2.CascadeClassifier(face_path)
smileCascade = cv2.CascadeClassifier(smile_path)

print("Face loaded:", faceCascade.empty())
print("Smile loaded:", smileCascade.empty())

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Spotify URIs (auto-play)
happy_uri = "spotify:playlist:37i9dQZF1DXdPec7aLTmlC"
sad_uri   = "spotify:playlist:37i9dQZF1DX7qK8ma5wgG1"

last_mood = None

while True:
    ret, img = cap.read()
    img = cv2.flip(img, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray, 1.3, 5)

    mood = "No Face"

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]

        smile = smileCascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.3,
            minNeighbors=12,
            minSize=(25, 25),
        )

        if len(smile) > 0:
            mood = "Happy 😀"

            if last_mood != "happy":
                print("😊 Auto-playing HAPPY Spotify playlist…")
                os.startfile(happy_uri)
                last_mood = "happy"

        else:
            mood = "Sad 😐"

            if last_mood != "sad":
                print("😢 Auto-playing SAD Spotify playlist…")
                os.startfile(sad_uri)
                last_mood = "sad"

    cv2.putText(img, f"Mood: {mood}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Mood Detection + Auto Music", img)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
