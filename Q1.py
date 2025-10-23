import mediapipe as mp
import cv2
import numpy as np
import uuid
import os

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

with mp_hands.Hands(min_detection_confidence = 0.8, min_tracking_confidence = 0.5) as hands:
    while cap.isOpened():
        ret,frame = cap.read() # ret = return value which is un used

        #BGR to RGB
        image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        #set flags
        image.flags.writeable = False

        result = hands.process(image)

        image.flags.writeable = True

        #RGB to BGR
        image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)

        if result.multi_hand_landmarks:
            for num,hand in enumerate(result.multi_hand_landmarks):
                mp_drawing.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)

        image = cv2.flip(image,1)
        cv2.imshow("HandTracking", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()