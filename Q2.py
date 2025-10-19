import cv2
import numpy as np
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

canvas = None
draw_color = (0, 0, 255)  
brush_thickness = 5
cap = cv2.VideoCapture(0)
prev_x, prev_y = None, None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  
    if canvas is None:
        canvas = np.zeros_like(frame)  

   
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            h, w, _ = frame.shape
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)
            
            if prev_x is not None and prev_y is not None:
                cv2.line(canvas, (prev_x, prev_y), (cx, cy), draw_color, brush_thickness)

            prev_x, prev_y = cx, cy

            
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None  
    
    frame = cv2.add(frame, canvas)

   
    cv2.imshow("Drawing Tool", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):  
        canvas = np.zeros_like(frame)
    elif key == 27:  
        break

cap.release()
cv2.destroyAllWindows()
