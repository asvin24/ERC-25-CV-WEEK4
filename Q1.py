import cv2
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    static_image_mode = False,
    max_num_hands = 2,
    min_detection_confidence = 0.8,
    min_tracking_confidence = 0.6
) as hands:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame")
            break
        frame = cv2.flip(frame,1)
        frame = cv2.resize(frame, (640,480))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )
                h, w, _ = frame.shape
                for idx, lm in enumerate(hand_landmarks.landmark):
                    x_px= int(lm.x*w)
                    y_px = int(lm.y*h)
                    cv2.imshow("Mediapipe Hand Contours", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
cap.release()
cv2.destroyAllWindows()
            
    