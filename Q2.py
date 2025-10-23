import mediapipe as mp
import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- MediaPipe Setup ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Gesture recognizer setup
options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=1
)
recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)

# --- Variables ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

strokes = []            # List of all strokes (each stroke = list of points)
current_stroke = []     # Points of the active stroke
color = (0, 255, 0)     # Default color

# --- Helper Functions ---
def drawLandMarks(image_rgb, hands):
    image_rgb.flags.writeable = False
    result = hands.process(image_rgb)
    image_rgb.flags.writeable = True
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    return image, result


def addPoints(result, image):
    global current_stroke
    if result.multi_hand_landmarks:
        h, w = image.shape[:2]
        for hand_landmarks in result.multi_hand_landmarks:
            index = hand_landmarks.landmark[8]  # index fingertip
            x_px, y_px = int(index.x * w), int(index.y * h)
            current_stroke.append((x_px, y_px))
            # optional: show fingertip
            cv2.circle(image, (x_px, y_px), 4, color, -1)


def findGesture(image_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    gesture_result = recognizer.recognize(mp_image)
    if len(gesture_result.gestures) > 0:
        return gesture_result.gestures[0][0].category_name
    else:
        return ""


def erasePoints(result, image):
    global strokes
    if result.multi_hand_landmarks:
        h, w = image.shape[:2]
        for hand_landmarks in result.multi_hand_landmarks:
            tip = hand_landmarks.landmark[9]  # index fingertip for eraser
            x_px, y_px = int(tip.x * w), int(tip.y * h)
            radius = 30

            new_strokes = []
            for stroke in strokes:
                filtered = [(x, y) for (x, y) in stroke
                            if (x - x_px) ** 2 + (y - y_px) ** 2 > radius ** 2]
                if len(filtered) > 1:
                    new_strokes.append(filtered)
            strokes = new_strokes

            # Eraser Graphic
            cv2.circle(image, (x_px, y_px), radius, (255, 255, 255), 2)


# --- Main Loop ---
with mp_hands.Hands(min_detection_confidence=0.8,
                    min_tracking_confidence=0.5,
                    max_num_hands=1) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            print("⚠️ Camera read failed.")
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Hand landmarks
        image, result = drawLandMarks(image_rgb, hands)

        # Gesture recognition
        gestureName = findGesture(image_rgb)
        if gestureName != "":
            print(gestureName)

        # --- Gesture logic ---
        if gestureName == "Pointing_Up":
            addPoints(result, image)
        else:
            
            if len(current_stroke) > 0:
                strokes.append(current_stroke.copy())
                current_stroke.clear()

        if gestureName == "Thumb_Up":
            color = (0, 255, 0)
        elif gestureName == "Thumb_Down":
            color = (255, 0, 0)
        elif gestureName == "Victory":   
            strokes.clear()
            current_stroke.clear()
        elif gestureName == "Closed_Fist":
            erasePoints(result, image)

        # --- Draw all strokes ---
        for stroke in strokes:
            for i in range(1, len(stroke)):
                cv2.line(image, stroke[i - 1], stroke[i], color, 4)

        # Draw current stroke
        for i in range(1, len(current_stroke)):
            cv2.line(image, current_stroke[i - 1], current_stroke[i], color, 4)

        # Mirror display
        image = cv2.flip(image, 1)
        cv2.imshow("HandTracking", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
