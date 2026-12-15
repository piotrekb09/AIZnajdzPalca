import cv2
import mediapipe as mp
import time
import urllib.request

from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path("hand_landmarker.task")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

CAMERA_INDEX = 0
MAX_HANDS = 2


WHITE = (255, 255, 255)
GREEN = (0, 255, 100)
BLUE = (255, 150, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
DARK = (25, 25, 25)


def download_model():

    if MODEL_PATH.exists():
        print("[OK] Model MediaPipe znaleziony.")
        return

    print("[INFO] Pobieranie modelu AI...")

    try:
        urllib.request.urlretrieve(
            MODEL_URL,
            MODEL_PATH
        )

        print("[OK] Model pobrany.")

    except Exception as error:
        raise RuntimeError(
            f"Nie udalo sie pobrac modelu: {error}"
        )

def count_fingers(landmarks, handedness):

    fingers = {}

    fingers["Index"] = (
        landmarks[8].y < landmarks[6].y
    )

    fingers["Middle"] = (
        landmarks[12].y < landmarks[10].y
    )

    fingers["Ring"] = (
        landmarks[16].y < landmarks[14].y
    )

    fingers["Pinky"] = (
        landmarks[20].y < landmarks[18].y
    )

    if handedness == "Right":

        fingers["Thumb"] = (
            landmarks[4].x < landmarks[3].x
        )

    elif handedness == "Left":

        fingers["Thumb"] = (
            landmarks[4].x > landmarks[3].x
        )

    else:
        fingers["Thumb"] = False

    total = sum(fingers.values())

    return total, fingers

def recognize_gesture(count, fingers):

    if count == 0:
        return "ZACISNIETA PIESC"

    if count == 5:
        return "OTWARTA DLOŃ"

    if (
        fingers["Index"]
        and fingers["Middle"]
        and not fingers["Ring"]
        and not fingers["Pinky"]
    ):
        return "GEST V"

    if (
        fingers["Thumb"]
        and not fingers["Index"]
        and not fingers["Middle"]
        and not fingers["Ring"]
        and not fingers["Pinky"]
    ):
        return "KCIUK W GORE"

    if (
        fingers["Index"]
        and not fingers["Middle"]
        and not fingers["Ring"]
        and not fingers["Pinky"]
    ):
        return "WSKAZYWANIE"

    if count == 4:
        return "CZTERY PALCE"

    if count == 3:
        return "TRZY PALCE"

    if count == 2:
        return "DWA PALCE"

    if count == 1:
        return "JEDEN PALEC"

    return "NIEZNANY GEST"

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand(frame, landmarks):

    height, width, _ = frame.shape
    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            5,
            GREEN,
            -1
        )

    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            BLUE,
            2
        )

    return points

previous_positions = {}


def detect_movement(hand_id, landmarks):

    x = landmarks[9].x
    y = landmarks[9].y

    if hand_id not in previous_positions:

        previous_positions[hand_id] = (x, y)

        return "BRAK RUCHU"

    old_x, old_y = previous_positions[hand_id]

    dx = x - old_x
    dy = y - old_y

    previous_positions[hand_id] = (x, y)

    threshold = 0.018

    if abs(dx) < threshold and abs(dy) < threshold:
        return "STABILNA"

    if abs(dx) > abs(dy):

        if dx > 0:
            return "RUCH W PRAWO"

        return "RUCH W LEWO"

    if dy > 0:
        return "RUCH W DOL"

    return "RUCH W GORE"

gesture_history = deque(maxlen=8)

last_history = {}


def add_history(hand_id, gesture):

    if last_history.get(hand_id) != gesture:

        gesture_history.appendleft(
            f"{hand_id}: {gesture}"
        )

        last_history[hand_id] = gesture

def create_detector():

    options = vision.HandLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_hands=MAX_HANDS,

        min_hand_detection_confidence=0.55,

        min_hand_presence_confidence=0.55,

        min_tracking_confidence=0.55
    )

    return vision.HandLandmarker.create_from_options(
        options
    )

def main():

    download_model()

    detector = create_detector()

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        print("[ERROR] Nie mozna uruchomic kamery.")

        detector.close()

        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    previous_time = time.perf_counter()

    frame_timestamp = 0

    print("\n===================================")
    print("      AI HAND RECOGNITION SYSTEM")
    print("===================================")
    print("Q - Zamknij program")
    print("ESC - Zamknij program")
    print("===================================\n")

    try:

        while True:

            success, frame = camera.read()

            if not success:

                print("[ERROR] Brak obrazu z kamery.")

                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            frame_timestamp = max(
                frame_timestamp + 1,
                int(time.perf_counter() * 1000)
            )

            results = detector.detect_for_video(
                mp_image,
                frame_timestamp
            )

            current_hands = set()
            total_fingers = 0

            if results.hand_landmarks:

                for index, landmarks in enumerate(
                    results.hand_landmarks
                ):

                    handedness = "Unknown"
                    confidence = 0.0

                    if (
                        results.handedness
                        and len(results.handedness) > index
                        and results.handedness[index]
                    ):

                        category = results.handedness[index][0]

                        handedness = category.category_name

                        confidence = category.score

                    if handedness == "Right":
                        hand_id = "PRAWA DLON"

                    elif handedness == "Left":
                        hand_id = "LEWA DLON"

                    else:
                        hand_id = f"DLON {index + 1}"

                    current_hands.add(hand_id)

                    points = draw_hand(
                        frame,
                        landmarks
                    )

                    finger_count, fingers = count_fingers(
                        landmarks,
                        handedness
                    )

                    total_fingers += finger_count

                    gesture = recognize_gesture(
                        finger_count,
                        fingers
                    )

                    movement = detect_movement(
                        hand_id,
                        landmarks
                    )

                    add_history(
                        hand_id,
                        gesture
                    )

                    x = points[0][0]
                    y = max(30, points[0][1] - 25)

                    cv2.putText(
                        frame,
                        f"{hand_id}: {finger_count}/5",
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        GREEN,
                        2
                    )

                    cv2.putText(
                        frame,
                        gesture,
                        (x, y + 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        YELLOW,
                        2
                    )

                    cv2.putText(
                        frame,
                        f"PEWNOSC: {confidence:.0%}",
                        (x, y + 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        WHITE,
                        1
                    )

                    cv2.putText(
                        frame,
                        movement,
                        (x, y + 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        BLUE,
                        1
                    )

            for old_id in list(previous_positions):

                if old_id not in current_hands:

                    previous_positions.pop(
                        old_id,
                        None
                    )

            for old_id in list(last_history):

                if old_id not in current_hands:

                    last_history.pop(
                        old_id,
                        None
                    )

            current_time = time.perf_counter()

            delta = current_time - previous_time

            fps = 1 / delta if delta > 0 else 0

            previous_time = current_time

            cv2.rectangle(
                frame,
                (10, 10),
                (390, 175),
                DARK,
                -1
            )

            cv2.putText(
                frame,
                "AI HAND RECOGNITION",
                (25, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                GREEN,
                2
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (25, 77),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                WHITE,
                1
            )

            cv2.putText(
                frame,
                f"LICZBA DLONI: {len(current_hands)}",
                (25, 107),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                WHITE,
                1
            )

            cv2.putText(
                frame,
                f"LACZNIE PALCOW: {total_fingers}",
                (25, 137),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                YELLOW,
                1
            )

            cv2.putText(
                frame,
                "Q / ESC - WYJSCIE",
                (25, 162),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                WHITE,
                1
            )

            y_position = 220

            cv2.putText(
                frame,
                "HISTORIA GESTOW:",
                (20, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                GREEN,
                1
            )

            for item in list(gesture_history)[:6]:

                y_position += 25

                cv2.putText(
                    frame,
                    item,
                    (20, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    WHITE,
                    1
                )

            cv2.imshow(
                "AI Hand Recognition System",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:

                break

    finally:

        camera.release()

        detector.close()

        cv2.destroyAllWindows()

        print("[INFO] Program zostal zamkniety.")


if __name__ == "__main__":

    main()