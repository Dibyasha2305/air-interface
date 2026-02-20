import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

mode = "HOME"
canvas = None
prev_point = None

# ===== PAINT COLORS =====
colors = [
    (200, 50, 0),
    (0, 180, 0),
    (0, 0, 200),
    (0, 200, 200),
    (200, 0, 200),
    (0, 0, 0)
]
selected_color = colors[0]
palette_positions = []

# ===== KEYBOARD =====
typed_text = ""
key_boxes = []
hover_key = None
hover_start_time = 0


# ======================
# FINGER STATE
# ======================
def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def count_fingers(lm):
    index = finger_up(lm, 8, 6)
    middle = finger_up(lm, 12, 10)
    ring = finger_up(lm, 16, 14)
    pinky = finger_up(lm, 20, 18)
    return sum([index, middle, ring, pinky]), index, middle, ring, pinky


# ======================
# UI PANEL
# ======================
def draw_ui_panel(frame, mode):
    overlay = frame.copy()
    h, w, _ = frame.shape

    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    alpha = 0.6
    frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    if mode == "HOME":
        cv2.putText(frame, "HOME", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, "1 Finger = Keyboard", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "3 Fingers = Paint", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    elif mode == "PAINT":
        cv2.putText(frame, "PAINT MODE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        cv2.putText(frame, "2 Fingers = Back", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Palm = Clear", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    elif mode == "KEYBOARD":
        cv2.putText(frame, "KEYBOARD MODE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "2 Fingers = Back", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Palm = Clear Text", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# ======================
# PALETTE
# ======================
def draw_palette(frame):
    global palette_positions
    palette_positions = []

    x_start = 50
    y = 60
    radius = 20
    spacing = 70

    for col in colors:
        cx = x_start
        cy = y

        cv2.circle(frame, (cx, cy), radius, col, -1)

        if col == selected_color:
            cv2.circle(frame, (cx, cy), radius + 4, (255, 255, 255), 3)
        else:
            cv2.circle(frame, (cx, cy), radius + 2, (180, 180, 180), 2)

        palette_positions.append((cx, cy, radius, col))
        x_start += spacing


def check_color_selection(ix, iy):
    global selected_color
    for (cx, cy, r, col) in palette_positions:
        if np.sqrt((ix - cx) ** 2 + (iy - cy) ** 2) < r:
            selected_color = col


# ======================
# KEYBOARD
# ======================
def draw_keyboard(frame):
    global key_boxes
    key_boxes = []

    key_w = 50
    key_h = 50
    gap = 8

    rows = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"]

    start_y = 200
    center_x = frame.shape[1] // 2

    for r, row in enumerate(rows):
        row_width = len(row) * (key_w + gap) - gap
        start_x = center_x - row_width // 2
        y = start_y + r * (key_h + gap)

        x = start_x
        for char in row:
            cv2.rectangle(frame, (x, y), (x + key_w, y + key_h), (200, 200, 200), 2)
            cv2.putText(frame, char, (x + 15, y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            key_boxes.append((x, y, key_w, key_h, char))
            x += key_w + gap

    # SPACE
    space_w = key_w * 5
    space_x = center_x - space_w // 2
    space_y = start_y + 3 * (key_h + gap)

    cv2.rectangle(frame, (space_x, space_y),
                  (space_x + space_w, space_y + key_h), (200, 200, 200), 2)
    cv2.putText(frame, "SPACE", (space_x + 40, space_y + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    key_boxes.append((space_x, space_y, space_w, key_h, "SPACE"))


def detect_key(ix, iy):
    for (x, y, w, h, key) in key_boxes:
        if x < ix < x + w and y < iy < y + h:
            return key
    return None


# ======================
# MAIN LOOP
# ======================
with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = hands.process(rgb)
        rgb.flags.writeable = True

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark
            ix = int(lm[8].x * w)
            iy = int(lm[8].y * h)

            finger_count, index_up, middle_up, ring_up, pinky_up = count_fingers(lm)

            # MODE SWITCH
            if mode == "HOME":
                if finger_count == 1:
                    mode = "KEYBOARD"
                elif finger_count == 3:
                    mode = "PAINT"
                prev_point = None
            else:
                if finger_count == 2:
                    mode = "HOME"
                    prev_point = None

            # PAINT MODE
            if mode == "PAINT":
                draw_palette(frame)
                cv2.circle(frame, (ix, iy), 8, (0, 255, 0), -1)

                if index_up and middle_up and ring_up and pinky_up:
                    canvas = np.zeros_like(frame)
                    prev_point = None
                elif iy < 120:
                    check_color_selection(ix, iy)
                    prev_point = None
                else:
                    if index_up and not middle_up:
                        if prev_point is None:
                            prev_point = (ix, iy)
                        cv2.line(canvas, prev_point, (ix, iy), selected_color, 5)
                        prev_point = (ix, iy)
                    else:
                        prev_point = None

            # KEYBOARD MODE
            if mode == "KEYBOARD":
                draw_keyboard(frame)
                cv2.circle(frame, (ix, iy), 8, (0, 255, 0), -1)

                key = detect_key(ix, iy)

                if key is not None:
                    if hover_key != key:
                        hover_key = key
                        hover_start_time = time.time()
                    else:
                        if time.time() - hover_start_time > 0.6:
                            typed_text += " " if key == "SPACE" else key
                            hover_key = None
                else:
                    hover_key = None

                if index_up and middle_up and ring_up and pinky_up:
                    typed_text = ""

                cv2.rectangle(frame, (80, 120), (900, 170), (255, 255, 255), 2)
                cv2.putText(frame, typed_text[-40:], (90, 155),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        combined = cv2.add(frame, canvas)

        # draw menu panel LAST
        draw_ui_panel(combined, mode)

        cv2.imshow("Air Interface", combined)

        if cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()