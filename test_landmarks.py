# Keys:  Q quit (prints thresholds and agreement) | P print thresholds
#        M change the CNN's mask mode (otsu / skin / none)

import cv2
import numpy as np

import hand_cricket_game as game
import landmark_recognizer as lr

CAMERA_INDEX = 0
MAIN_WINDOW = "Landmark Test"
TUNING_WINDOW = "Thresholds"
FINGER_NAMES = ["index", "middle", "ring", "pinky"]
MASK_MODES = ["otsu", "skin", "none"]


def nothing(_value):
    pass


def create_tuning_window():
    cv2.namedWindow(TUNING_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TUNING_WINDOW, 460, 120)
    cv2.createTrackbar(
        "Finger ratio x100", TUNING_WINDOW,
        int(round(lr.FINGER_EXTEND_RATIO * 100)), 200, nothing,
    )
    cv2.createTrackbar(
        "Thumb ratio x100", TUNING_WINDOW,
        int(round(lr.THUMB_OUT_RATIO * 100)), 150, nothing,
    )


def apply_tuning():
    lr.FINGER_EXTEND_RATIO = max(
        cv2.getTrackbarPos("Finger ratio x100", TUNING_WINDOW), 50
    ) / 100.0
    lr.THUMB_OUT_RATIO = cv2.getTrackbarPos("Thumb ratio x100", TUNING_WINDOW) / 100.0


def print_thresholds():
    print("\nPaste these into landmark_recognizer.py:")
    print(f"FINGER_EXTEND_RATIO = {lr.FINGER_EXTEND_RATIO:.2f}")
    print(f"THUMB_OUT_RATIO = {lr.THUMB_OUT_RATIO:.2f}\n")


def put_text(image, text, origin, scale=0.55, color=(255, 255, 255), thickness=2):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_landmarks(frame, landmarks, x1, y1, box_w, box_h):
    points = [(int(x1 + p.x * box_w), int(y1 + p.y * box_h)) for p in landmarks]
    for a, b in lr.HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 255, 255), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def load_cnn():
    """Return (model, device) if the CNN can be used here, else (None, None)."""
    if game.torch is None:
        print("CNN comparison off: PyTorch is not installed in this environment.")
        return None, None
    try:
        device = game.torch.device("cuda" if game.torch.cuda.is_available() else "cpu")
        return game.create_model(device), device
    except Exception as exc:
        print(f"CNN comparison off: {exc}")
        return None, None


def cnn_predict(model, device, frame):
    game.REQUIRE_HAND_DETECTION = False
    tensor, _ = game.preprocess_frame(frame)
    with game.torch.no_grad():
        probs = game.torch.softmax(model(tensor.to(device)), dim=1)[0].cpu().numpy()
    predicted = int(np.argmax(probs))
    return predicted, float(probs[predicted]) * 100.0


def main():
    recognizer = lr.LandmarkRecognizer(lr.HAND_MODEL_PATH)
    cnn, device = load_cnn()
    if game.MASK_MODE not in MASK_MODES:
        game.MASK_MODE = "otsu"

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try changing CAMERA_INDEX to 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    create_tuning_window()
    print("Keys: Q quit | P print thresholds | M CNN mask mode")

    frames_with_hand = 0
    frames_agreeing = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read webcam frame.")
            break

        apply_tuning()

        x1, y1, x2, y2 = game.get_recognition_box(frame)
        box_w, box_h = x2 - x1, y2 - y1
        height = frame.shape[0]

        landmarks, measurement = recognizer.analyse(frame[y1:y2, x1:x2])

        display = frame.copy()
        hand_found = measurement is not None
        cv2.rectangle(display, (x1, y1), (x2, y2),
                      (0, 255, 0) if hand_found else (0, 0, 255), 2)

        if not hand_found:
            put_text(display, "Hand not detected", (15, 35), 0.8, (0, 0, 255))
        else:
            draw_landmarks(display, landmarks, x1, y1, box_w, box_h)

            gesture = measurement["class"]
            note = {0: "  (fist = copy)", 6: "  (thumb only = six)"}.get(gesture, "")
            put_text(display, f"Landmarks: {gesture}{note}", (15, 35), 0.8, (0, 255, 0))

            y = 95
            if cnn is not None:
                cnn_class, cnn_conf = cnn_predict(cnn, device, frame)
                agree = cnn_class == gesture
                frames_with_hand += 1
                frames_agreeing += int(agree)
                put_text(display,
                         f"CNN: {cnn_class} ({cnn_conf:.0f}%)  "
                         f"{'AGREE' if agree else 'DIFFER'}  [mask: {game.MASK_MODE}]",
                         (15, 65), 0.65,
                         (0, 255, 0) if agree else (0, 165, 255))

            for name, ratio, up in zip(
                FINGER_NAMES, measurement["finger_ratios"], measurement["fingers_up"]
            ):
                put_text(display, f"{name:6s} {ratio:4.2f}  {'UP' if up else 'down'}",
                         (15, y), 0.5, (0, 255, 0) if up else (200, 200, 200))
                y += 22
            thumb_out = measurement["thumb_out"]
            put_text(display,
                     f"thumb  {measurement['thumb_ratio']:4.2f}  "
                     f"{'OUT' if thumb_out else 'in'}",
                     (15, y), 0.5, (0, 255, 0) if thumb_out else (200, 200, 200))

        put_text(display,
                 f"finger > {lr.FINGER_EXTEND_RATIO:.2f}   thumb > {lr.THUMB_OUT_RATIO:.2f}"
                 "   |   Q quit  P print  M mask",
                 (15, height - 15), 0.5)

        cv2.imshow(MAIN_WINDOW, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            print_thresholds()
        elif key == ord("m"):
            index = MASK_MODES.index(game.MASK_MODE)
            game.MASK_MODE = MASK_MODES[(index + 1) % len(MASK_MODES)]
            print("CNN mask mode:", game.MASK_MODE)

    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()
    print_thresholds()
    if frames_with_hand:
        print(
            f"CNN vs landmarks agreement: {frames_agreeing}/{frames_with_hand} "
            f"frames ({100.0 * frames_agreeing / frames_with_hand:.1f}%)"
        )
    print("Test finished.")


if __name__ == "__main__":
    main()
