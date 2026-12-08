"""
Hand-cricket webcam dataset collector
-------------------------------------
Save as collect_hand_dataset.py in your project folder.

Controls:
  0-6 : Select the gesture/class label (must match your Kaggle folders)
  S   : Save the current processed hand crop to mydata/<class>/
  T   : Toggle saving to mytest/ (separate held-out examples)
  M   : Toggle experimental Otsu background mask
  Q   : Quit

The saved images are grayscale 64x64 PNGs, compatible with the basic
image format expected by train_torch_corrected.py.
"""

import cv2
from pathlib import Path
from datetime import datetime

IMAGE_SIZE = 64
CAMERA_INDEX = 0
ROI_SCALE = 0.70
USE_BACKGROUND_MASK = False

DATASET_ROOT = Path("mydata")
TEST_ROOT = Path("mytest")

for class_id in range(7):
    (DATASET_ROOT / str(class_id)).mkdir(parents=True, exist_ok=True)
    (TEST_ROOT / str(class_id)).mkdir(parents=True, exist_ok=True)

def process_roi(roi, use_mask=False):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_AREA)
    if use_mask:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    return gray

def count_images(folder):
    return sum(1 for p in folder.glob("*.png") if p.is_file())

def main():
    global USE_BACKGROUND_MASK
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try CAMERA_INDEX = 1.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    selected_class = 0
    save_to_test = False
    saved_count = 0

    print("Keys: 0-6 select class | S save image | T toggle mydata/mytest")
    print("      M toggle experimental mask | Q quit")
    print("Only save images when the selected class label is correct.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read from webcam.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        side = int(min(height, width) * ROI_SCALE)
        x1, y1 = (width - side) // 2, (height - side) // 2
        x2, y2 = x1 + side, y1 + side
        roi = frame[y1:y2, x1:x2]
        processed = process_roi(roi, USE_BACKGROUND_MASK)

        root = TEST_ROOT if save_to_test else DATASET_ROOT
        folder = root / str(selected_class)
        count = count_images(folder)
        mode = "mytest (held-out)" if save_to_test else "mydata (training)"
        mask_status = "ON" if USE_BACKGROUND_MASK else "OFF"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Selected class: {selected_class}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, f"Save to: {mode} | Mask: {mask_status}",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, f"Images in this class/folder: {count}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, "0-6 select | S save | T set | M mask | Q quit",
                    (15, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1)

        cv2.imshow("Webcam Dataset Collector", frame)
        preview = cv2.resize(processed, (256, 256),
                             interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Actual saved image (64x64 enlarged)", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif ord("0") <= key <= ord("6"):
            selected_class = key - ord("0")
            print("Selected class:", selected_class)
        elif key == ord("m"):
            USE_BACKGROUND_MASK = not USE_BACKGROUND_MASK
            print("Background mask:", "ON" if USE_BACKGROUND_MASK else "OFF")
        elif key == ord("t"):
            save_to_test = not save_to_test
            print("Saving to:", "mytest" if save_to_test else "mydata")
        elif key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = folder / f"class{selected_class}_{timestamp}.png"
            if cv2.imwrite(str(filename), processed):
                saved_count += 1
                print("Saved:", filename)
            else:
                print("Could not save:", filename)

    cap.release()
    cv2.destroyAllWindows()
    print("Session finished. Images saved:", saved_count)
    print("Review the class folders before retraining.")

if __name__ == "__main__":
    main()
