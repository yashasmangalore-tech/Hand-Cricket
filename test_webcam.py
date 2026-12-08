
import cv2
import torch
import numpy as np

from model_def import NUM_CLASSES, build_model

# ============================================================
# SETTINGS
# ============================================================
MODEL_PATH = "finger_model.pt"
CAMERA_INDEX = 0
IMAGE_SIZE = 64

# Start with False to match standard grayscale training preprocessing.
# Set True to experiment with removing dark/background regions.
USE_BACKGROUND_MASK = False

# Show the model input preview in a separate window.
SHOW_MODEL_INPUT = True

# Optional smoothing to reduce flickering predictions.
SMOOTH_PREDICTIONS = True
SMOOTHING_FACTOR = 0.7

# ============================================================
# LOAD MODEL
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = build_model(NUM_CLASSES)

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
except TypeError:
    # Compatibility with older PyTorch versions
    checkpoint = torch.load(MODEL_PATH, map_location=device)

# Support a raw state_dict or a checkpoint dictionary.
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]
elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

model.load_state_dict(checkpoint)
model.to(device)
model.eval()

print("Model loaded successfully.")
print("Number of classes:", NUM_CLASSES)

# ============================================================
# OPEN WEBCAM
# ============================================================
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError(
        "Could not open webcam. Try changing CAMERA_INDEX to 1."
    )

# Request a reasonable camera resolution.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam started.")
print("Press Q to quit.")
print("Press M to toggle background mask.")

# Smoothed probabilities, not smoothed class IDs.
smoothed_probs = None

# ============================================================
# MAIN LOOP
# ============================================================
while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read webcam frame.")
        break

    # Mirror view for a natural webcam experience.
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]

    # Central square ROI. Keep the entire hand inside it.
    box_size = int(min(height, width) * 0.70)
    x1 = (width - box_size) // 2
    y1 = (height - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size

    roi = frame[y1:y2, x1:x2]

    # --------------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------------
    # Grayscale conversion, 64x64 resize, and [0,1] normalization
    # match the main preprocessing steps in the training script.
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(
        gray,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    if USE_BACKGROUND_MASK:
        # Experimental mask for a bright hand against a darker
        # background. This may fail with clutter or uneven lighting.
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, mask = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        processed = cv2.bitwise_and(gray, gray, mask=mask)
    else:
        # Recommended starting point: ordinary grayscale input.
        processed = gray.copy()

    normalized = processed.astype(np.float32) / 255.0

    # Tensor shape: [batch, channels, height, width]
    image_tensor = torch.from_numpy(normalized)
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    image_tensor = image_tensor.to(device)

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    # Smooth class probabilities to reduce rapid flickering.
    if SMOOTH_PREDICTIONS:
        if smoothed_probs is None:
            smoothed_probs = probs.copy()
        else:
            smoothed_probs = (
                SMOOTHING_FACTOR * smoothed_probs
                + (1.0 - SMOOTHING_FACTOR) * probs
            )
        display_probs = smoothed_probs
    else:
        display_probs = probs

    predicted_class = int(np.argmax(display_probs))
    top3 = np.argsort(display_probs)[-3:][::-1]
    print(
        "Top predictions:",
        [(int(i), round(float(display_probs[i]) * 100, 1))
        for i in top3],
        "| Input range:",
        round(float(normalized.min()), 2),
        round(float(normalized.max()), 2)
    )
    confidence = float(display_probs[predicted_class]) * 100.0

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------
    cv2.rectangle(
        frame, (x1, y1), (x2, y2), (0, 255, 0), 2
    )

    label = f"Class: {predicted_class}  Confidence: {confidence:.1f}%"
    cv2.putText(
        frame,
        label,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    mask_status = "ON" if USE_BACKGROUND_MASK else "OFF"
    cv2.putText(
        frame,
        f"Background mask: {mask_status} (press M)",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Keep your whole hand inside the box | Q = quit",
        (15, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.imshow("Hand Cricket Webcam Test", frame)

    if SHOW_MODEL_INPUT:
        # Enlarge the 64x64 image for visual inspection.
        preview = cv2.resize(
            processed,
            (256, 256),
            interpolation=cv2.INTER_NEAREST
        )
        cv2.imshow("Actual Model Input", preview)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("m"):
        USE_BACKGROUND_MASK = not USE_BACKGROUND_MASK
        smoothed_probs = None
        print(
            "Background mask:",
            "ON" if USE_BACKGROUND_MASK else "OFF"
        )

# ============================================================
# CLEANUP
# ============================================================
cap.release()
cv2.destroyAllWindows()
print("Webcam test finished.")

