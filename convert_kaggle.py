# convert_kaggle.py
# Converts a Kaggle finger-counting dataset into the same format that
# preprocessing.py produces: white hand on black, cropped, 64x64.
#
# Usage:
#   python convert_kaggle.py <input_folder> <output_folder>
#
# The label comes from the name of the folder an image is in (0, 1, ... 6).
# If an image is not inside a numbered folder, the label is read from the
# filename instead (the digit just before L or R, e.g. "abc123_5L.png").
# Class 6 is the "no hand" class in this dataset.

import os
import re
import sys
import cv2
import numpy as np

NUM_CLASSES = 7   # classes 0-5 = finger count, 6 = no hand

LABEL_PATTERN = re.compile(r"(\d)[LR]\.\w+$", re.IGNORECASE)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def convert_image(gray, target_size=(64, 64)):
    """Gray image -> white-hand-on-black binary mask, cropped and resized."""
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Work out whether the background is bright or dark using the image border,
    # so the hand always ends up white on black.
    border = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    if np.median(border) > 127:
        mode = cv2.THRESH_BINARY_INV   # bright background, dark hand
    else:
        mode = cv2.THRESH_BINARY       # dark background, bright hand

    _, thresh = cv2.threshold(blurred, 0, 255, mode + cv2.THRESH_OTSU)

    # Crop around the largest contour (the hand)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hand_crop = thresh
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        if w > 20 and h > 20:
            hand_crop = thresh[y:y + h, x:x + w]

    return cv2.resize(hand_crop, target_size)


def get_label(root, fname):
    """Returns the class label for an image, or None if it can't be found."""
    folder_name = os.path.basename(root)
    if folder_name.isdigit():
        return int(folder_name)

    match = LABEL_PATTERN.search(fname)
    if match:
        return int(match.group(1))

    return None


def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_kaggle.py <input_folder> <output_folder>")
        sys.exit(1)

    input_folder, output_folder = sys.argv[1], sys.argv[2]

    for i in range(NUM_CLASSES):
        os.makedirs(os.path.join(output_folder, str(i)), exist_ok=True)

    counts = {i: 0 for i in range(NUM_CLASSES)}
    skipped = 0
    processed = 0

    for root, _, files in os.walk(input_folder):
        for fname in files:
            if not fname.lower().endswith(IMAGE_EXTENSIONS):
                continue

            label = get_label(root, fname)
            if label is None or label >= NUM_CLASSES:
                skipped += 1
                continue

            gray = cv2.imread(os.path.join(root, fname), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                skipped += 1
                continue

            result = convert_image(gray)
            save_path = os.path.join(output_folder, str(label), f"k_{counts[label]}.png")
            cv2.imwrite(save_path, result)
            counts[label] += 1

            processed += 1
            if processed % 2000 == 0:
                print(f"Converted {processed} images...")

    print("Done.")
    for label in range(NUM_CLASSES):
        print(f"Class {label}: {counts[label]} images")
    print(f"Skipped (no label found or unreadable): {skipped}")

    if processed == 0:
        print("No images were converted. Check the input folder path and the filenames.")


if __name__ == "__main__":
    main()
