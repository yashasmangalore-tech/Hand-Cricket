from pathlib import Path
import cv2

# Run this from your project folder.
# It creates mirrored copies in a separate output folder, so originals
# are preserved and rerunning the script will not recursively flip flips.

SOURCE_DIR = Path("mydata")
OUTPUT_DIR = Path("mydata_mirrored")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

if not SOURCE_DIR.is_dir():
    raise FileNotFoundError(
        f"Could not find {SOURCE_DIR}. Run this script from your project folder."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

copied = 0
mirrored = 0
skipped = 0

for class_dir in sorted(p for p in SOURCE_DIR.iterdir() if p.is_dir()):
    out_class_dir = OUTPUT_DIR / class_dir.name
    out_class_dir.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(class_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            skipped += 1
            continue

        # Copy original image into output set.
        original_out = out_class_dir / image_path.name
        if not cv2.imwrite(str(original_out), image):
            print(f"Could not write: {original_out}")
            skipped += 1
            continue
        copied += 1

        # Add a horizontal mirror with the same class label.
        flipped = cv2.flip(image, 1)
        flipped_out = out_class_dir / f"{image_path.stem}_hflip{image_path.suffix}"
        if not cv2.imwrite(str(flipped_out), flipped):
            print(f"Could not write: {flipped_out}")
            skipped += 1
            continue
        mirrored += 1

print(f"Finished. Original copies: {copied}; mirrored copies: {mirrored}; skipped: {skipped}")
print(f"Output dataset: {OUTPUT_DIR}")
print("Update your training script to read mydata_mirrored instead of mydata if you want to use this output.")
