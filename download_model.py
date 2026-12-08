# Downloads MediaPipe's Hand Landmarker model (hand_landmarker.task) into the
# current folder. Run it once after installing the requirements:
#
#   python download_model.py

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
DESTINATION = Path("hand_landmarker.task")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path):
    actual = sha256_of(path)
    if actual == EXPECTED_SHA256:
        print("Checksum OK.")
    else:
        print("Warning: the checksum does not match the expected value.")
        print(f"  expected {EXPECTED_SHA256}")
        print(f"  got      {actual}")
        print("The file may be a newer version of the model, or the download may be damaged.")


def main():
    if DESTINATION.exists():
        print(f"{DESTINATION} already exists.")
        check(DESTINATION)
        return 0

    print(f"Downloading {DESTINATION} ...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, open(DESTINATION, "wb") as out:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
    except Exception as exc:
        if DESTINATION.exists():
            DESTINATION.unlink()
        print(f"Download failed: {exc}")
        print(f"You can download it manually from:\n  {URL}")
        return 1

    print(f"Saved {DESTINATION} ({DESTINATION.stat().st_size / 1e6:.1f} MB).")
    check(DESTINATION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
