import random
import time
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

# PyTorch is only needed when the CNN is used.
try:
    import torch
    import torch.nn.functional as F
    from model_def import build_model
except ImportError:
    torch = None
    F = None
    build_model = None

from landmark_recognizer import LandmarkRecognizer


# "cnn": CNN only. "landmarks": MediaPipe landmarks + finger-count rules.
# "hybrid": MediaPipe checks a hand is present, then the CNN names the number.
RECOGNIZER = "landmarks"

LANDMARK_MODEL_PATH = "hand_landmarker.task"

MODEL_PATH = "finger_model.pt"
IMAGE_SIZE = 64
NUM_CLASSES = 7
CAPTURE_SECONDS = 0.5

LIVE_PREDICTION_INTERVAL = 0.08

# CNN input mask: "otsu", "skin" or "none".
MASK_MODE = "otsu"
MASK_BLUR_SIZE = 5

REQUIRE_HAND_DETECTION = False

SKIN_LOWER = np.array([0, 133, 77], dtype=np.uint8)
SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)

MIN_HAND_AREA_FRACTION = 0.04
MAX_HAND_AREA_FRACTION = 0.85

RECOGNITION_BOX_SCALE = 0.65


def create_model(device):
    model = build_model(num_classes=NUM_CLASSES)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location=device)

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "The checkpoint does not contain a valid state dictionary."
        )

    checkpoint = {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    print(f"Loaded model: {MODEL_PATH}")
    print(f"Using device: {device}")

    return model


def get_recognition_box(frame):

    height, width = frame.shape[:2]
    box_size = int(min(height, width) * RECOGNITION_BOX_SCALE)
    x1 = (width - box_size) // 2
    y1 = (height - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    return x1, y1, x2, y2


def get_skin_blob(roi):

    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, SKIN_LOWER, SKIN_UPPER)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)

    blob = np.zeros_like(skin)
    contours, _ = cv2.findContours(
        skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return blob, 0.0

    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(blob, [largest], -1, 255, thickness=cv2.FILLED)
    area_fraction = cv2.contourArea(largest) / float(
        roi.shape[0] * roi.shape[1]
    )
    return blob, area_fraction


def preprocess_frame(frame):

    x1, y1, x2, y2 = get_recognition_box(frame)
    box = (x1, y1, x2, y2)
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    blob = None
    if MASK_MODE == "skin" or REQUIRE_HAND_DETECTION:
        blob, area_fraction = get_skin_blob(roi)
        if REQUIRE_HAND_DETECTION and not (
            MIN_HAND_AREA_FRACTION <= area_fraction <= MAX_HAND_AREA_FRACTION
        ):
            return None, box

    if MASK_MODE == "skin":
        # Resize first, then mask, as the collector does, so edges match the training images.
        resized = cv2.resize(
            gray,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        small_blob = cv2.resize(
            blob,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        _, small_blob = cv2.threshold(small_blob, 127, 255, cv2.THRESH_BINARY)
        resized = cv2.bitwise_and(resized, resized, mask=small_blob)

    else:
        if MASK_MODE == "otsu":
            blurred = cv2.GaussianBlur(
                gray, (MASK_BLUR_SIZE, MASK_BLUR_SIZE), 0
            )
            _, mask = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            gray = cv2.bitwise_and(gray, gray, mask=mask)

        resized = cv2.resize(
            gray,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    normalized = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)

    return tensor, box


class HybridRecognizer:

    def __init__(self, landmarker, cnn):
        self.landmarker = landmarker
        self.cnn = cnn

    def close(self):
        self.landmarker.close()


def predict_probabilities(model, device, frame):

    if RECOGNIZER == "landmarks":
        x1, y1, x2, y2 = get_recognition_box(frame)
        return model.predict_probabilities(frame[y1:y2, x1:x2])

    if RECOGNIZER == "hybrid":
        x1, y1, x2, y2 = get_recognition_box(frame)
        if model.landmarker.detect(frame[y1:y2, x1:x2]) is None:
            return None
        model = model.cnn

    tensor, _ = preprocess_frame(frame)
    if tensor is None:
        return None

    tensor = tensor.to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = F.softmax(logits, dim=1)

    return probabilities[0].cpu().numpy()


class CPUOpponent:

    def __init__(self):
        self.player_batting_history = []
        self.player_bowling_history = []

    @staticmethod
    def random_toss_number():
        return random.SystemRandom().randint(0, 6)

    def choose_bowl_number(self):
        if not self.player_batting_history:
            return random.randint(0, 6)

        recent = self.player_batting_history[-8:]
        weights = {
            n: 1 + 2 * recent.count(n)
            for n in range(7)
        }
        return random.choices(
            list(weights.keys()), weights=list(weights.values()), k=1
        )[0]

    def choose_bat_number(self):
        if not self.player_bowling_history:
            return random.randint(0, 6)

        recent = self.player_bowling_history[-8:]
        weights = {
            n: 1 + len(recent) - recent.count(n)
            for n in range(1, 7)
        }
        weights[0] = 1
        return random.choices(
            list(weights.keys()), weights=list(weights.values()), k=1
        )[0]

    def reset(self):
        self.player_batting_history.clear()
        self.player_bowling_history.clear()


class HandCricket:

    def __init__(self, root):
        self.root = root
        self.root.title("Hand Cricket")
        self.root.geometry("1280x800")
        self.root.minsize(1000, 680)
        self.root.configure(bg='#0b2945')

        self.device = None

        try:
            if RECOGNIZER == "landmarks":
                self.model = LandmarkRecognizer(LANDMARK_MODEL_PATH)
            elif RECOGNIZER in ("cnn", "hybrid"):
                if torch is None:
                    raise RuntimeError(
                        "PyTorch is not installed in this environment, so the "
                        "CNN is unavailable."
                    )
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
                cnn = create_model(self.device)
                if RECOGNIZER == "hybrid":
                    self.model = HybridRecognizer(
                        LandmarkRecognizer(LANDMARK_MODEL_PATH), cnn
                    )
                else:
                    self.model = cnn
            else:
                raise ValueError(
                    f"Unknown RECOGNIZER '{RECOGNIZER}'. "
                    "Use 'cnn', 'landmarks' or 'hybrid'."
                )
        except Exception as exc:
            messagebox.showerror(
                "Model Loading Error",
                f"Could not start the '{RECOGNIZER}' recogniser.\n\n{exc}",
            )
            self.root.destroy()
            return

        self.cpu = CPUOpponent()
        self.prediction_executor = ThreadPoolExecutor(max_workers=1)
        self.prediction_future = None
        self.prediction_capture_sequence = None
        self.capture_sequence = 0

        self.cap = None
        self.camera_running = False
        self.current_frame = None
        self.photo = None

        self.capturing = False
        self.capture_samples = []
        self.capture_no_hand = 0
        self.hand_detected = True
        self.last_prediction_time = 0.0

        self.phase = "toss"
        self.selected_parity = None
        self.player_bats_first = None
        self.innings = 1

        self.player_score = 0
        self.cpu_score = 0
        self.game_over = False

        self.run_animation_label = None
        self.run_animation_job = None
        self.run_animation_token = 0

        self.busy = False
        self.overlay_widget = None
        self.overlay_job = None
        self.overlay_token = 0

        self.build_ui()
        self.update_controls()

        self.root.protocol("WM_DELETE_WINDOW", self.close_app)
        self.root.bind("<space>", self.on_space)

    def build_ui(self):
        self.root.option_add("*Button.takefocus", 0)
        self.root.geometry("1280x800")
        self.root.minsize(1000, 680)
        self.root.configure(bg="#0b2945")

        self.bg_image = Image.open("hand_cricket_stadium_bg.png").convert("RGB")
        self.bg_photo = ImageTk.PhotoImage(self.bg_image.resize((1280, 800), Image.Resampling.LANCZOS))
        self.bg_label = tk.Label(self.root, image=self.bg_photo, bd=0, highlightthickness=0)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        self.bg_label.lower()

        def resize_background(event):
            if event.widget is not self.root or event.width < 2 or event.height < 2:
                return
            resized_bg = ImageOps.fit(
                self.bg_image, (event.width, event.height),
                method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)
            )
            self.bg_photo = ImageTk.PhotoImage(resized_bg)
            self.bg_label.configure(image=self.bg_photo)
            self.bg_label.lower()

        self.root.bind("<Configure>", resize_background)

        header = tk.Frame(self.root, bg="#123d5b")
        header.pack(fill=tk.X, padx=18, pady=(12, 6))
        tk.Label(header, text="HAND CRICKET", bg="#103b5d", fg="#f4f6f1",
                 font=("Arial", 25, "bold")).pack(pady=(8, 0))
        tk.Label(header, text="Show your hand. Play your shot!",
                 bg="#103b5d", fg="#c8e5e2", font=("Arial", 11, "italic")).pack(pady=(0, 8))

        score_panel = tk.Frame(self.root, bg="#123d5b", highlightbackground="#77c6cf",
                               highlightthickness=2, padx=18, pady=8)
        score_panel.pack(fill=tk.X, padx=28, pady=5)
        self.score_label = tk.Label(score_panel, text="Player: 0     CPU: 0",
                                    bg="#123d5b", fg="#ffffff", font=("Arial", 20, "bold"))
        self.score_label.pack()
        self.innings_label = tk.Label(score_panel, text="Waiting for toss",
                                      bg="#123d5b", fg="#c8e5e2", font=("Arial", 11))
        self.innings_label.pack()

        content = tk.Frame(self.root, bg="#0b2945")
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=8)
        content.grid_columnconfigure(0, weight=4, uniform="main")
        content.grid_columnconfigure(1, weight=3, uniform="main")
        content.grid_rowconfigure(0, weight=1)

        camera_panel = tk.Frame(content, bg="#123d5b", highlightbackground="#8acbd0",
                                highlightthickness=2, padx=8, pady=8)
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        camera_panel.grid_rowconfigure(1, weight=1, minsize=360)
        camera_panel.grid_columnconfigure(0, weight=1)
        tk.Label(camera_panel, text="LIVE CAMERA", bg="#123d5b", fg="#eaf4f1",
                 font=("Arial", 13, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.camera_label = tk.Label(camera_panel, text="Camera is not started",
                                     bg="#071827", fg="#d8e9e8", font=("Arial", 14),
                                     bd=0, anchor="center")
        self.camera_label.grid(row=1, column=0, sticky="nsew", padx=2, pady=2)

        self.gesture_indicator = tk.Label(
            camera_panel,
            text="Detected gesture: —    Confidence: —",
            bg="#164766", fg="#f4f5ed",
            font=("Arial", 11, "bold"), padx=10, pady=7,
            anchor="center",
            highlightbackground="#75bfc3", highlightthickness=1,
        )
        self.gesture_indicator.grid(row=2, column=0, sticky="ew", padx=2, pady=(7, 0))

        camera_frame = tk.Frame(camera_panel, bg="#123d5b")
        camera_frame.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.camera_button = tk.Button(camera_frame, text="Start Camera", width=15,
            command=self.start_camera, bg="#2b7890", fg="white", activebackground="#3e91a4",
            relief=tk.FLAT, font=("Arial", 10, "bold"), padx=6, pady=5)
        self.camera_button.pack(side=tk.LEFT, padx=5)
        self.capture_button = tk.Button(camera_frame, text="Capture Toss Number [Space]", width=34,
            command=self.capture_gesture, bg="#3b806d", fg="white", activebackground="#559c83",
            relief=tk.FLAT, font=("Arial", 10, "bold"), padx=6, pady=5)
        self.capture_button.pack(side=tk.LEFT, padx=5)

        controls = tk.Frame(content, bg="#0b2945")
        controls.grid(row=0, column=1, sticky="nsew")
        controls.grid_columnconfigure(0, weight=1)

        self.status_label = tk.Label(controls, text="TOSS: Choose Odd or Even.",
            bg="#164766", fg="#f4f5ed", font=("Arial", 13, "bold"),
            wraplength=410, justify="center", padx=12, pady=18,
            highlightbackground="#83c8c9", highlightthickness=2)
        self.status_label.pack(fill=tk.X, pady=(0, 10))

        def make_panel(parent, title):
            panel = tk.LabelFrame(parent, text=title, bg="#153e59", fg="#e8f1e9",
                font=("Arial", 11, "bold"), padx=10, pady=10,
                highlightbackground="#75bfc3", highlightthickness=1, bd=0)
            panel.pack(fill=tk.X, pady=6)
            return panel

        self.parity_frame = make_panel(controls, "1. CHOOSE TOSS PARITY")
        self.odd_button = tk.Button(self.parity_frame, text="Odd", width=12,
            command=lambda: self.select_parity("Odd"), bg="#397e83", fg="white",
            activebackground="#4d9696", relief=tk.FLAT, font=("Arial", 10, "bold"), pady=5)
        self.odd_button.grid(row=0, column=0, padx=6)
        self.even_button = tk.Button(self.parity_frame, text="Even", width=12,
            command=lambda: self.select_parity("Even"), bg="#397e83", fg="white",
            activebackground="#4d9696", relief=tk.FLAT, font=("Arial", 10, "bold"), pady=5)
        self.even_button.grid(row=0, column=1, padx=6)

        self.choice_frame = make_panel(controls, "2. CHOOSE YOUR ROLE")
        self.bat_first_button = tk.Button(self.choice_frame, text="Bat First", width=14,
            command=lambda: self.player_choose_role(True), bg="#397b9b", fg="white",
            activebackground="#4c91ae", relief=tk.FLAT, font=("Arial", 10, "bold"), pady=6)
        self.bat_first_button.grid(row=0, column=0, padx=5)
        self.bowl_first_button = tk.Button(self.choice_frame, text="Bowl First", width=14,
            command=lambda: self.player_choose_role(False), bg="#3b806d", fg="white",
            activebackground="#559c83", relief=tk.FLAT, font=("Arial", 10, "bold"), pady=6)
        self.bowl_first_button.grid(row=0, column=1, padx=5)

        self.game_frame = make_panel(controls, "MATCH CONTROLS")
        self.new_game_button = tk.Button(self.game_frame, text="New Game", width=12,
            command=self.new_game, bg="#527d78", fg="white", relief=tk.FLAT, pady=5)
        self.new_game_button.grid(row=0, column=0, padx=5, pady=4)
        self.quit_button = tk.Button(self.game_frame, text="Quit", width=12,
            command=self.close_app, bg="#6c6260", fg="white", relief=tk.FLAT, pady=5)
        self.quit_button.grid(row=0, column=1, padx=5, pady=4)

        rules = tk.LabelFrame(controls, text="GAME RULES", bg="#153e59", fg="#e8f1e9",
            font=("Arial", 11, "bold"), padx=10, pady=8,
            highlightbackground="#75bfc3", highlightthickness=1, bd=0)
        rules.pack(fill=tk.BOTH, expand=True, pady=6)
        rules_text = ("• Same number? Batter is OUT.\n"
                      "• Batter's 0 copies the bowler's number (OUT only if the bowler also plays 0).\n"
                      "• Bowler's 0 is a literal zero.\n"
                      "• Toss numbers 0–6 are always literal.")
        tk.Label(rules, text=rules_text, bg="#153e59", fg="#dcebe7",
                 font=("Arial", 10), justify="left", wraplength=400).pack(anchor="w")

    def update_controls(self):
        if not hasattr(self, "capture_button"):
            return

        self.camera_button.config(
            state=tk.DISABLED if self.camera_running else tk.NORMAL
        )

        if self.phase == "toss" and not self.game_over:
            self.odd_button.config(state=tk.NORMAL)
            self.even_button.config(state=tk.NORMAL)

            self.bat_first_button.config(state=tk.DISABLED)
            self.bowl_first_button.config(state=tk.DISABLED)

            self.capture_button.config(
                text="Capture Toss Number [Space]",
                state=(
                    tk.DISABLED
                    if self.capturing or self.selected_parity is None
                    else tk.NORMAL
                ),
            )

        elif self.phase == "choose_role" and not self.game_over:
            self.odd_button.config(state=tk.DISABLED)
            self.even_button.config(state=tk.DISABLED)

            self.bat_first_button.config(state=tk.NORMAL)
            self.bowl_first_button.config(state=tk.NORMAL)
            self.capture_button.config(state=tk.DISABLED)

        elif self.phase == "game" and not self.game_over:
            self.odd_button.config(state=tk.DISABLED)
            self.even_button.config(state=tk.DISABLED)

            self.bat_first_button.config(state=tk.DISABLED)
            self.bowl_first_button.config(state=tk.DISABLED)

            self.capture_button.config(
                text=f"Capture Gesture ({CAPTURE_SECONDS:.1f} sec) [Space]",
                state=tk.DISABLED if (self.capturing or self.busy) else tk.NORMAL,
            )

        else:
            self.odd_button.config(state=tk.DISABLED)
            self.even_button.config(state=tk.DISABLED)
            self.bat_first_button.config(state=tk.DISABLED)
            self.bowl_first_button.config(state=tk.DISABLED)
            self.capture_button.config(state=tk.DISABLED)

    def start_camera(self):
        if self.camera_running:
            return

        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None

            messagebox.showerror(
                "Camera Error",
                "Could not open the webcam. Check the connection "
                "and make sure another application is not using it.",
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera_running = True
        self.last_prediction_time = 0.0
        self.camera_label.config(text="")
        self.gesture_indicator.config(
            text="Detected gesture: waiting for prediction…"
        )
        self.update_controls()
        self.update_camera()

    def update_camera(self):
        if not self.camera_running or self.cap is None:
            return

        try:
            self.process_prediction_result()
            success, frame = self.cap.read()
            if success and frame is not None:
                self.current_frame = frame.copy()

                x1, y1, x2, y2 = get_recognition_box(frame)
                preview = frame.copy()
                box_color = (0, 255, 0) if self.hand_detected else (0, 0, 255)
                cv2.rectangle(preview, (x1, y1), (x2, y2), box_color, 2)
                preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(preview)

                self.camera_label.update_idletasks()
                target_w = self.camera_label.winfo_width() - 4
                target_h = self.camera_label.winfo_height() - 4
                if target_w < 100:
                    target_w = 760
                if target_h < 100:
                    target_h = 500

                scale = min(target_w / image.width, target_h / image.height)
                size = (max(1, int(image.width * scale)),
                        max(1, int(image.height * scale)))
                image = image.resize(size, Image.Resampling.LANCZOS)

                canvas = Image.new("RGB", (target_w, target_h), (7, 24, 39))
                xoff = (target_w - image.width) // 2
                yoff = (target_h - image.height) // 2
                canvas.paste(image, (xoff, yoff))

                self.photo = ImageTk.PhotoImage(canvas)
                self.camera_label.configure(image=self.photo, text="")

                # Inference runs off the Tkinter thread; only one can be pending, so frames never queue up.
                now = time.monotonic()
                if (
                    self.prediction_future is None
                    and now - self.last_prediction_time >= LIVE_PREDICTION_INTERVAL
                ):
                    self.last_prediction_time = now
                    self.prediction_capture_sequence = (
                        self.capture_sequence if self.capturing else None
                    )
                    self.prediction_future = self.prediction_executor.submit(
                        predict_probabilities, self.model, self.device, frame.copy()
                    )

            else:
                self.camera_label.configure(text="Waiting for camera frame...", image="")
                self.gesture_indicator.config(
                    text="Detected gesture: waiting for camera frame…"
                )
        except Exception as exc:
            self.camera_label.configure(
                image="", text=f"Camera preview error:\n{exc}"
            )
            self.gesture_indicator.config(
                text="Live gesture prediction unavailable"
            )
            self.photo = None
        finally:
            if self.camera_running:
                self.root.after(30, self.update_camera)

    def process_prediction_result(self):
        future = self.prediction_future
        if future is None or not future.done():
            return

        capture_sequence = self.prediction_capture_sequence
        self.prediction_future = None
        self.prediction_capture_sequence = None

        try:
            probs = future.result()

            if probs is None:
                self.hand_detected = False
                self.gesture_indicator.config(text="Hand not detected")
                if (
                    capture_sequence is not None
                    and self.capturing
                    and capture_sequence == self.capture_sequence
                ):
                    self.capture_no_hand += 1
                return

            self.hand_detected = True
            predicted_class = int(np.argmax(probs))
            confidence = float(probs[predicted_class])
            self.gesture_indicator.config(
                text=(
                    f"Detected gesture: {predicted_class}    "
                    f"Confidence: {confidence:.1%}"
                )
            )

            if (
                capture_sequence is not None
                and self.capturing
                and capture_sequence == self.capture_sequence
            ):
                self.capture_samples.append(probs.copy())
        except Exception:
            self.gesture_indicator.config(
                text="Live gesture prediction unavailable"
            )

    def capture_gesture(self):
        if self.capturing or self.busy:
            return

        if self.phase not in ("toss", "game"):
            return

        if self.phase == "toss" and self.selected_parity is None:
            messagebox.showinfo(
                "Choose Parity",
                "Select Odd or Even before capturing your toss number.",
            )
            return

        if not self.camera_running or self.current_frame is None:
            messagebox.showwarning(
                "Camera Not Started",
                "Click Start Camera before capturing a gesture.",
            )
            return

        self.capture_sequence += 1
        self.capturing = True
        self.capture_samples = []
        self.capture_no_hand = 0
        self.last_prediction_time = 0.0

        self.status_label.config(
            text=(
                f"Capturing for {CAPTURE_SECONDS:.1f} seconds. "
                "Hold your hand inside the green box."
            )
        )

        self.update_controls()
        self.root.after(
            int(CAPTURE_SECONDS * 1000),
            self.finish_capture,
        )

    def finish_capture(self):
        if not self.capturing:
            return

        self.process_prediction_result()
        self.capturing = False

        if not self.capture_samples:
            if self.capture_no_hand > 0:
                self.status_label.config(
                    text=(
                        "Hand not detected. Keep your whole hand inside "
                        "the green box and try again."
                    )
                )
            else:
                self.status_label.config(
                    text="No camera frames captured. Please try again."
                )
            self.update_controls()
            return

        average_probs = np.mean(
            np.stack(self.capture_samples),
            axis=0,
        )

        predicted_class = int(np.argmax(average_probs))
        confidence = float(average_probs[predicted_class])

        self.capture_samples.clear()

        if self.phase == "toss":
            # During the toss, class 0 means the number zero.
            self.play_toss_number(predicted_class, confidence)

        elif self.phase == "game":
            # During gameplay, class 0 means copy the opponent.
            self.play_move(predicted_class, confidence)

        self.update_controls()

    def show_notification(self, title, message, accent="#d8b66a"):
        popup = tk.Toplevel(self.root)
        popup.overrideredirect(True)
        popup.configure(bg="#123d5b")
        popup.attributes("-topmost", True)
        width = 440
        self.root.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - width) // 2
        y = self.root.winfo_rooty() + 55
        popup.attributes("-alpha", 0.0)
        panel = tk.Frame(popup, bg="#123d5b", highlightbackground=accent,
                         highlightthickness=2, padx=18, pady=12)
        panel.pack(fill=tk.BOTH, expand=True)
        tk.Label(panel, text=title, bg="#123d5b", fg=accent,
                 font=("Arial", 17, "bold")).pack(pady=(3, 8))
        tk.Label(panel, text=message, bg="#123d5b", fg="#f3f5ef",
                 font=("Arial", 10), wraplength=395, justify="center").pack()

        panel.update_idletasks()
        height = panel.winfo_reqheight()
        popup.geometry(f"{width}x{height}+{x}+{y}")

        def fade_out(alpha=0.96):
            if not popup.winfo_exists():
                return
            alpha -= 0.12
            if alpha <= 0:
                popup.destroy()
            else:
                popup.attributes("-alpha", alpha)
                popup.after(22, lambda: fade_out(alpha))

        def fade_in(alpha=0.0):
            if not popup.winfo_exists():
                return
            alpha = min(0.96, alpha + 0.12)
            popup.attributes("-alpha", alpha)
            if alpha < 0.96:
                popup.after(18, lambda: fade_in(alpha))
            else:
                popup.after(2400, fade_out)
        fade_in()

    def show_run_animation(self, runs, batting_side):
        if runs <= 0:
            return

        self.run_animation_token += 1
        token = self.run_animation_token
        if self.run_animation_job is not None:
            try:
                self.root.after_cancel(self.run_animation_job)
            except tk.TclError:
                pass
            self.run_animation_job = None

        if self.run_animation_label is not None:
            try:
                self.run_animation_label.destroy()
            except tk.TclError:
                pass
            self.run_animation_label = None

        is_player = batting_side == "PLAYER"
        accent = "#ffe66d" if is_player else "#ffb36b"
        display_text = f"+{runs}" if is_player else f"CPU  +{runs}"

        self.run_animation_label = tk.Label(
            self.root,
            text=display_text,
            bg="#123d5b",
            fg=accent,
            font=("Arial", 42, "bold"),
            padx=24,
            pady=12,
            relief=tk.RIDGE,
            bd=3,
            highlightthickness=2,
            highlightbackground=accent,
        )
        self.run_animation_label.place(relx=0.5, rely=0.48, anchor="center")
        self.run_animation_label.lift()

        sizes = [34, 38, 42, 40, 38, 36, 34, 32]

        def animate(frame=0):
            if token != self.run_animation_token:
                return
            if self.run_animation_label is None:
                return
            try:
                if not self.run_animation_label.winfo_exists():
                    return
                if frame < len(sizes):
                    self.run_animation_label.config(
                        font=("Arial", sizes[frame], "bold")
                    )
                    self.run_animation_job = self.root.after(
                        55, lambda: animate(frame + 1)
                    )
                elif frame < len(sizes) + 10:
                    self.run_animation_job = self.root.after(
                        65, lambda: animate(frame + 1)
                    )
                else:
                    self.run_animation_label.destroy()
                    self.run_animation_label = None
                    self.run_animation_job = None
            except tk.TclError:
                self.run_animation_label = None
                self.run_animation_job = None

        animate()

    def on_space(self, event=None):
        if str(self.capture_button["state"]) == "normal":
            self.capture_gesture()
        return "break"

    def clear_run_animation(self):
        self.run_animation_token += 1
        if self.run_animation_job is not None:
            try:
                self.root.after_cancel(self.run_animation_job)
            except tk.TclError:
                pass
            self.run_animation_job = None
        if self.run_animation_label is not None:
            try:
                self.run_animation_label.destroy()
            except tk.TclError:
                pass
            self.run_animation_label = None

    def clear_overlay(self):
        self.overlay_token += 1
        if self.overlay_job is not None:
            try:
                self.root.after_cancel(self.overlay_job)
            except tk.TclError:
                pass
            self.overlay_job = None
        if self.overlay_widget is not None:
            try:
                self.overlay_widget.destroy()
            except tk.TclError:
                pass
            self.overlay_widget = None

    def play_overlay(self, text, subtitle, color, hold_ms,
                     shake=False, pulse=False, on_done=None):
        self.clear_overlay()
        self.clear_run_animation()
        token = self.overlay_token

        box = tk.Frame(self.root, bg="#0b1f33", highlightbackground=color,
                       highlightthickness=4, padx=44, pady=22)
        title = tk.Label(box, text=text, bg="#0b1f33", fg=color,
                         font=("Arial", 20, "bold"))
        title.pack()
        if subtitle:
            tk.Label(box, text=subtitle, bg="#0b1f33", fg="#f3f5ef",
                     font=("Arial", 16, "bold")).pack(pady=(6, 0))
        box.place(relx=0.5, rely=0.45, anchor="center")
        box.lift()
        self.overlay_widget = box

        pop = [20, 34, 50, 66, 80, 72, 66]
        shrink = [56, 44, 32, 20]
        hold_ticks = max(1, hold_ms // 45)

        def finish():
            if token != self.overlay_token:
                return
            self.clear_overlay()
            if on_done is not None:
                on_done()

        def step(phase, i):
            if token != self.overlay_token:
                return
            try:
                if phase == "pop":
                    title.config(font=("Arial", pop[i], "bold"))
                    nxt = ("pop", i + 1) if i + 1 < len(pop) else ("hold", 0)
                    delay = 40
                elif phase == "hold":
                    if shake:
                        box.place_configure(relx=0.5 + (0.008 if i % 2 else -0.008))
                    if pulse:
                        title.config(font=("Arial", 72 if i % 2 else 66, "bold"))
                    nxt = ("hold", i + 1) if i + 1 < hold_ticks else ("shrink", 0)
                    delay = 45
                else:
                    box.place_configure(relx=0.5)
                    title.config(font=("Arial", shrink[i], "bold"))
                    nxt = ("shrink", i + 1) if i + 1 < len(shrink) else None
                    delay = 35

                if nxt is None:
                    self.overlay_job = self.root.after(delay, finish)
                else:
                    self.overlay_job = self.root.after(delay, lambda: step(*nxt))
            except tk.TclError:
                self.overlay_widget = None
                self.overlay_job = None

        step("pop", 0)

    def show_out_animation(self, side, on_done):
        self.busy = True
        self.update_controls()

        def done():
            self.busy = False
            on_done()

        subtitle = "You are out" if side == "PLAYER" else "CPU is out"
        self.play_overlay("OUT!!!", subtitle, "#ff5a4d", 800,
                          shake=True, on_done=done)

    def select_parity(self, parity):
        if self.phase != "toss":
            return

        self.selected_parity = parity

        self.status_label.config(
            text=f"You chose {parity}. Capture your toss number now."
        )

        self.update_controls()

    def play_toss_number(self, player_number, confidence):
        if self.phase != "toss":
            return

        cpu_number = self.cpu.random_toss_number()
        total = player_number + cpu_number

        result_parity = "Even" if total % 2 == 0 else "Odd"
        player_won = result_parity == self.selected_parity

        details = (
            f"Your toss number: {player_number}\n"
            f"CPU toss number: {cpu_number}\n"
            f"Total: {total} ({result_parity})\n"
            f"Gesture confidence: {confidence:.1%}\n\n"
        )

        self.phase = "choose_role"

        if player_won:
            self.status_label.config(
                text="You won the toss! Choose Bat First or Bowl First."
            )

            self.show_notification("TOSS WON!", details + "Choose to bat or bowl first.")

        else:
            cpu_bats_first = random.choice([True, False])

            cpu_choice = (
                "bat first" if cpu_bats_first else "bowl first"
            )

            self.show_notification("TOSS RESULT", details + f"The CPU won and chose to {cpu_choice}.")

            self.start_match(player_bats_first=not cpu_bats_first)

        self.update_controls()

    def player_choose_role(self, player_bats_first):
        if self.phase != "choose_role":
            return

        self.start_match(player_bats_first)

    def start_match(self, player_bats_first):
        self.player_bats_first = player_bats_first
        self.player_score = 0
        self.cpu_score = 0
        self.innings = 1
        self.game_over = False
        self.phase = "game"

        self.cpu.reset()
        self.update_score()
        self.update_innings_label()

        if player_bats_first:
            role_text = "You bat first; the CPU bowls."
        else:
            role_text = "The CPU bats first; you bowl."

        self.status_label.config(
            text=f"Match started! {role_text} Capture your gesture to play."
        )

        self.update_controls()

    def is_player_batting(self):
        if self.innings == 1:
            return self.player_bats_first

        return not self.player_bats_first

    def play_move(self, gesture_class, confidence=None):
        if self.phase != "game" or self.game_over:
            return

        if gesture_class not in range(NUM_CLASSES):
            self.status_label.config(
                text=f"Invalid model class: {gesture_class}"
            )
            return

        player_batting = self.is_player_batting()

        if player_batting:
            cpu_number = self.cpu.choose_bowl_number()
            copied = gesture_class == 0
            batter_number = cpu_number if copied else gesture_class
            bowler_number = cpu_number
            player_number = batter_number
            move_text = (
                f"You copied the CPU's number ({cpu_number})."
                if copied else f"You played {player_number}."
            )
            self.cpu.player_batting_history.append(player_number)
        else:
            player_number = gesture_class
            cpu_number = self.cpu.choose_bat_number()
            copied = cpu_number == 0
            batter_number = player_number if copied else cpu_number
            bowler_number = player_number
            move_text = f"You bowled {player_number}."
            if copied:
                move_text += f" The CPU copied your number ({player_number})."
            else:
                move_text += f" The CPU played {cpu_number}."
            self.cpu.player_bowling_history.append(player_number)

        details = move_text
        if player_batting:
            details += f"\nCPU bowled {cpu_number}."
        if confidence is not None:
            details += f"\nGesture confidence: {confidence:.1%}"

        # A batter's 0 copies the bowler's number and is out only if the bowler also played 0.
        is_out = (bowler_number == 0) if copied else (batter_number == bowler_number)

        if is_out:
            details += (
                "\nOUT! Both sides played 0." if copied
                else "\nOUT! The numbers matched."
            )
            self.status_label.config(text=details)
            self.show_out_animation(
                "PLAYER" if player_batting else "CPU", self.end_innings
            )
            return

        if player_batting:
            runs_scored = player_number
            self.player_score += runs_scored
            details += f"\nYou scored {runs_scored} run(s)."
            scoring_side = "PLAYER"
        else:
            runs_scored = batter_number
            self.cpu_score += runs_scored
            details += f"\nCPU scored {runs_scored} run(s)."
            scoring_side = "CPU"

        self.update_score()
        self.show_run_animation(runs_scored, scoring_side)
        self.status_label.config(text=details)

        if self.innings == 2 and self.target_reached():
            self.end_match()
            return

        self.update_innings_label()
        self.update_controls()

    def target_reached(self):
        if self.innings != 2:
            return False

        if self.is_player_batting():
            return self.player_score > self.cpu_score

        return self.cpu_score > self.player_score

    def end_innings(self):
        if self.innings == 1:
            self.innings = 2

            self.update_score()
            self.update_innings_label()

            if self.is_player_batting():
                next_role = "The CPU will bat in the second innings."
            else:
                next_role = "You will bat in the second innings."

            self.status_label.config(
                text=f"First innings complete. {next_role}"
            )

            self.show_notification("INNINGS BREAK",
                f"First innings complete!\nPlayer: {self.player_score}   CPU: {self.cpu_score}\n{next_role}")

            self.update_controls()

        else:
            self.end_match()

    def end_match(self):
        self.game_over = True
        self.phase = "finished"

        self.update_score()
        self.update_innings_label()

        if self.player_score > self.cpu_score:
            result, color = "YOU WIN!!", "#ffd54a"
        elif self.cpu_score > self.player_score:
            result, color = "YOU LOSE", "#ff6b5e"
        else:
            result, color = "IT'S A TIE", "#8fd3ff"

        summary = (
            f"{result}\n\n"
            f"Player score: {self.player_score}\n"
            f"CPU score: {self.cpu_score}"
        )

        self.status_label.config(text=summary)
        self.update_controls()

        self.play_overlay(
            result,
            f"Player {self.player_score}  -  CPU {self.cpu_score}",
            color, 2600, pulse=True,
        )

    def update_score(self):
        self.score_label.config(
            text=f"Player: {self.player_score}     CPU: {self.cpu_score}"
        )

    def update_innings_label(self):
        if self.phase == "toss":
            text = "Waiting for toss"
        elif self.phase == "choose_role":
            text = "Toss complete — choose your role"
        elif self.phase == "finished":
            text = "Match finished"
        else:
            if self.innings == 1:
                batting = (
                    "Player batting"
                    if self.player_bats_first
                    else "CPU batting"
                )
            else:
                batting = (
                    "CPU batting"
                    if self.player_bats_first
                    else "Player batting"
                )

            if self.innings == 1:
                target_text = "First innings"
            else:
                target_text = (
                    f"Target: {max(self.player_score, self.cpu_score) + 1}"
                )

            text = (
                f"Innings {self.innings} — {batting} — {target_text}"
            )

        self.innings_label.config(text=text)

    def new_game(self):
        self.clear_run_animation()
        self.clear_overlay()
        self.busy = False

        self.capture_sequence += 1
        self.capturing = False
        self.capture_samples.clear()

        self.phase = "toss"
        self.selected_parity = None
        self.player_bats_first = None
        self.innings = 1

        self.player_score = 0
        self.cpu_score = 0
        self.game_over = False

        self.cpu.reset()

        self.status_label.config(
            text="TOSS: Choose Odd or Even, then capture your number."
        )

        self.update_score()
        self.update_innings_label()
        self.update_controls()

    def close_app(self):
        self.clear_run_animation()
        self.clear_overlay()

        self.capturing = False
        self.camera_running = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # Let any in-flight prediction finish before closing MediaPipe.
        self.prediction_executor.shutdown(wait=True)
        close_model = getattr(self.model, "close", None)
        if callable(close_model):
            try:
                close_model()
            except Exception:
                pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = HandCricket(root)
    root.mainloop()