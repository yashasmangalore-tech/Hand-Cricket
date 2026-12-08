# Hand Cricket

Play hand cricket against the computer using your actual hand. There are no number keys and no mouse clicks for your shots: you show a gesture to the webcam, the game reads it, and that's your number.

We built this for our Signals and Systems course project. It started as "can we count fingers with a webcam?" and slowly turned into a full game with a toss, two innings, a CPU opponent that watches how you play, and a few animations because why not.

<!-- Add a screenshot or GIF at docs/gameplay.png, then uncomment the next line. -->
<!-- ![Gameplay](docs/gameplay.png) -->

## How it works

1. The webcam feed is shown in a Tkinter window with a green box in the middle.
2. Whatever is inside the box gets cropped out and handed to a gesture recogniser.
3. The recogniser returns a number from 0 to 6, plus a confidence.
4. The game logic uses that number as your batting or bowling move and the CPU replies.

There are three recognition modes, and you can switch between them with one setting:

- **CNN**: a small convolutional network we trained in PyTorch. The crop is converted to grayscale, the background is removed with an Otsu threshold mask, and it is resized to 64x64 before going into the network. It always gives an answer, even when the box is empty.
- **MediaPipe landmarks**: Google's Hand Landmarker finds 21 points on the hand, and a few lines of geometry decide which fingers are extended. No training involved.
- **Hybrid**: MediaPipe first checks that a hand is actually in the box. If it isn't, the frame is ignored and the game says "Hand not detected". If it is, our CNN looks at the masked crop and names the number.

Classes are `0` = fist, `1` to `5` = that many fingers up, and `6` = thumb out with the other fingers folded.

## The game

Normal hand cricket rules, with one twist that took us longer to get right than we'd like to admit.

- **Toss:** pick odd or even, show a number, and the CPU shows one too. If the sum matches your choice you pick bat or bowl. Otherwise the CPU chooses.
- **Innings:** two innings, roles swap. The batter scores the number they play. If the batter and bowler play the same number, the batter is out.
- **Chasing:** the second innings ends when the batter is out or passes the target.
- **The zero rule:** when you are batting, a `0` copies the bowler's number instead of scoring zero. You are only out if the bowler also played `0`. So if you play `0` and the CPU bowls 2, you get 2 runs. If both play `0`, you're out. The CPU follows the same rule when it bats.
- **Toss numbers:** during the toss, `0` is just zero.

**The CPU** isn't random. It remembers your last 8 batting and bowling numbers. When it bowls, it leans toward numbers you've been batting. When it bats, it leans away from numbers you've been bowling. It is still a weighted dice roll, so you can't read it perfectly, but if you always play 4 you will notice.

## Setup

We developed this on Windows 10/11 with PowerShell and Python 3.12.10. Other systems should work but we haven't tried them. If pip can't find a MediaPipe build for your Python version, use 3.12.

```powershell
git clone <your-repo-url>
cd hand-cricket

python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install PyTorch first, using the command from the selector at https://pytorch.org that matches your machine. We trained on an RTX 4060 with the CUDA 12.6 build. CPU-only PyTorch works for playing the game, just slowly for training. Then:

```powershell
pip install -r requirements.txt
python download_model.py
```

`download_model.py` fetches MediaPipe's `hand_landmarker.task` model file (a few MB) into the project folder. The trained CNN weights, `finger_model.pt`, are already in the repo.

MediaPipe installs its own build of OpenCV (`opencv-contrib-python`). Don't install plain `opencv-python` in the same environment, the two fight over the same module name.

If you get `DLL load failed` on Windows, install the Microsoft Visual C++ Redistributable (x64) and try again.

## Running it

```powershell
python hand_cricket_game.py
```

1. Click **Start Camera**.
2. Pick **Odd** or **Even** for the toss.
3. Press **Space** (or click the capture button) and hold your gesture inside the box. The game averages about half a second of frames, so a steady hand matters more than a fast one.
4. Keep playing. Press **Space** for every ball.

The box turns red and the label says "Hand not detected" when nothing hand-like is inside it.

### Choosing the recogniser

At the top of `hand_cricket_game.py`:

```python
RECOGNIZER = "hybrid"   # "cnn", "landmarks" or "hybrid"
```

- `"cnn"` needs PyTorch and `finger_model.pt`.
- `"landmarks"` needs MediaPipe and `hand_landmarker.task`.
- `"hybrid"` needs both sets.

What each mode is good and bad at:

- **CNN only:** it always gives an answer, even when the box is empty, so it will happily read a number off a background object.
- **Landmarks:** needs no training data and doesn't care about the background, but it struggles with a closed fist.
- **Hybrid:** MediaPipe vetoes empty frames, so background objects are much less of a problem. The catch is that a fist MediaPipe can't see counts as "no hand".

### Tuning and testing tools

- `python test_landmarks.py` shows the MediaPipe landmarks on your hand, the finger and thumb measurements, and the resulting class. Two sliders let you adjust the thresholds live. If the CNN is available it also shows its answer next to the landmark answer and prints how often they agreed when you quit.
- `python test_webcam.py` shows what the CNN is actually fed: the skin mask view, the model input at 64x64, and its predictions. Handy when the CNN is misreading you and you want to see why.

## Training your own model

The dataset is not in this repo. We used a Kaggle finger-counting image set (class folders `0` to `6`) plus our own webcam captures.

Expected folders next to the scripts:

```
dataset/    Kaggle training images, dataset/0 ... dataset/6
testset/    Kaggle test images, used only for the final report
mydata/     your own captures (optional)
mytest/     your own held-out captures (optional, used to pick the best epoch)
```

Steps:

```powershell
python collect_hand_dataset.py       # 0-6 pick a class, S saves, T switches mydata/mytest, M toggles the mask
python mirror_training_images.py     # adds a flipped copy of every image in mydata/ -> mydata_mirrored/
python train_torch_corrected.py      # trains and writes finger_model.pt
```

A few details about the training run:

- **Model:** three conv blocks (32, 64, 128 filters with ReLU, batch norm and max pooling), then a 128-unit dense layer with dropout 0.4 and 7 outputs. About 0.68 million parameters.
- **Optimiser:** AdamW, learning rate 1e-3 (halved when validation stalls), batch size 64, up to 30 epochs with early stopping.
- **Data:** up to 1500 Kaggle images per class, plus our own images mirrored and repeated three times per epoch. Augmentation (rotation, shift, zoom, brightness and contrast) runs on the GPU.
- **Model selection:** if `mytest/` has images, it picks the best epoch. If not, it holds out 20% of the Kaggle data. The Kaggle test set never influences which epoch is kept.

## Results

These are for the CNN alone. They come from our final training run, which had no `mytest/` set, so epochs were picked on a Kaggle validation split:

| | Accuracy |
|---|---|
| Best epoch (28) on the Kaggle validation split | 93.83% |
| Kaggle test set (92,742 images, never used for selection) | 88.62% |

Per class on the Kaggle test set:

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Accuracy | 99.4% | 67.9% | 89.6% | 92.1% | 86.3% | 95.3% | 94.8% |

Two honest notes about these numbers:

- Class 1 is clearly our weak spot. The Kaggle test 1s look different from the 1s the model trained on, and one raised finger is a small shape at 64x64.
- Roughly 89% of the training images were our own webcam captures, so the Kaggle score doesn't tell you how well it will do on a stranger's hand in your living room. That depends a lot on lighting.

## Known problems

- **Lighting matters.** Dim or uneven light hurts both recognisers. The CNN's mask gets blotchy, and MediaPipe starts missing the hand. A lamp facing your hand and a plain dark background make a big difference.
- **Fists are the hardest gesture for MediaPipe.** It looks for a palm first, and a closed fist hides the palm. This affects landmarks mode and hybrid mode (hybrid relies on MediaPipe to say a hand is present). If `0` keeps showing "Hand not detected", hold the fist closer and keep your wrist in the box.
- **The CNN can be fooled by background objects.** The Otsu mask keeps whatever is bright, not just your hand. Hybrid mode helps because MediaPipe has to see a real hand first, but the CNN still looks at the masked crop of the whole box.
- **One hand only.**

## Things we tried that didn't work

We spent a while on a skin-colour mask (keep only skin-coloured pixels, black out everything else) as a replacement for the Otsu mask. In practice the mask also grabbed beige walls and parts of the forearm, and it clipped shadowed fingers. Accuracy didn't improve, so it is not the default. The code is still in `hand_cricket_game.py` (`MASK_MODE = "skin"`) in case you want to try it with your own lighting.

## Project layout

```
hand_cricket_game.py          the game (Tkinter UI, game rules, CPU opponent)
landmark_recognizer.py        MediaPipe landmarks -> class 0-6
model_def.py                  the CNN architecture
train_torch_corrected.py      training script
collect_hand_dataset.py       webcam capture tool for your own images
mirror_training_images.py     adds mirrored copies of your own images
test_landmarks.py             live viewer and tuner for the landmark recogniser
test_webcam.py                live viewer for the CNN input and predictions
download_model.py             downloads MediaPipe's hand_landmarker.task
finger_model.pt               trained CNN weights
hand_cricket_stadium_bg.png   background image used by the game
requirements.txt
```

## Built with

Python 3.12, PyTorch, OpenCV, MediaPipe, Tkinter and Pillow.

Thanks to the people who published the Kaggle dataset we trained on, and to the MediaPipe team for the Hand Landmarker model.

## Report

[Project Report Link](SNS_proj_report.docx)

## Authors

Yashas Premanand M

Riva Parekh

Sidhanth Nittoor Karanth

Aadithya M L

## License

MIT, see [LICENSE](LICENSE).
