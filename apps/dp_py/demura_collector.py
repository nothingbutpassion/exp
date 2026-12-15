import os
import sys
import time
import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QLabel, QWidget

from chessboard_calibrator import generate_chessboard_image

CAMERA_INDEX = 1
PRJ_W, PRJ_H = 1920, 1080
CELL_W, CELL_H = 320, 270
ANCHOR_LEVELS = [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 255]
CHANNEL_INDEX = {"b": 0, "g": 1, "r": 2}    # BGR

class DisplayHelper:
    def __init__(self):
        # create windows for projector screens
        self.app = QApplication(sys.argv)
        screens = self.app.screens()
        for i, s in enumerate(screens):
            geo = s.geometry()
            dpr = s.devicePixelRatio()
            print(f"screen {i}: geometry={geo}, dpr={dpr}, physical w/h={geo.width()*dpr:.0f} x {geo.height()*dpr:.0f}")
        screens = screens[1:]
        screens.sort(key=lambda s: s.geometry().x())
        wins = [QWidget() for _ in screens]
        labels = [QLabel(win) for win in wins]
        for screen, win, label in zip(screens, wins, labels):
            win.setScreen(screen)
            win.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
            QShortcut(QKeySequence(Qt.Key.Key_Escape), win, activated=self.on_esc) # ESC to quit
            win.setGeometry(screen.geometry())
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.wins = wins
        self.labels = labels
        self.exit = False

    def show_images(self, images):
        for win, label, image in zip(self.wins, self.labels, images):
            h, w, c = image.shape
            bytes_per_line = c * w
            q_img = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
            pixmap = QPixmap.fromImage(q_img)
            label.setPixmap(pixmap)
            label.show()
            win.show()
        self.app.processEvents()

    def wait(self, seconds):
        # keep the event loop alive so the projector windows can repaint
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.app.processEvents()
            time.sleep(0.01)

    def on_esc(self):
        self.exit = True

    def should_exit(self):
        return self.exit

    def release(self, ret_code=0):
        self.app.exit(ret_code)


def open_capture(index, w, h):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"can't open camera {index}")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if w >= 1920 or h >= 1080:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    return cap


def grab_images(display, capture, images, frames=5, settle=0.6, interval=0.05):
    # project pattern and let the projector settle before grabbing frames
    display.show_images(images)
    display.wait(settle)
    for _ in range(3):
        capture.grab()
    acc = None
    for _ in range(frames):
        ok, img = capture.read()
        if not ok:
            print("can't grab image")
            return None
        acc = img.astype(np.float32) if acc is None else acc + img
        display.wait(interval)
    return np.clip(np.rint(acc/frames), 0, 255).astype(np.uint8)


def make_field(kind, level=0):
    img = np.zeros((PRJ_H, PRJ_W, 3), dtype=np.uint8)
    if kind == "l":
        img[:, :] = level
    elif kind in CHANNEL_INDEX:
        img[:, :, CHANNEL_INDEX[kind]] = level
    return img

def make_images():
    kinds = ["l", "r", "g", "b"]
    images = {"chessboard": generate_chessboard_image(PRJ_W, PRJ_H, CELL_W, CELL_H)}
    for kind in kinds:
        for level in ANCHOR_LEVELS:
            key = f"{kind}_{level:03d}"
            image = make_field(kind, level)
            images[key] = image
    return images

def save_images(out_dir, images, ext=".bmp"):
    os.makedirs(out_dir, exist_ok=True)
    for key, img in images.items():
        path = os.path.join(out_dir, key + ext)
        if not cv2.imwrite(path, img):
            print(f"can't save {key} to {path}")
            return False
        print(f"save {key} to {path}")
    return True

def collect_mura(out_dir, projector_id, frames=5, ext=".bmp", anchors=ANCHOR_LEVELS):
    display = DisplayHelper()
    capture = open_capture(CAMERA_INDEX, PRJ_W, PRJ_H)
    if capture is None:
        display.release(1)
        return False

    black_image = make_field("l", 0)
    images = make_images()
    captures = {}
    for kind, image in images:
        if display.should_exit():
            print("cancelled")
            break

        pair = [image, black_image] if projector_id == 1 else [black_image, image]
        grabbed = grab_images(display, capture, pair, frames=frames)
        if grabbed is None:
            break
        captures[kind] = grabbed

    capture.release()
    display.release()
    return save_images(out_dir, captures, ext)
