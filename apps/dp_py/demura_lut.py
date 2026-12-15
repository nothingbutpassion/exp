import os
import sys
import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap, QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QLabel, QWidget

PRJ_W, PRJ_H        = 1920, 1080
X_CELLS, Y_CELLS    = 16, 9
CELL_W, CELL_H      = PRJ_W // X_CELLS, PRJ_H // Y_CELLS
GRAY_LEVELS         = [0, 16, 32, 48, 56, 64, 72, 80, 96, 112, 120, 128, 160, 192, 224, 255]
BLOCK               = 15
D_LUT               = 33
TARGET_GAMMA        = 2.2
MIN_SLOPE           = 1e-4

class DisplayHelper:
    def __init__(self):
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

def mean_images(paths):
    images = [cv2.imread(p) for p in paths]
    if len(images) == 1:
        return images[0]
    images = np.array(images)   # shape: N, H, W, C
    mean = images.mean(axis=0)  # shape: H, W, C
    return mean.astype(np.uint8)

def merge_images(dir, kind_names):
    meraged = {}
    for kind, names in kind_names.items():
        if kind == "C":
            paths = [os.path.join(dir, name) for name in names] 
            meraged[kind] = mean_images(paths)
            print(f"{kind} meraged: {paths}")
            continue
        for g in GRAY_LEVELS:
            key = f"{kind}{g:03d}"
            paths = [os.path.join(dir, name) for name in names if name.startswith(key)]
            meraged[key] = mean_images(paths)
            print(f"{key} meraged: {paths}")
    return meraged
    
def load_images(dir, ext=".JPG", rgb=False):
    file_names = os.listdir(dir)
    kind_names = {k : [] for k in ("C", "W", "R", "G", "B")}
    for name in file_names:
        key = name[:1]
        if key in kind_names:
            kind_names[key] += [ name ]
    merged = merge_images(dir, kind_names)
    if rgb:
        for k, img in merged.items():
            merged[k] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return merged

def save_images(dir, images, ext=".bmp"):
    os.makedirs(dir, exist_ok=True)
    for key, image in images.items():
        path = os.path.join(dir, key + ext)
        ok = cv2.imwrite(path, image)
        print(f"save {path}: finished={ok}")

def find_chessboard_corners(image, pattern_size):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCornersSB(gray, pattern_size)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return ret, corners

def compute_homography(captured_img, cell_w, cell_h, x_cells, y_cells):
    H = None
    found, corners = find_chessboard_corners(captured_img, (x_cells-1, y_cells-1))
    if found:
        # ensure corners are ordered from top-left to bottom-right
        grid = corners.reshape(y_cells-1, x_cells-1, 2)
        if grid[0, 0, 0] > grid[0, -1, 0]:      # first row starts from right
            grid = np.flip(grid, axis=1)        # flip horizontally
        if grid[0, 0, 1] > grid[-1, 0, 1]:      # first column starts from bottom
            grid = np.flip(grid, axis=0)        # flip vertically
        corners = grid.reshape(-1, 2)
        src = np.array([(j*cell_w-0.5, i*cell_h-0.5) for i in range(1, y_cells) for j in range(1, x_cells)])
        H, _ = cv2.findHomography(src, corners)
    return H

def warp_images(images):
    warped = {}
    H = compute_homography(images["C"], CELL_W, CELL_H, X_CELLS, Y_CELLS)
    for key, image in images.items():
        img = cv2.warpPerspective(image, H, dsize=(PRJ_W, PRJ_H), flags=cv2.WARP_INVERSE_MAP)
        warped[key] = img
    return warped

def preprocess(images):
    processed = {}
    for key, image in images.items():
        image = cv2.medianBlur(image, 3)                                    # shape: H, W, C
        image = image.reshape(PRJ_H//BLOCK, BLOCK, PRJ_W//BLOCK, BLOCK, -1) # shape: H/B, B, W/B, B C
        image = image.mean(axis=(1, 3))                                     # shape: H/B, W/B, C
        processed[key] = image
    return processed

def kind_response(reponse):
    kinds = ("W", "R", "G", "B")
    result = {}
    for kind in kinds:
        data = []
        for g in GRAY_LEVELS:
            key = f"{kind}{g:03d}"
            data += [reponse[key]]
        data = np.array(data)               # shape: N, H, W, 3
        result[kind] = data
    return result

def median_smooth_1d(y, k=3):
    y = np.asarray(y, dtype=np.float64)
    half = k // 2
    out = y.copy()
    for i in range(len(y)):
        lo = max(0, i - half)
        hi = min(len(y), i + half + 1)
        out[i] = np.median(y[lo:hi])
    return out

def make_monotonic(y, min_slope=0.0):
    y = np.asarray(y, dtype=np.float64).copy()
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + min_slope)
    return y

def clean_response(measured):
    y = median_smooth_1d(measured, k=3)
    y[0] = measured[0]
    y[-1] = measured[-1]
    y = make_monotonic(y, min_slope=MIN_SLOPE)
    return y

def target_curve(g, L):
    # g.shape: D_LUT
    # L.shape: N, H, W, 3 -> 3, 1
    target_black = np.percentile(L[0],  50, axis=(0, 1))[:, None]
    target_white = np.percentile(L[-1], 50, axis=(0, 1))[:, None]
    x = np.clip(g, 0.0, 1.0)
    # shape: (3, 1) x D_LUT -> 3, D_LUT
    return target_black + (target_white - target_black) * np.power(x, TARGET_GAMMA)

def target_curve2(g_query, L):
    # g_query.shape: D_LUT
    # L.shape: N, H, W, 3 -> N, 3
    target_L = np.percentile(L, 50, axis=(1, 2))
    g_norm  = np.array(GRAY_LEVELS, dtype=np.float32) / 255.0
    target_fit = []
    for ch in range(3):
        target_l = median_smooth_1d(target_L[..., ch])
        target = np.interp(g_query,  g_norm,  target_l) 
        target_fit += [ target ]
    # shape: 3, D_LUT
    return np.array(target_fit)

def target_curve3(g_query, L):
    # g_query.shape: D_LUT
    # L.shape: N, H, W, 3 -> N
    target_L = np.mean(L, axis=(1, 2, 3))
    target_L = median_smooth_1d(target_L)
    g_norm  = np.array(GRAY_LEVELS, dtype=np.float32) / 255.0
    target = np.interp(g_query,  g_norm,  target_L)
    # shape: 3, D_LUT
    return np.array([target, target, target])


def build_demura_lut(L):
    """
    L: [N, H, W, 3]
    return:
        lut: [D, H, W, 3], float32, range: [0, 1]
    """
    n, h, w, c = L.shape
    assert(n == len(GRAY_LEVELS))
    # shape: N
    g_norm  = np.array(GRAY_LEVELS, dtype=np.float32) / 255.0
    g_query = np.linspace(0.0, 1.0, D_LUT, dtype=np.float32)
    # shape: 3, D_LUT
    target_L = target_curve3(g_query, L)
    lut = np.empty((D_LUT, h, w, c), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            for ch in range(c):
                l = clean_response(L[:, y, x, ch])
                # foward:  fitted_L = np.interp(g_query, g_norm, l)
                # inverse：g_comp = np.interp(target_L, l, g) 
                g_comp = np.interp(target_L[ch], l, g_norm, left = g_norm[0], right = g_norm[-1])
                lut[:, y, x, ch] = g_comp
        print(f"build demura lut line {y+1:02d}")
    lut = np.clip(lut, 0.0, 1.0)
    lut = np.ascontiguousarray(lut, dtype=np.float32)
    return lut

def spatial_filter_lut(lut, sigma=1.2):
    out = np.empty_like(lut)
    for d in range(lut.shape[0]):
        for ch in range(3):
            out[d, ..., ch] = cv2.GaussianBlur(lut[d, ..., ch], (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(out, 0.0, 1.0).astype(np.float32)

def test_preprocess():    
    samples = load_images(r"D:\ws\data\demura\20161209\jpg")
    save_images(r"D:\ws\data\demura\20161209\cap", samples)
    captures = load_images(r"D:\ws\data\demura\20161209\cap")
    warped = warp_images(captures)
    save_images(r"D:\ws\data\demura\20161209\warp", warped)
    warped = load_images(r"D:\ws\data\demura\20161209\warp", rgb=False)
    response = preprocess(warped)
    save_images(r"D:\ws\data\demura\20161209\response", response)

def test_calibration():
    warped = load_images(r"D:\ws\data\demura\20161209\warp", rgb=True)
    response = preprocess(warped)
    L = kind_response(response)["W"]

    # L = np.array([kind_response(response)["R"][..., 0], kind_response(response)["G"][..., 1], kind_response(response)["B"][..., 2]])
    # L = L.transpose(1, 2, 3, 0)

    print("build demura lut ...")
    lut = build_demura_lut(L)

    print("spatial filter lut ...")
    lut = spatial_filter_lut(lut)
    D, H, W, C = lut.shape
    # lut.tofile(f"D:/ws/data/demura_lut_{D}x{H}x{W}_rgb32f.bin")

    display = DisplayHelper()
    for gray in [32, 64, 96, 128, 160, 192, 255]:
        if display.should_exit():
            break

        # shape: H, W, 3
        x = np.full((H, W, 3), gray)

        g = (D_LUT-1)*gray/255
        l = int(g)
        u = min(l+1, D_LUT-1)
        w = g - l
        xt = np.array(255*(1 - w)*lut[l] + 255*w*lut[u], np.uint8)
        
        src = cv2.resize(x.astype(np.uint8), (PRJ_W, PRJ_H))
        dst = cv2.resize(xt.astype(np.uint8), (PRJ_W, PRJ_H))

        img = np.zeros_like(src)
        img[:, :PRJ_W//2] = src[:, :PRJ_W//2]
        img[:, PRJ_W//2:] = dst[:, PRJ_W//2:]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # cv2.imwrite(f"C:/Users/Hao.Yu36/Desktop/misc/demura_{gray:03d}.bmp", img)
        print(f"gray level: {gray}")
        display.show_images([img])
        display.wait(3)






