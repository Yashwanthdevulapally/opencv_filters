import io
import json
from typing import Dict, Any

import cv2
import numpy as np
from flask import Flask, request, render_template, send_file, abort

app = Flask(__name__)


def read_image(file_storage) -> np.ndarray:
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def to_png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Encoding failed")
    return buf.tobytes()


# ---------- helpers ----------
def clamp(v, a, b):
    return max(a, min(b, v))


def ensure_uint8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def bgr_to_lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)


def lab_to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_LAB2BGR)


# ---------- filters ----------
def f_grayscale(img, p):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def f_blur(img, p):
    k = int(p.get("ksize", 5)) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


def f_median(img, p):
    k = int(p.get("ksize", 5)) | 1
    return cv2.medianBlur(img, k)


def f_bilateral(img, p):
    d = int(p.get("diameter", 9))
    sc = float(p.get("sigma_color", 75))
    ss = float(p.get("sigma_space", 75))
    return cv2.bilateralFilter(img, d, sc, ss)


def f_sharpen(img, p):
    amount = float(p.get("amount", 1.0))
    kernel = np.array([[0, -1, 0],
                       [-1, 5 + amount, -1],
                       [0, -1, 0]], dtype=np.float32)
    out = cv2.filter2D(img, -1, kernel)
    return ensure_uint8(out)


def f_unsharp(img, p):
    strength = float(p.get("strength", 1.5))
    sigma = float(p.get("sigma", 1.0))
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(img, 1 + strength, blurred, -strength, 0)
    return ensure_uint8(out)


def f_canny(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t1 = float(p.get("t1", 100))
    t2 = float(p.get("t2", 200))
    edges = cv2.Canny(gray, t1, t2)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def f_sobel(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = int(p.get("ksize", 3)) | 1
    sx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=k)
    sy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=k)
    mag = cv2.magnitude(sx.astype(np.float32), sy.astype(np.float32))
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(mag.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def f_laplacian(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = int(p.get("ksize", 3)) | 1
    lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=k)
    lap = cv2.convertScaleAbs(lap)
    return cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR)


def f_emboss(img, p):
    kernel = np.array([[-2, -1, 0],
                       [-1, 1, 1],
                       [0, 1, 2]], dtype=np.float32)
    out = cv2.filter2D(img, -1, kernel) + 128
    return ensure_uint8(out)


def f_sepia(img, p):
    m = np.array([[0.272, 0.534, 0.131],
                  [0.349, 0.686, 0.168],
                  [0.393, 0.769, 0.189]])
    out = img.dot(m.T)
    return ensure_uint8(out)


def f_invert(img, p):
    return 255 - img


def f_clahe(img, p):
    clip = float(p.get("clip", 2.0))
    tile = int(p.get("tile", 8))
    lab = bgr_to_lab(img)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return lab_to_bgr(lab2)


def f_hsv_adjust(img, p):
    h_shift = float(p.get("h_shift", 0.0))   # degrees
    s_mult  = float(p.get("s_mult", 1.0))
    v_mult  = float(p.get("v_mult", 1.0))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    h = (h + (h_shift / 2)) % 180  # OpenCV H is [0,180)
    s = np.clip(s * s_mult, 0, 255)
    v = np.clip(v * v_mult, 0, 255)
    out = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_HSV2BGR)


def f_brightness_contrast(img, p):
    alpha = float(p.get("alpha", 1.0))  # contrast
    beta = float(p.get("beta", 0.0))    # brightness
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return out


def f_vignette(img, p):
    strength = float(p.get("strength", 0.6))  # 0..1
    h, w = img.shape[:2]
    xv = cv2.getGaussianKernel(w, w * strength)
    yv = cv2.getGaussianKernel(h, h * strength)
    mask = yv @ xv.T
    mask = mask / mask.max()
    mask = cv2.merge([mask, mask, mask])
    out = img.astype(np.float32) * mask
    return ensure_uint8(out)


def f_cartoon(img, p):
    # edge-preserving smoothing + quantized colors + edges
    num_bilateral = int(p.get("passes", 2))
    color = img.copy()
    for _ in range(num_bilateral):
        color = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)
    # quantize
    levels = int(p.get("levels", 8))
    factor = 255 // max(1, levels)
    color_q = (color // factor) * factor
    # edges
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(edges, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    out = cv2.bitwise_and(color_q, edges)
    return out


def f_threshold(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    method = p.get("method", "otsu")
    if method == "adaptive":
        block = int(p.get("block", 11)) | 1
        C = int(p.get("C", 2))
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, C)
    else:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)


def f_morphology(img, p):
    op = p.get("op", "erode")
    k = int(p.get("ksize", 3)) | 1
    it = int(p.get("iters", 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if op == "dilate":
        m = cv2.dilate(gray, kernel, iterations=it)
    elif op == "open":
        m = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=it)
    elif op == "close":
        m = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=it)
    else:
        m = cv2.erode(gray, kernel, iterations=it)
    return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)


def f_color_quantize(img, p):
    k = int(p.get("k", 8))
    Z = img.reshape((-1, 3)).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    res = centers[labels.flatten()]
    return res.reshape(img.shape)


def f_sketch(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (0, 0), sigmaX=double_or_default(p, "sigma", 15))
    # color dodge: out = base*255/(255 - mix)
    dodge = cv2.divide(gray, 255 - blur, scale=255)
    return cv2.cvtColor(dodge, cv2.COLOR_GRAY2BGR)


def double_or_default(p: Dict[str, Any], key: str, default_v: float) -> float:
    try:
        return float(p.get(key, default_v))
    except:
        return default_v


# ---------- presets (multi-step looks) ----------
def preset_teal_orange(img, p):
    # teal in shadows, orange in highlights + mild contrast + unsharp
    lab = bgr_to_lab(img)
    l, a, b = cv2.split(lab)
    l2 = cv2.equalizeHist(l)
    lab2 = cv2.merge([l2, a, b])
    base = lab_to_bgr(lab2)
    # cool shadows, warm highs via HSV push
    cool = f_hsv_adjust(base, {"h_shift": -10, "s_mult": 1.1, "v_mult": 1.0})
    warm = f_sepia(cool, {})
    out = f_unsharp(warm, {"strength": 0.6, "sigma": 1.2})
    return out


def preset_warm(img, p):
    return f_hsv_adjust(img, {"h_shift": 8, "s_mult": 1.15, "v_mult": 1.05})


def preset_cool(img, p):
    return f_hsv_adjust(img, {"h_shift": -8, "s_mult": 1.1, "v_mult": 1.0})


def preset_hdrish(img, p):
    c = f_clahe(img, {"clip": 2.5, "tile": 8})
    return f_unsharp(c, {"strength": 0.8, "sigma": 1.0})


FILTERS = {
    "grayscale": f_grayscale,
    "blur": f_blur,
    "median": f_median,
    "bilateral": f_bilateral,
    "sharpen": f_sharpen,
    "unsharp": f_unsharp,
    "canny": f_canny,
    "sobel": f_sobel,
    "laplacian": f_laplacian,
    "emboss": f_emboss,
    "sepia": f_sepia,
    "invert": f_invert,
    "clahe": f_clahe,
    "hsv": f_hsv_adjust,
    "brightness_contrast": f_brightness_contrast,
    "vignette": f_vignette,
    "cartoon": f_cartoon,
    "threshold": f_threshold,
    "morphology": f_morphology,
    "color_quantize": f_color_quantize,
    "sketch": f_sketch,

    # presets
    "preset_teal_orange": preset_teal_orange,
    "preset_warm": preset_warm,
    "preset_cool": preset_cool,
    "preset_hdrish": preset_hdrish,
}


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/process")
def process():
    if "image" not in request.files:
        abort(400, "No image uploaded")
    image_file = request.files["image"]
    img = read_image(image_file)

    try:
        params = json.loads(request.form.get("params", "{}"))
    except Exception:
        params = {}

    name = request.form.get("filter", "grayscale")
    func = FILTERS.get(name)
    if func is None:
        abort(400, f"Unknown filter: {name}")

    out = func(img, params)  # may be 1 or 3 channel
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    png_bytes = to_png_bytes(out)
    return send_file(io.BytesIO(png_bytes), mimetype="image/png")
    

if __name__ == "__main__":
    app.run(debug=True)
