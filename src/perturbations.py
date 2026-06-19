import cv2
import numpy as np


def identity(frames, alpha=None):
    return frames


def gaussian_noise(frames, sigma, rng=None):
    """Аддитивный гауссовский шум, sigma задан в долях единичной яркости."""
    if sigma <= 0:
        return frames
    rng = rng if rng is not None else np.random.default_rng(42)
    noise = rng.normal(0.0, float(sigma), size=frames.shape).astype(np.float32)
    return np.clip(frames + noise, 0.0, 1.0)


def gaussian_blur(frames, sigma_px):
    """Гауссовское размытие с sigma в пикселях (расфокусировка / motion blur)."""
    if sigma_px <= 0:
        return frames
    out = np.empty_like(frames)
    for i in range(frames.shape[0]):
        out[i] = cv2.GaussianBlur(frames[i], (0, 0), float(sigma_px))
    return out


def brightness(frames, delta):
    """Аддитивный сдвиг яркости в долях единичной яркости."""
    if delta == 0:
        return frames
    return np.clip(frames + float(delta), 0.0, 1.0)


def jpeg(frames, quality):
    """JPEG-перекодирование. quality in [1, 100]."""
    q = int(quality)
    out = np.empty_like(frames)
    for i in range(frames.shape[0]):
        img = (np.clip(frames[i], 0, 1) * 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out[i] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return out


def downscale(frames, factor):
    """Понижение разрешения в factor раз и обратный апсэмплинг до исходного."""
    f = int(factor)
    if f <= 1:
        return frames
    T, H, W, _ = frames.shape
    out = np.empty_like(frames)
    for i in range(T):
        small = cv2.resize(frames[i], (max(W // f, 1), max(H // f, 1)),
                           interpolation=cv2.INTER_AREA)
        out[i] = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return out


def hflip(frames, alpha=1):
    """Горизонтальное отражение. alpha=1 - отразить, 0 - identity."""
    if int(alpha) == 0:
        return frames
    return np.ascontiguousarray(frames[:, :, ::-1, :])


FAMILIES = {
    "noise": {
        "fn": gaussian_noise,
        "alphas": [0.0, 0.01, 0.025, 0.05, 0.10, 0.20],
        "identity_alpha": 0.0,
    },
    "blur": {
        "fn": gaussian_blur,
        "alphas": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
        "identity_alpha": 0.0,
    },
    "brightness": {
        "fn": brightness,
        "alphas": [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4],
        "identity_alpha": 0.0,
    },
    "jpeg": {
        "fn": jpeg,
        "alphas": [100, 90, 70, 50, 30, 10],
        "identity_alpha": 100,
    },
    "downscale": {
        "fn": downscale,
        "alphas": [1, 2, 4, 8],
        "identity_alpha": 1,
    },
    "hflip": {
        "fn": hflip,
        "alphas": [0, 1],
        "identity_alpha": 0,
    },
}
