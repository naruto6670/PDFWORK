"""Image preprocessing pipeline: gentle deskew and white-background / black-text enhancement."""

from __future__ import annotations

import cv2
import numpy as np

from pdfwork.config import WhitenMode


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def whiten_page(image: np.ndarray, mode: WhitenMode = "auto") -> np.ndarray:
    """Remove scan grayness/shadows and produce a clean white background with crisp black strokes.

    Uses illumination normalization (morphological closing background estimation + division)
    followed by smooth tonal curve stretching so mathematical sub/superscripts and thin CJK
    strokes retain clean anti-aliased edges rather than jagged 1-bit binarization.

    Input can be grayscale (H, W) or RGB/RGBA (H, W, C). Returns an image with matching channel
    layout (3-channel RGB if input had 3 or 4 channels, 2D grayscale if input was 2D).
    """
    if mode == "off":
        if image.ndim == 3 and image.shape[2] == 4:
            return image[:, :, :3].copy()
        return image.copy()

    gray = _to_gray(image)
    h, w = gray.shape[:2]

    # Estimate smoothly varying paper background on a 1/4-resolution copy for speed.
    scale = 4 if min(h, w) >= 400 else 2 if min(h, w) >= 160 else 1
    small_w = max(16, w // scale)
    small_h = max(16, h // scale)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Kernel wide enough to bridge text strokes & formulas (~56-64px at full res).
    k_size = max(7, int(round(min(small_h, small_w) * 0.032)) | 1)
    k_size = min(k_size, 31)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    blur_k = max(9, (k_size * 2 - 1) | 1)
    bg_small = cv2.GaussianBlur(bg_small, (blur_k, blur_k), 0)

    # Prevent huge solid-black illustrations/banners from pulling the background model too dark.
    p85 = float(np.percentile(small, 85))
    bg_floor = max(40.0, min(95.0, p85 * 0.55))
    bg_small = np.maximum(bg_small.astype(np.float32), bg_floor)

    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0.0, 255.0)

    if mode == "strong":
        # Light bilateral/median-like noise suppression on bright paper grain while preserving strokes.
        norm_u8 = norm.astype(np.uint8)
        denoised = cv2.medianBlur(norm_u8, 3)
        # Only apply denoising to bright background pixels so fine punctuation/subscripts stay intact.
        bg_mask = norm_u8 > 195
        norm = np.where(bg_mask, denoised.astype(np.float32), norm)
        white_pt = 216.0
        black_pt = 72.0
        gamma = 1.45
    else:  # "auto"
        white_pt = 230.0
        black_pt = 48.0
        gamma = 1.25

    t = np.clip((norm - black_pt) / max(white_pt - black_pt, 1.0), 0.0, 1.0)
    enhanced = np.clip(np.power(t, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)

    if image.ndim == 2:
        return enhanced
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _projection_score(binary_inv: np.ndarray, angle: float) -> float:
    """Measure horizontal text-line sharpness after rotating by ``angle`` degrees."""
    if abs(angle) < 1e-6:
        rotated = binary_inv
    else:
        h, w = binary_inv.shape[:2]
        center = (w * 0.5, h * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            binary_inv,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    row_sums = rotated.sum(axis=1, dtype=np.float64)
    diffs = np.diff(row_sums)
    return float(np.dot(diffs, diffs))


def estimate_skew_angle(
    image: np.ndarray,
    min_angle: float = 0.4,
    max_angle: float = 12.0,
) -> float:
    """Estimate page skew angle in degrees (positive = counter-clockwise correction needed).

    Uses horizontal projection profile sharpness on a downsampled inverted text mask.
    Returns ``0.0`` if the estimated tilt is outside ``[min_angle, max_angle]`` or does not
    meaningfully improve horizontal line alignment compared to ``0.0°``.
    """
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    if h < 60 or w < 60:
        return 0.0

    # Downsample so width is ~600px for fast evaluation.
    target_w = 600
    if w > target_w:
        scale = target_w / float(w)
        small = cv2.resize(gray, (target_w, max(60, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    # Threshold foreground ink as white (255) on black (0).
    _, binary_inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Zero out outer 3% margins to suppress black scanner borders.
    sh, sw = binary_inv.shape[:2]
    my = max(2, int(sh * 0.03))
    mx = max(2, int(sw * 0.03))
    binary_inv[:my, :] = 0
    binary_inv[sh - my :, :] = 0
    binary_inv[:, :mx] = 0
    binary_inv[:, sw - mx :] = 0

    ink_ratio = float(np.count_nonzero(binary_inv)) / float(sh * sw)
    if ink_ratio < 0.002 or ink_ratio > 0.65:
        return 0.0

    score_zero = _projection_score(binary_inv, 0.0)
    if score_zero <= 0.0:
        return 0.0

    # Coarse sweep every 1.0 deg across [-max_angle, +max_angle].
    coarse_angles = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best_angle = 0.0
    best_score = score_zero
    for ang in coarse_angles:
        sc = _projection_score(binary_inv, float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Fine sweep every 0.2 deg around best coarse angle.
    fine_start = max(-max_angle, best_angle - 1.2)
    fine_end = min(max_angle, best_angle + 1.2)
    fine_angles = np.arange(fine_start, fine_end + 0.01, 0.2)
    for ang in fine_angles:
        sc = _projection_score(binary_inv, float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Require meaningful improvement over 0° to avoid rotating already-straight pages.
    if abs(best_angle) < min_angle or best_score < score_zero * 1.06:
        return 0.0

    return round(best_angle, 2)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image around its center by ``angle`` degrees, filling borders with pure white."""
    if abs(angle) < 1e-4:
        return image
    h, w = image.shape[:2]
    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def preprocess_page_image(
    image: np.ndarray,
    whiten_mode: WhitenMode = "auto",
    deskew: bool = True,
) -> tuple[np.ndarray, float]:
    """Run white-background enhancement and optional gentle deskewing.

    Returns ``(processed_image, applied_angle_degrees)``.
    """
    if whiten_mode == "off" and not deskew:
        return whiten_page(image, mode="off"), 0.0
    # Estimate skew on a whitened view so uneven scan shadows do not bias Otsu thresholding.
    cleaned_for_skew = whiten_page(image, mode="auto" if whiten_mode == "off" else whiten_mode)
    angle = estimate_skew_angle(cleaned_for_skew) if deskew else 0.0

    if whiten_mode == "off":
        result = image[:, :, :3].copy() if (image.ndim == 3 and image.shape[2] == 4) else image.copy()
    else:
        result = cleaned_for_skew

    if abs(angle) >= 0.4:
        result = rotate_image(result, angle)

    return result, angle
