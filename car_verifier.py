"""
AI Vehicle Number Plate & Color Verification System
---------------------------------------------------
1. Detects the car's license plate using OpenCV (contours) + Tesseract OCR.
2. Detects the car's body color using OpenCV HSV color analysis.
3. Cross-references the number plate against a CSV database (vehicles.csv)
   to verify the car's color, insurance expiry, PUC expiry, and registration status.
"""

import csv
import os
import re
import sys
from datetime import date, datetime
from difflib import SequenceMatcher

import cv2
import numpy as np
import pytesseract

# Point Tesseract to conda's tessdata folder if TESSDATA_PREFIX is not set
if "TESSDATA_PREFIX" not in os.environ:
    conda_tessdata = os.path.join(sys.prefix, "share", "tessdata")
    if os.path.isdir(conda_tessdata):
        os.environ["TESSDATA_PREFIX"] = conda_tessdata


def score_plate_text(text):
    """Scores OCR output so real plate numbers (mix of letters + digits) win over noise."""
    if len(text) < 4 or len(text) > 12:
        return 0
    has_alpha = any(c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)
    if has_alpha and has_digit:
        return len(text) + 10
    return len(text)


def ocr_plate_crop(gray_image, box):
    """Crops a candidate plate region, tries multiple thresholds, and runs Tesseract OCR."""
    x, y, w, h = box
    img_h, img_w = gray_image.shape[:2]
    # Add small margin or shrink slightly inside frame
    pad_x = max(2, int(w * 0.03))
    pad_y = max(2, int(h * 0.06))
    x1 = max(0, x + pad_x)
    y1 = max(0, y + pad_y)
    x2 = min(img_w, x + w - pad_x)
    y2 = min(img_h, y + h - pad_y)
    plate_crop = gray_image[y1:y2, x1:x2]
    if plate_crop.size == 0:
        plate_crop = gray_image[y : y + h, x : x + w]

    # Normalize height to ~100px for consistent Tesseract accuracy on any photo resolution
    scale = max(1.0, 100.0 / max(1, plate_crop.shape[0]))
    plate_crop = cv2.resize(
        plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    plate_crop = cv2.GaussianBlur(plate_crop, (3, 3), 0)

    # Try Otsu, inverted Otsu (for dark/blue plates), and adaptive threshold
    _, otsu = cv2.threshold(plate_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_inv = cv2.bitwise_not(otsu)
    adaptive = cv2.adaptiveThreshold(
        plate_crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )

    config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    best_text = ""
    best_score = 0

    for variant in (otsu, adaptive, otsu_inv):
        raw_text = pytesseract.image_to_string(variant, config=config)
        cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        s = score_plate_text(cleaned)
        if s > best_score:
            best_score = s
            best_text = cleaned

    return best_text


def find_candidates_canny(gray, img_area):
    """Method 1: Canny edge detection + contour approximation (works well on clear plate borders)."""
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(filtered, 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]

    candidates = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if 4 <= len(approx) <= 6:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h) if h > 0 else 0
            area = w * h
            if 1.8 <= aspect_ratio <= 6.5 and w > 50 and h > 16 and area < 0.25 * img_area:
                candidates.append((x, y, w, h))
    return candidates


def find_candidates_morph(gray, img_area):
    """Method 2: Blackhat + Sobel-X morphological clustering (robust for real car photos)."""
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

    # Highlight vertical edges (characters inside a license plate)
    grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)
    max_val = np.max(grad_x)
    if max_val > 0:
        grad_x = (255 * (grad_x / max_val)).astype("uint8")
    else:
        grad_x = grad_x.astype("uint8")

    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close gaps between characters into a single plate-shaped rectangle
    thresh = cv2.erode(thresh, None, iterations=1)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:25]

    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h) if h > 0 else 0
        area = w * h
        if 1.8 <= aspect_ratio <= 6.5 and w > 50 and h > 16 and area < 0.25 * img_area:
            # Expand slightly to ensure full plate characters are captured
            pad_x = int(w * 0.06)
            pad_y = int(h * 0.12)
            candidates.append((max(0, x - pad_x), max(0, y - pad_y), w + 2 * pad_x, h + 2 * pad_y))
    return candidates


def detect_license_plate(image):
    """
    Finds the license plate in the image and reads its text using OCR.
    Combines Canny contour detection and morphological gradient detection
    so it works on both synthetic and real-world car photos.
    Returns (plate_text, plate_box) where plate_box is (x, y, w, h) in original image coords.
    """
    orig_h, orig_w = image.shape[:2]

    # Resize large photos to 800px width for consistent detection, keep scale to map back
    target_w = 800
    scale = 1.0
    if orig_w > target_w:
        scale = target_w / float(orig_w)
        resized = cv2.resize(image, (target_w, int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = image

    res_h, res_w = resized.shape[:2]
    res_area = res_h * res_w
    res_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    orig_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Gather candidates from both detectors
    candidates = find_candidates_canny(res_gray, res_area) + find_candidates_morph(res_gray, res_area)

    best_text = ""
    best_box = None
    best_score = 0

    for rx, ry, rw, rh in candidates[:20]:
        # Map bounding box back to full-resolution image for sharper OCR
        ox = int(rx / scale)
        oy = int(ry / scale)
        ow = min(orig_w - ox, int(rw / scale))
        oh = min(orig_h - oy, int(rh / scale))

        text = ocr_plate_crop(orig_gray, (ox, oy, ow, oh))
        s = score_plate_text(text)
        if s > best_score:
            best_score = s
            best_text = text
            best_box = (ox, oy, ow, oh)
        if best_score >= 18:  # Strong alphanumeric match (8+ chars with letters & digits)
            break

    return best_text, best_box


def classify_hsv_pixel(h, s, v):
    """Classifies a single HSV pixel (OpenCV scale: H 0-179, S 0-255, V 0-255)."""
    if v < 50:
        return "Black"
    if s < 45 and v > 180:
        return "White"
    if s < 45:
        return "Grey"

    if h < 10 or h >= 170:
        return "Red"
    elif 10 <= h < 22:
        return "Orange"
    elif 22 <= h < 35:
        return "Yellow"
    elif 35 <= h < 85:
        return "Green"
    elif 85 <= h < 130:
        return "Blue"
    else:
        return "Red"


def detect_car_color(image, plate_box=None):
    """
    Detects the dominant car body color using HSV color classification.
    Samples the region around the license plate (or center of the image)
    while ignoring the license plate itself.
    """
    img_h, img_w = image.shape[:2]

    # Choose a region of interest (ROI) on the car body
    if plate_box is not None:
        px, py, pw, ph = plate_box
        # Look around and slightly above the plate (hood/bumper area)
        x1 = max(0, px - int(pw * 0.5))
        x2 = min(img_w, px + int(pw * 1.5))
        y1 = max(0, py - int(ph * 1.8))
        y2 = min(img_h, py + int(ph * 1.2))
    else:
        x1, x2 = int(img_w * 0.25), int(img_w * 0.75)
        y1, y2 = int(img_h * 0.35), int(img_h * 0.75)

    roi = image[y1:y2, x1:x2].copy()
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Create a mask so we ignore the license plate rectangle inside the ROI
    mask = np.ones(roi.shape[:2], dtype=bool)
    if plate_box is not None:
        px, py, pw, ph = plate_box
        rel_x1 = max(0, px - x1)
        rel_y1 = max(0, py - y1)
        rel_x2 = min(roi.shape[1], (px + pw) - x1)
        rel_y2 = min(roi.shape[0], (py + ph) - y1)
        mask[rel_y1:rel_y2, rel_x1:rel_x2] = False

    sampled_pixels = hsv_roi[mask]
    if len(sampled_pixels) == 0:
        return "Unknown"

    # Sample every 5th pixel for speed and count color votes
    color_counts = {}
    for h, s, v in sampled_pixels[::5]:
        color_name = classify_hsv_pixel(int(h), int(s), int(v))
        color_counts[color_name] = color_counts.get(color_name, 0) + 1

    # Return the most frequent color
    dominant_color = max(color_counts, key=color_counts.get)
    return dominant_color


def lookup_vehicle(plate_number, csv_path="vehicles.csv"):
    """
    Looks up a vehicle record by plate number in the CSV database.
    Tries exact match first, then falls back to closest match (>= 75% similarity)
    to handle minor OCR confusions like '0' vs 'O'.
    Returns (record, match_type) or (None, None).
    """
    target = re.sub(r"[^A-Z0-9]", "", plate_number.upper())
    best_row = None
    best_score = 0.0

    with open(csv_path, mode="r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            db_plate = re.sub(r"[^A-Z0-9]", "", row["plate_number"].upper())
            if db_plate == target:
                return row, "Exact"
            score = SequenceMatcher(None, target, db_plate).ratio()
            if score > best_score:
                best_score = score
                best_row = row

    if best_row is not None and best_score >= 0.75:
        return best_row, f"Fuzzy ({best_score:.0%})"
    return None, None


def check_expiry(date_str):
    """Returns (is_valid, status_text) by comparing a YYYY-MM-DD date to today."""
    expiry_date = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    today = date.today()
    if expiry_date >= today:
        days_left = (expiry_date - today).days
        return True, f"VALID (expires {expiry_date}, {days_left} days left)"
    else:
        days_ago = (today - expiry_date).days
        return False, f"EXPIRED ({expiry_date}, {days_ago} days ago)"


def verify_vehicle(image_path, csv_path="vehicles.csv", output_dir="output"):
    """Runs the full detection and CSV verification pipeline on one image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return

    plate_text, plate_box = detect_license_plate(image)
    detected_color = detect_car_color(image, plate_box)

    print("=" * 60)
    print(f"Image           : {image_path}")
    print(f"Detected Plate  : {plate_text if plate_text else 'NOT DETECTED'}")
    print(f"Detected Color  : {detected_color}")

    if not plate_text:
        print("Status          : FAILED - Could not read license plate.")
        print("=" * 60)
        return None

    record, match_type = lookup_vehicle(plate_text, csv_path)
    if record is None:
        print(f"Database Match  : NOT FOUND ({plate_text} is not in {csv_path})")
        print("=" * 60)
        return {
            "plate": plate_text,
            "matched_plate": None,
            "color": detected_color,
            "all_ok": False,
            "verdict": "NOT IN DATABASE",
        }

    # Cross-reference color and check validity dates
    db_color = record["color"].strip()
    color_match = detected_color.lower() == db_color.lower()
    ins_valid, ins_status = check_expiry(record["insurance_expiry"])
    puc_valid, puc_status = check_expiry(record["puc_expiry"])
    reg_active = record["registration_status"].strip().lower() == "active"

    print("-" * 60)
    print(f"Matched Plate   : {record['plate_number']} [{match_type}]")
    print(f"Owner Name      : {record['owner_name']}")
    print(f"Car Model       : {record['car_model']}")
    print(f"Registered Color: {db_color}")
    print(
        f"Color Check     : {'MATCH' if color_match else f'MISMATCH (Detected {detected_color}, Expected {db_color})'}"
    )
    print(f"Registration    : {record['registration_status']}")
    print(f"Insurance       : {ins_status}")
    print(f"PUC             : {puc_status}")

    all_ok = color_match and ins_valid and puc_valid and reg_active
    overall = "PASS - All checks cleared" if all_ok else "ALERT - Issues found!"
    print(f"Overall Verdict : {overall}")
    print("=" * 60)

    # Save an annotated copy of the image
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        annotated = image.copy()
        if plate_box is not None:
            x, y, w, h = plate_box
            box_color = (0, 200, 0) if all_ok else (0, 0, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 3)

        label = f"{plate_text} | {detected_color} | {'PASS' if all_ok else 'ALERT'}"
        cv2.putText(
            annotated,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 180, 0) if all_ok else (0, 0, 220),
            2,
        )
        out_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(out_path, annotated)

    return {
        "plate": plate_text,
        "matched_plate": record["plate_number"],
        "color": detected_color,
        "color_match": color_match,
        "ins_valid": ins_valid,
        "puc_valid": puc_valid,
        "reg_active": reg_active,
        "all_ok": all_ok,
        "verdict": overall,
    }


def main():
    if len(sys.argv) > 1:
        # Verify the image path(s) passed on the command line
        for img_path in sys.argv[1:]:
            verify_vehicle(img_path)
    else:
        # Default: run on all images in sample_images/
        sample_dir = "sample_images"
        if not os.path.isdir(sample_dir):
            print("Usage: python3 car_verifier.py <path_to_car_image>")
            return

        images = sorted(
            f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        for img_name in images:
            verify_vehicle(os.path.join(sample_dir, img_name))


if __name__ == "__main__":
    main()
