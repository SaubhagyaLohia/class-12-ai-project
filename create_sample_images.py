"""
Helper script to generate sample car images for testing car_verifier.py.
Creates 3 test images in the 'sample_images' folder:
1. car_red_valid.jpg      -> Red car, plate DL01AB1234 (Matches DB, valid insurance)
2. car_blue_mismatch.jpg  -> Blue car, plate MH02CD5678 (DB says White -> Color Mismatch)
3. car_white_expired.jpg  -> White car, plate KA03EF9012 (Matches DB, expired insurance)
"""

import os
import cv2
import numpy as np


def draw_sample_car(filename, body_bgr, plate_text):
    """Draws a simple front-view car with a clear license plate."""
    # Light grey road/sky background
    img = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)

    # Road at bottom
    cv2.rectangle(img, (0, 360), (640, 480), (90, 90, 90), -1)

    # Tires
    cv2.rectangle(img, (125, 320), (185, 395), (30, 30, 30), -1)
    cv2.rectangle(img, (455, 320), (515, 395), (30, 30, 30), -1)

    # Car roof / cabin
    roof_pts = np.array([[180, 130], [460, 130], [510, 210], [130, 210]], np.int32)
    cv2.fillPoly(img, [roof_pts], body_bgr)
    cv2.polylines(img, [roof_pts], True, (40, 40, 40), 2)

    # Windshield
    windshield_pts = np.array([[195, 142], [445, 142], [485, 202], [155, 202]], np.int32)
    cv2.fillPoly(img, [windshield_pts], (180, 200, 210))

    # Main car body (hood + bumper)
    cv2.rectangle(img, (110, 210), (530, 350), body_bgr, -1)
    cv2.rectangle(img, (110, 210), (530, 350), (40, 40, 40), 2)

    # Headlights
    cv2.rectangle(img, (125, 235), (185, 270), (200, 240, 255), -1)
    cv2.rectangle(img, (455, 235), (515, 270), (200, 240, 255), -1)

    # Front grille
    cv2.rectangle(img, (230, 230), (410, 265), (50, 50, 50), -1)

    # License plate (white rectangle with dark border)
    plate_x1, plate_y1 = 195, 280
    plate_x2, plate_y2 = 445, 335
    cv2.rectangle(img, (plate_x1, plate_y1), (plate_x2, plate_y2), (255, 255, 255), -1)
    cv2.rectangle(img, (plate_x1, plate_y1), (plate_x2, plate_y2), (20, 20, 20), 3)

    # License plate text
    cv2.putText(
        img,
        plate_text,
        (plate_x1 + 18, plate_y1 + 39),
        cv2.FONT_HERSHEY_DUPLEX,
        1.0,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(filename, img)
    print(f"Saved: {filename}")


def main():
    os.makedirs("sample_images", exist_ok=True)

    # BGR color values in OpenCV (Blue, Green, Red)
    draw_sample_car("sample_images/car_red_valid.jpg", (30, 30, 210), "DL01AB1234")
    draw_sample_car("sample_images/car_blue_mismatch.jpg", (210, 80, 30), "MH02CD5678")
    draw_sample_car("sample_images/car_white_expired.jpg", (245, 245, 245), "KA03EF9012")


if __name__ == "__main__":
    main()
