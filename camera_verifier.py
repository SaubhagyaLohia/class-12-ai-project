"""
Live Camera Vehicle & Number Plate Verifier
--------------------------------------------
1. Lets you select a connected camera (or pass --camera <index>).
2. Displays the live camera feed.
3. Automatically detects when a car's number plate is clearly visible,
   takes a picture, runs it through car_verifier.py, and shows the result.

Controls:
  SPACE / C : Resume scanning after a capture
  S         : Manually capture & verify the current frame
  Q / ESC   : Quit
"""

import os
import sys
from datetime import datetime

import cv2

from car_verifier import detect_license_plate, verify_vehicle


def list_available_cameras(max_index=4):
    """Checks camera indices 0..max_index-1 and returns a list of working indices."""
    available = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    return available


def select_camera():
    """Selects a camera from CLI args or prompts the user if multiple are found."""
    if len(sys.argv) >= 2:
        arg = sys.argv[1]
        if arg == "--camera" and len(sys.argv) >= 3:
            return int(sys.argv[2])
        if arg.isdigit():
            return int(arg)

    print("Scanning for connected cameras...")
    cameras = list_available_cameras()

    if not cameras:
        print("[ERROR] No working cameras found.")
        print("Tip: On macOS, make sure Terminal/IDE has Camera permission in System Settings.")
        sys.exit(1)

    if len(cameras) == 1:
        print(f"Found 1 camera (index {cameras[0]}). Selecting it automatically.")
        return cameras[0]

    print("Available cameras:")
    for idx in cameras:
        print(f"  [{idx}] Camera {idx}")

    while True:
        choice = input(f"Enter camera index {cameras}: ").strip()
        if choice.isdigit() and int(choice) in cameras:
            return int(choice)
        print("Invalid selection. Please try again.")


def save_and_verify(frame, capture_dir="captured_images", csv_path="vehicles.csv"):
    """Saves the captured frame to disk and runs the verification model on it."""
    os.makedirs(capture_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = os.path.join(capture_dir, f"car_{timestamp}.jpg")
    cv2.imwrite(image_path, frame)
    print(f"\n[CAPTURED] Saved photo to: {image_path}")
    result = verify_vehicle(image_path, csv_path=csv_path)
    return image_path, result


def draw_status_banner(frame, text, color=(255, 255, 255), bg_color=(30, 30, 30)):
    """Draws a readable status bar at the top of the video window."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 45), bg_color, -1)
    cv2.putText(frame, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    camera_index = select_camera()
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {camera_index}.")
        return

    print("\nCamera started!")
    print("Point the camera at a car & number plate.")
    print("Controls: [S] Manual capture | [SPACE/C] Resume | [Q/ESC] Quit\n")

    frame_count = 0
    consecutive_detections = 0
    last_plate_box = None
    last_plate_text = ""
    paused_for_result = False
    last_result = None

    while True:
        if not paused_for_result:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from camera.")
                break

            display = frame.copy()
            frame_count += 1

            # Run plate detection every 8 frames to keep the live feed smooth
            if frame_count % 8 == 0:
                plate_text, plate_box = detect_license_plate(frame)
                last_plate_box = plate_box
                last_plate_text = plate_text

                if plate_box is not None and len(plate_text) >= 6:
                    consecutive_detections += 1
                else:
                    consecutive_detections = 0

            # Draw live bounding box if a plate is currently spotted
            if last_plate_box is not None:
                x, y, w, h = last_plate_box
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 0), 2)
                if last_plate_text:
                    cv2.putText(
                        display,
                        last_plate_text,
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 220, 0),
                        2,
                    )

            draw_status_banner(
                display,
                "Scanning... Show car & plate (S: Manual | Q: Quit)",
                color=(0, 255, 255),
            )

            # Auto-capture when the plate is stably detected for 2 consecutive checks
            if consecutive_detections >= 2:
                _, last_result = save_and_verify(frame)
                paused_for_result = True
                consecutive_detections = 0
        else:
            # Show the frozen captured frame with the verification verdict
            display = frame.copy()
            if last_plate_box is not None:
                x, y, w, h = last_plate_box
                box_col = (0, 200, 0) if (last_result and last_result.get("all_ok")) else (0, 0, 255)
                cv2.rectangle(display, (x, y), (x + w, y + h), box_col, 3)

            if last_result:
                banner_text = (
                    f"{last_result.get('matched_plate') or last_result['plate']} | "
                    f"{last_result['color']} | {last_result['verdict']} (SPACE: Next | Q: Quit)"
                )
                banner_bg = (0, 120, 0) if last_result.get("all_ok") else (0, 0, 160)
            else:
                banner_text = "Could not verify plate (SPACE: Next | Q: Quit)"
                banner_bg = (0, 0, 160)

            draw_status_banner(display, banner_text, color=(255, 255, 255), bg_color=banner_bg)

        cv2.imshow("Live Car & Plate Scanner", display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):  # Q or ESC
            break
        elif key in (ord(" "), ord("c"), ord("C")) and paused_for_result:
            paused_for_result = False
            last_plate_box = None
            last_plate_text = ""
        elif key in (ord("s"), ord("S")) and not paused_for_result:
            _, last_result = save_and_verify(frame)
            paused_for_result = True

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")


if __name__ == "__main__":
    main()
