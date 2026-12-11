"""
Streamlit Web UI for the AI Vehicle Number Plate & Color Verifier
Run with: streamlit run app.py
"""

import csv
import os
import re
from datetime import date, datetime, timedelta

import cv2
import numpy as np
import streamlit as st

from car_verifier import (
    check_expiry,
    detect_car_color,
    detect_license_plate,
    lookup_vehicle,
    score_plate_text,
)

CSV_PATH = "vehicles.csv"

st.set_page_config(page_title="AI Vehicle Verifier", page_icon="🚗", layout="wide")


def load_database(csv_path=CSV_PATH):
    """Reads all rows from vehicles.csv for display in the sidebar."""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, mode="r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def add_vehicle_to_csv(new_record, csv_path=CSV_PATH):
    """Appends a new vehicle record to vehicles.csv if the plate doesn't already exist."""
    fieldnames = [
        "plate_number",
        "owner_name",
        "car_model",
        "color",
        "insurance_expiry",
        "registration_status",
        "puc_expiry",
    ]
    existing_rows = load_database(csv_path)
    new_plate = re.sub(r"[^A-Z0-9]", "", new_record["plate_number"].upper())
    for row in existing_rows:
        if re.sub(r"[^A-Z0-9]", "", row["plate_number"].upper()) == new_plate:
            return False, f"Plate `{new_plate}` already exists in `{csv_path}`."

    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        record_to_write = dict(new_record)
        record_to_write["plate_number"] = new_plate
        writer.writerow(record_to_write)
    return True, f"Added `{new_plate}` to `{csv_path}`!"


def analyze_and_display(image_bgr):
    """Runs plate + color detection and CSV cross-referencing, then renders results."""
    plate_text, plate_box = detect_license_plate(image_bgr)
    detected_color = detect_car_color(image_bgr, plate_box)

    col_img, col_info = st.columns([1.1, 1])

    if not plate_text:
        with col_img:
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Input Image", use_container_width=True)
        with col_info:
            st.error("Could not detect a readable number plate in this image.")
            st.write(f"**Detected Color:** {detected_color}")
        return

    record, match_type = lookup_vehicle(plate_text, CSV_PATH)

    # Draw bounding box on a copy of the image
    annotated = image_bgr.copy()
    if record is None:
        if plate_box is not None:
            x, y, w, h = plate_box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 165, 255), 3)
        with col_img:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Analyzed Image", use_container_width=True)
        with col_info:
            st.warning(f"Plate **{plate_text}** was not found in `{CSV_PATH}`.")
            st.write(f"**Detected Color:** {detected_color}")
        return

    db_color = record["color"].strip()
    color_match = detected_color.lower() == db_color.lower()
    ins_valid, ins_status = check_expiry(record["insurance_expiry"])
    puc_valid, puc_status = check_expiry(record["puc_expiry"])
    reg_active = record["registration_status"].strip().lower() == "active"
    all_ok = color_match and ins_valid and puc_valid and reg_active

    if plate_box is not None:
        x, y, w, h = plate_box
        box_color = (0, 200, 0) if all_ok else (0, 0, 255)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 3)

    with col_img:
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption=f"Detected Plate: {plate_text}",
            use_container_width=True,
        )

    with col_info:
        if all_ok:
            st.success("PASS — All checks cleared!")
        else:
            st.error("ALERT — Issues found!")

        st.markdown(f"**Detected Plate (OCR):** `{plate_text}`")
        st.markdown(f"**Matched Database Plate:** `{record['plate_number']}` ({match_type})")
        st.markdown(f"**Owner Name:** {record['owner_name']}")
        st.markdown(f"**Car Model:** {record['car_model']}")

        st.divider()
        st.markdown(
            f"**Color Check:** {'MATCH' if color_match else 'MISMATCH'} "
            f"(Detected: **{detected_color}**, Registered: **{db_color}**)"
        )
        st.markdown(f"**Registration Status:** {record['registration_status']}")
        st.markdown(f"**Insurance:** {ins_status}")
        st.markdown(f"**PUC:** {puc_status}")


def decode_uploaded_image(uploaded_file):
    """Converts a Streamlit UploadedFile (from camera or file uploader) to an OpenCV BGR image."""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def run_auto_scanner(camera_index):
    """
    Streams live camera frames in Streamlit and automatically captures a photo
    when a number plate is stably recognized for 2 consecutive checks.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        st.error(
            f"Could not open Camera {camera_index}. "
            "Try another index or allow Camera access in macOS System Settings."
        )
        return None

    frame_window = st.empty()
    status_box = st.empty()
    status_box.info("Scanning live feed... Point the camera at a car & number plate.")

    frame_count = 0
    consecutive_hits = 0
    last_box = None
    last_text = ""
    captured_frame = None

    try:
        while st.session_state.get("scanner_active", False):
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from camera.")
                break

            display = frame.copy()
            frame_count += 1

            # Check every 6th frame to keep the live video smooth
            if frame_count % 6 == 0:
                plate_text, plate_box = detect_license_plate(frame)
                last_box = plate_box
                last_text = plate_text

                if plate_box is not None and score_plate_text(plate_text) >= 14:
                    consecutive_hits += 1
                    status_box.warning(
                        f"Number plate spotted: **{plate_text}** — holding steady to capture ({consecutive_hits}/2)..."
                    )
                else:
                    consecutive_hits = 0

            if last_box is not None:
                x, y, w, h = last_box
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 0), 3)
                if last_text:
                    cv2.putText(
                        display,
                        last_text,
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 220, 0),
                        2,
                    )

            frame_window.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), use_container_width=True)

            if consecutive_hits >= 2:
                captured_frame = frame.copy()
                os.makedirs("captured_images", exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join("captured_images", f"auto_{timestamp}.jpg")
                cv2.imwrite(save_path, captured_frame)
                status_box.success(f"Auto-captured! Saved to `{save_path}`")
                break
    finally:
        cap.release()

    return captured_frame


def main():
    st.title("🚗 AI Vehicle Number Plate & Color Verifier")
    st.write(
        "Recognizes a car's **number plate** and **body color** using OpenCV & Tesseract OCR, "
        "then cross-references `vehicles.csv` to verify color, registration, insurance, and PUC."
    )

    with st.sidebar:
        st.header("Registered Vehicles Database")
        rows = load_database()
        if rows:
            st.dataframe(rows, use_container_width=True)
        else:
            st.warning(f"No records found in `{CSV_PATH}`.")

    tab_cam, tab_upload, tab_sample, tab_db = st.tabs(
        ["📷 Camera", "📁 Upload Image", "🧪 Sample Images", "🗄️ Manage Database"]
    )

    with tab_cam:
        cam_mode = st.radio(
            "Camera Mode",
            ["📸 Browser Camera (Works Online & Local)", "🤖 Auto-Capture (Local Laptop Only)"],
            horizontal=True,
        )

        if cam_mode == "📸 Browser Camera (Works Online & Local)":
            cam_photo = st.camera_input(
                "Allow browser camera access, point at a car & number plate, then click Take Photo"
            )
            if cam_photo is not None:
                img = decode_uploaded_image(cam_photo)
                if img is not None:
                    analyze_and_display(img)
        else:
            st.caption(
                "Note: Live OpenCV Auto-Capture only works when running locally on your Mac/PC "
                "(`streamlit run app.py`). On Streamlit Cloud, use **Browser Camera** instead."
            )
            col_sel, col_btn = st.columns([1, 2])
            with col_sel:
                cam_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
            with col_btn:
                st.write("")
                st.write("")
                c1, c2 = st.columns(2)
                if c1.button("▶ Start Auto-Scanner", type="primary", use_container_width=True):
                    st.session_state["scanner_active"] = True
                    st.session_state.pop("auto_captured_img", None)
                if c2.button("⏹ Stop Scanner", use_container_width=True):
                    st.session_state["scanner_active"] = False

            if st.session_state.get("scanner_active", False):
                captured = run_auto_scanner(int(cam_index))
                if captured is not None:
                    st.session_state["scanner_active"] = False
                    st.session_state["auto_captured_img"] = captured
                    st.rerun()

            if "auto_captured_img" in st.session_state:
                analyze_and_display(st.session_state["auto_captured_img"])

    with tab_upload:
        uploaded = st.file_uploader("Upload a car image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            img = decode_uploaded_image(uploaded)
            if img is not None:
                analyze_and_display(img)

    with tab_sample:
        sample_dir = "sample_images"
        if os.path.isdir(sample_dir):
            samples = sorted(
                f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if samples:
                chosen = st.selectbox("Choose a sample car image", samples)
                img = cv2.imread(os.path.join(sample_dir, chosen))
                if img is not None:
                    analyze_and_display(img)
            else:
                st.info("No images found in `sample_images/`. Run `python3 create_sample_images.py` first.")
        else:
            st.info("`sample_images/` folder not found. Run `python3 create_sample_images.py` first.")

    with tab_db:
        st.subheader("Add a New Vehicle to the Database")
        with st.form("add_vehicle_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                plate_input = st.text_input("Number Plate *", placeholder="e.g. DL01AB1234")
                owner_input = st.text_input("Owner Name *", placeholder="e.g. Aarav Sharma")
                model_input = st.text_input("Car Model *", placeholder="e.g. Maruti Swift")
                color_input = st.selectbox(
                    "Registered Color *",
                    ["White", "Red", "Black", "Blue", "Grey", "Green", "Yellow", "Orange"],
                )
            with col2:
                default_expiry = date.today() + timedelta(days=365)
                ins_input = st.date_input("Insurance Expiry *", value=default_expiry)
                puc_input = st.date_input("PUC Expiry *", value=default_expiry)
                reg_input = st.selectbox("Registration Status *", ["Active", "Suspended"])

            submitted = st.form_submit_button("➕ Add Vehicle", type="primary")
            if submitted:
                if not plate_input.strip() or not owner_input.strip() or not model_input.strip():
                    st.error("Please fill in Number Plate, Owner Name, and Car Model.")
                else:
                    ok, msg = add_vehicle_to_csv(
                        {
                            "plate_number": plate_input.strip(),
                            "owner_name": owner_input.strip(),
                            "car_model": model_input.strip(),
                            "color": color_input,
                            "insurance_expiry": ins_input.strftime("%Y-%m-%d"),
                            "registration_status": reg_input,
                            "puc_expiry": puc_input.strftime("%Y-%m-%d"),
                        }
                    )
                    if ok:
                        st.session_state["db_success_msg"] = msg
                        st.rerun()
                    else:
                        st.warning(msg)

        if "db_success_msg" in st.session_state:
            st.success(st.session_state.pop("db_success_msg"))

        st.divider()
        st.subheader("Current Registered Vehicles")
        current_rows = load_database()
        if current_rows:
            st.dataframe(current_rows, use_container_width=True)
        else:
            st.info(f"No vehicles in `{CSV_PATH}` yet.")


if __name__ == "__main__":
    main()
