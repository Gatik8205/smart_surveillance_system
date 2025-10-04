import face_recognition
import cv2
import numpy as np
import os
import uuid
import tkinter as tk
import winsound
import csv
from datetime import datetime

# ---------------- Configuration ---------------- #
KNOWN_DIR = 'known_faces'
UNKNOWN_DIR = 'unknown_faces'
LOG_FILE = 'logs/access_log.csv'
FACE_SIZE = (300, 300)       # popup face window size
DISPLAY_SIZE = (800, 600)    # main display size
CONFIDENCE_THRESHOLD = 0.6   # recognition threshold
REGISTRATION_FRAMES = 20     # frames for multi-angle registration
# ------------------------------------------------ #

# Ensure required folders exist
os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

# Globals
known_face_encodings, known_face_names = [], []

def load_known_faces():
    """Load all images from KNOWN_DIR and compute encodings."""
    known_face_encodings.clear()
    known_face_names.clear()
    for filename in os.listdir(KNOWN_DIR):
        if filename.lower().endswith(('.jpg', '.png')):
            path = os.path.join(KNOWN_DIR, filename)
            img = face_recognition.load_image_file(path)
            encs = face_recognition.face_encodings(img)
            if encs:
                known_face_encodings.append(encs[0])
                known_face_names.append(os.path.splitext(filename)[0])
    print(f"[INFO] Loaded {len(known_face_encodings)} known faces.")

def log_event(name, confidence, snapshot_path=""):
    """Append recognition events to CSV log."""
    first_time = not os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if first_time:
            writer.writerow(["Timestamp", "Name", "Confidence", "Snapshot"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         name, f"{confidence:.2f}", snapshot_path])

def multi_angle_registration(name):
    """Capture several encodings of a new face to improve recognition."""
    print(f"[INFO] Recording encodings for {name}. Move your head slowly.")
    cap = cv2.VideoCapture(0)
    collected = []
    last_frame = None

    while len(collected) < REGISTRATION_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, locs)
        if encs:
            collected.append(encs[0])
            last_frame = frame.copy()
        cv2.putText(frame, f"Captured {len(collected)}/{REGISTRATION_FRAMES}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Multi-Angle Registration", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyWindow("Multi-Angle Registration")

    if collected and last_frame is not None:
        filename = f"{name}_{uuid.uuid4().hex[:5]}.jpg"
        cv2.imwrite(os.path.join(KNOWN_DIR, filename), last_frame)
        known_face_encodings.extend(collected)
        known_face_names.extend([name] * len(collected))
        print(f"[UPDATED] Added {len(collected)} encodings for {name}")
    else:
        print("[WARN] No encodings captured.")

def ask_name_popup(face_img):
    """Prompt user to name an unknown face; register if confirmed."""
    popup = tk.Tk()
    popup.title("Unknown Face Detected")
    popup.geometry("350x150")
    tk.Label(popup, text="Enter name (leave blank to skip):").pack(pady=10)
    entry = tk.Entry(popup); entry.pack(pady=5)
    result = []
    tk.Button(popup, text="Submit",
              command=lambda: (result.append(entry.get().strip()), popup.destroy())
             ).pack(pady=10)
    popup.attributes('-topmost', True)
    popup.mainloop()

    if result and result[0]:
        multi_angle_registration(result[0])
        # Reload encodings so the new person is available immediately
        load_known_faces()

def run_recognition():
    load_known_faces()
    cap = cv2.VideoCapture(0)
    print("[INFO] Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot access webcam.")
            break

        # Resize for faster processing
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # Detect all faces and their encodings
        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, locations)

        # Process EACH detected face
        for (top, right, bottom, left), enc in zip(locations, encodings):
            name = "Unknown"
            conf = 0.0

            if known_face_encodings:
                distances = face_recognition.face_distance(known_face_encodings, enc)
                best_match_index = np.argmin(distances)
                conf = 1 - distances[best_match_index]
                if conf > CONFIDENCE_THRESHOLD:
                    name = known_face_names[best_match_index]

            # Scale back to original frame size
            top, right, bottom, left = [v * 4 for v in (top, right, bottom, left)]

            # Draw box and label for THIS face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            label = f"{name} ({conf:.2f})" if name != "Unknown" else name
            cv2.putText(frame, label, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if name == "Unknown":
                # Alert and snapshot for EACH unknown face
                winsound.Beep(1000, 300)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
                face_img = frame[top:bottom, left:right]
                if face_img.size > 0:
                    cv2.imwrite(snap_path, face_img)
                    print(f"[ALERT] Unknown face saved at {snap_path}")
                    log_event(name, conf, snap_path)
                else:
                    log_event(name, conf)

                # Popup to register this particular face
                cv2.imshow("Unknown Face", cv2.resize(face_img, FACE_SIZE))
                cv2.waitKey(1)
                ask_name_popup(face_img)
                cv2.destroyWindow("Unknown Face")
            else:
                # Log each recognized face
                log_event(name, conf)

        cv2.imshow("Real-Time Face Recognition",
                   cv2.resize(frame, DISPLAY_SIZE))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition()
