"""
Register a new person by capturing multiple face encodings
and saving a reference image to the known_faces directory.
"""

import cv2
import face_recognition
import os
import uuid
from datetime import datetime

# ----- Configuration -----
KNOWN_DIR = "known_faces"      # where reference images are stored
NUM_FRAMES = 20               # how many frames/encodings to capture
CONFIDENCE_MSG = True         # show count overlay on video
os.makedirs(KNOWN_DIR, exist_ok=True)

def register_person(person_name: str):
    """
    Capture NUM_FRAMES encodings of the person's face from webcam,
    save one representative image, and store encodings in memory.
    """
    print(f"[INFO] Starting registration for: {person_name}")
    cap = cv2.VideoCapture(0)

    encodings = []
    last_valid_frame = None

    while len(encodings) < NUM_FRAMES:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb)
        face_encs = face_recognition.face_encodings(rgb, face_locations)

        # take first face found (single-person enrollment)
        if face_encs:
            encodings.append(face_encs[0])
            last_valid_frame = frame.copy()

        # display progress
        if CONFIDENCE_MSG:
            text = f"Captured {len(encodings)}/{NUM_FRAMES}"
            cv2.putText(frame, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Registration - Move Head Slowly", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Registration aborted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if encodings:
        # save one reference photo
        filename = f"{person_name}_{uuid.uuid4().hex[:5]}.jpg"
        save_path = os.path.join(KNOWN_DIR, filename)
        if last_valid_frame is not None:
            cv2.imwrite(save_path, last_valid_frame)
            print(f"[INFO] Saved reference image: {save_path}")

        # optionally you could pickle the encodings for future use
        # but recognize_faces.py already extracts encodings from images,
        # so saving a single good photo is enough.
        print(f"[INFO] Collected {len(encodings)} encodings for {person_name}")
    else:
        print("[WARN] No faces were captured. Try again.")

if __name__ == "__main__":
    name = input("Enter the name of the person to register: ").strip()
    if not name:
        print("[ERROR] No name provided. Exiting.")
    else:
        register_person(name)
        print("[DONE] Registration complete.")
