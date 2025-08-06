import face_recognition
import cv2
import numpy as np
import os
import uuid
import tkinter as tk
from tkinter.simpledialog import askstring

# Constants
KNOWN_DIR = 'known_faces'
FACE_SIZE = (300, 300)  # Popup face size
DISPLAY_SIZE = (800, 600)  # Main output window size
CONFIDENCE_THRESHOLD = 0.6

# Ensure known faces directory exists
os.makedirs(KNOWN_DIR, exist_ok=True)

# Load known faces
known_face_encodings = []
known_face_names = []

def load_known_faces():
    for filename in os.listdir(KNOWN_DIR):
        if filename.lower().endswith(('.jpg', '.png')):
            image_path = os.path.join(KNOWN_DIR, filename)
            image = face_recognition.load_image_file(image_path)
            encoding = face_recognition.face_encodings(image)
            if encoding:
                known_face_encodings.append(encoding[0])
                known_face_names.append(os.path.splitext(filename)[0])

def ask_name_popup(face_img):
    # Create a separate window for input while keeping the webcam feed running
    popup = tk.Tk()
    popup.title("Unknown Face Detected")
    popup.geometry("350x150")

    label = tk.Label(popup, text="Enter name (leave blank to skip):")
    label.pack(pady=10)

    entry = tk.Entry(popup)
    entry.pack(pady=5)

    confirmed = []

    def on_submit():
        confirmed.append(entry.get().strip())
        popup.destroy()

    submit_btn = tk.Button(popup, text="Submit", command=on_submit)
    submit_btn.pack(pady=10)

    popup.attributes('-topmost', True)
    popup.mainloop()

    name = confirmed[0] if confirmed else ""

    if name:
        filename = f"{name}_{uuid.uuid4().hex[:5]}.jpg"
        save_path = os.path.join(KNOWN_DIR, filename)
        cv2.imwrite(save_path, face_img)
        print(f"[SAVED] {save_path}")

        # Add to known faces
        image = face_recognition.load_image_file(save_path)
        encoding = face_recognition.face_encodings(image)
        if encoding:
            known_face_encodings.append(encoding[0])
            known_face_names.append(os.path.splitext(filename)[0])
            print(f"[UPDATED] Added encoding for {name}")

# Load existing faces
load_known_faces()

# Start webcam
video_capture = cv2.VideoCapture(0)
print("[INFO] Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("[ERROR] Cannot access webcam.")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small)
    face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

    for face_location, face_encoding in zip(face_locations, face_encodings):
        name = "Unknown"
        confidence = 0.0

        if known_face_encodings:
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_index = np.argmin(face_distances)
            confidence = 1 - face_distances[best_index]

            if confidence > CONFIDENCE_THRESHOLD:
                name = known_face_names[best_index]

        top, right, bottom, left = [v * 4 for v in face_location]

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        label = f"{name} ({confidence:.2f})" if name != "Unknown" else name
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if name == "Unknown":
            face_img = frame[top:bottom, left:right]
            if face_img.size > 0:
                # Let the webcam continue running while asking for input
                cv2.imshow("Unknown Face", cv2.resize(face_img, FACE_SIZE))
                cv2.waitKey(1)
                ask_name_popup(face_img)
                cv2.destroyWindow("Unknown Face")

    resized_display = cv2.resize(frame, DISPLAY_SIZE)
    cv2.imshow("Real-Time Face Recognition", resized_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()



# import face_recognition
# import cv2
# import numpy as np
# import os
# import uuid
# import tkinter as tk
# from tkinter.simpledialog import askstring

# # Constants
# KNOWN_DIR = 'known_faces'
# FACE_SIZE = (300, 300)  # Popup face size
# DISPLAY_SIZE = (800, 600)  # Main output window size
# CONFIDENCE_THRESHOLD = 0.6

# # Ensure known faces directory exists
# os.makedirs(KNOWN_DIR, exist_ok=True)

# # Load known faces
# known_face_encodings = []
# known_face_names = []

# def load_known_faces():
#     for filename in os.listdir(KNOWN_DIR):
#         if filename.lower().endswith(('.jpg', '.png')):
#             image_path = os.path.join(KNOWN_DIR, filename)
#             image = face_recognition.load_image_file(image_path)
#             encoding = face_recognition.face_encodings(image)
#             if encoding:
#                 known_face_encodings.append(encoding[0])
#                 known_face_names.append(os.path.splitext(filename)[0])

# def ask_name_popup(face_img):
#     # Save the face image for review and prompt in main thread
#     temp_path = "temp_unknown.jpg"
#     resized_face = cv2.resize(face_img, FACE_SIZE)
#     cv2.imwrite(temp_path, resized_face)

#     # Use tkinter in main thread for compatibility
#     root = tk.Tk()
#     root.withdraw()
#     name = askstring("New Face Detected", "Enter name (leave blank to skip):")
#     root.destroy()

#     if name:
#         filename = f"{name}_{uuid.uuid4().hex[:5]}.jpg"
#         save_path = os.path.join(KNOWN_DIR, filename)
#         cv2.imwrite(save_path, face_img)
#         print(f"[SAVED] {save_path}")

#         # Add to known faces
#         image = face_recognition.load_image_file(save_path)
#         encoding = face_recognition.face_encodings(image)
#         if encoding:
#             known_face_encodings.append(encoding[0])
#             known_face_names.append(os.path.splitext(filename)[0])
#             print(f"[UPDATED] Added encoding for {name}")

# # Load existing faces
# load_known_faces()

# # Start webcam
# video_capture = cv2.VideoCapture(0)
# print("[INFO] Press 'q' to quit.")

# while True:
#     ret, frame = video_capture.read()
#     if not ret:
#         print("[ERROR] Cannot access webcam.")
#         break

#     small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
#     rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

#     face_locations = face_recognition.face_locations(rgb_small)
#     face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

#     for face_location, face_encoding in zip(face_locations, face_encodings):
#         name = "Unknown"
#         confidence = 0.0

#         if known_face_encodings:
#             face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
#             best_index = np.argmin(face_distances)
#             confidence = 1 - face_distances[best_index]

#             if confidence > CONFIDENCE_THRESHOLD:
#                 name = known_face_names[best_index]

#         # Scale back face locations
#         top, right, bottom, left = [v * 4 for v in face_location]

#         # Bounding box
#         cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
#         label = f"{name} ({confidence:.2f})" if name != "Unknown" else name
#         cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

#         # Handle unknown face in main thread
#         if name == "Unknown":
#             face_img = frame[top:bottom, left:right]
#             if face_img.size > 0:
#                 video_capture.release()
#                 cv2.destroyAllWindows()
#                 ask_name_popup(face_img)
#                 video_capture = cv2.VideoCapture(0)
#                 break  # Exit loop to reload with updated data

#     # Show output window
#     resized_display = cv2.resize(frame, DISPLAY_SIZE)
#     cv2.imshow("Real-Time Face Recognition", resized_display)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# video_capture.release()
# cv2.destroyAllWindows()


# import face_recognition
# import cv2
# import numpy as np
# import os
# import uuid
# import tkinter as tk
# from tkinter.simpledialog import askstring

# # Setup known faces directory
# known_dir = 'known_faces'
# os.makedirs(known_dir, exist_ok=True)

# # Load known faces
# known_face_encodings = []
# known_face_names = []

# for filename in os.listdir(known_dir):
#     if filename.lower().endswith(('.jpg', '.png')):
#         path = os.path.join(known_dir, filename)
#         image = face_recognition.load_image_file(path)
#         encoding = face_recognition.face_encodings(image)
#         if encoding:
#             known_face_encodings.append(encoding[0])
#             known_face_names.append(os.path.splitext(filename)[0])

# # Start webcam
# video_capture = cv2.VideoCapture(0)
# print("[INFO] Press 'q' to quit.")

# while True:
#     ret, frame = video_capture.read()
#     if not ret:
#         print("[ERROR] Failed to capture frame from webcam.")
#         break

#     small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
#     rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

#     face_locations = face_recognition.face_locations(rgb_small)
#     face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

#     for face_location, face_encoding in zip(face_locations, face_encodings):
#         face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

#         name = "Unknown"
#         confidence = 0.0

#         if len(face_distances) > 0:
#             best_index = np.argmin(face_distances)
#             confidence = 1 - face_distances[best_index]

#             if confidence > 0.6:
#                 name = known_face_names[best_index]

#         # Scale face location back to original frame size
#         top, right, bottom, left = [coord * 4 for coord in face_location]

#         # Draw bounding box
#         cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
#         label = f"{name} ({confidence:.2f})" if name != "Unknown" else name
#         cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

#         # Handle unknown face
#         if name == "Unknown":
#             face_image = frame[top:bottom, left:right]
#             if face_image.size > 0:
#                 resized_face = cv2.resize(face_image, (300, 300))
#                 cv2.imshow("Unknown Face", resized_face)

#                 # Use tkinter for non-blocking name input
#                 root = tk.Tk()
#                 root.withdraw()
#                 new_name = askstring("Unknown Face", "Enter name to save this face (Leave blank to skip):")
#                 cv2.destroyWindow("Unknown Face")
#                 root.destroy()

#                 if new_name:
#                     filename = f"{new_name}_{uuid.uuid4().hex[:5]}.jpg"
#                     path = os.path.join(known_dir, filename)
#                     cv2.imwrite(path, face_image)
#                     print(f"[SAVED] {path}")

#                     # Update known faces
#                     image = face_recognition.load_image_file(path)
#                     encoding = face_recognition.face_encodings(image)
#                     if encoding:
#                         known_face_encodings.append(encoding[0])
#                         known_face_names.append(os.path.splitext(filename)[0])
#                         print(f"[UPDATED] Face encoding added for {new_name}.")

#     # Resize display window
#     display_frame = cv2.resize(frame, (800, 600))
#     cv2.imshow("Real-Time Face Recognition", display_frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# video_capture.release()
# cv2.destroyAllWindows()


# updated code compare with upper code and make changes 


# import cv2
# import face_recognition
# import os
# import numpy as np
# import tkinter as tk
# from tkinter import simpledialog
# import threading

# # Global variables
# known_face_encodings = []
# known_face_names = []

# # Folder where face images are stored
# dataset_path = "dataset"
# if not os.path.exists(dataset_path):
#     os.makedirs(dataset_path)

# def load_known_faces():
#     for filename in os.listdir(dataset_path):
#         if filename.endswith(".jpg") or filename.endswith(".png"):
#             path = os.path.join(dataset_path, filename)
#             image = face_recognition.load_image_file(path)
#             encoding = face_recognition.face_encodings(image)
#             if encoding:
#                 known_face_encodings.append(encoding[0])
#                 known_face_names.append(os.path.splitext(filename)[0])

# def ask_name_popup(face_image):
#     # Save captured face image to show in popup (optional)
#     face_filename = "temp_face.png"
#     cv2.imwrite(face_filename, face_image)

#     # Start a new tkinter root
#     root = tk.Tk()
#     root.withdraw()

#     name = simpledialog.askstring("New Face Detected", "Enter name for new face:")

#     if name:
#         face_save_path = os.path.join(dataset_path, f"{name}.jpg")
#         cv2.imwrite(face_save_path, face_image)
#         new_encoding = face_recognition.face_encodings(face_image)
#         if new_encoding:
#             known_face_encodings.append(new_encoding[0])
#             known_face_names.append(name)

#     root.destroy()
#     os.remove(face_filename)

# def detect_faces():
#     load_known_faces()

#     video_capture = cv2.VideoCapture(0)

#     process_every_frame = True

#     while True:
#         ret, frame = video_capture.read()
#         if not ret:
#             break

#         # Resize frame to speed up detection
#         small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
#         rgb_small = small_frame[:, :, ::-1]

#         if process_every_frame:
#             face_locations = face_recognition.face_locations(rgb_small)
#             face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

#             face_names = []
#             for face_encoding in face_encodings:
#                 matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
#                 name = "Unknown"

#                 face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
#                 if len(face_distances) > 0:
#                     best_match_index = np.argmin(face_distances)
#                     if matches[best_match_index]:
#                         name = known_face_names[best_match_index]

#                 face_names.append(name)

#                 # New face logic
#                 if name == "Unknown":
#                     top, right, bottom, left = [v * 4 for v in face_locations[face_names.index(name)]]
#                     face_image = frame[top:bottom, left:right]

#                     # Start thread to show name input without freezing
#                     popup_thread = threading.Thread(target=ask_name_popup, args=(face_image,))
#                     popup_thread.start()

#         process_every_frame = not process_every_frame

#         # Display faces
#         for (top, right, bottom, left), name in zip(face_locations, face_names):
#             top *= 4
#             right *= 4
#             bottom *= 4
#             left *= 4

#             # Rectangle
#             cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

#             # Label
#             cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
#             font = cv2.FONT_HERSHEY_DUPLEX
#             cv2.putText(frame, name, (left + 5, bottom - 10), font, 0.8, (0, 0, 0), 1)

#         cv2.imshow('Face Recognition App', frame)

#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

#     video_capture.release()
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     detect_faces()


# basic code to detect similar face using images


# import face_recognition
# import cv2
# import os
# import numpy as np

# # Directories
# known_dir = 'known_faces'
# unknown_dir = 'unknown_faces'

# # Create known_faces directory if not exists
# os.makedirs(known_dir, exist_ok=True)

# # Load known faces
# known_face_encodings = []
# known_face_names = []

# for filename in os.listdir(known_dir):
#     if filename.endswith('.jpg') or filename.endswith('.png'):
#         image_path = os.path.join(known_dir, filename)
#         image = face_recognition.load_image_file(image_path)
#         encodings = face_recognition.face_encodings(image)
#         if encodings:
#             known_face_encodings.append(encodings[0])
#             known_face_names.append(os.path.splitext(filename)[0])

# # Loop through unknown images
# for unknown_file in os.listdir(unknown_dir):
#     if not (unknown_file.endswith('.jpg') or unknown_file.endswith('.png')):
#         continue

#     unknown_path = os.path.join(unknown_dir, unknown_file)
#     unknown_image = face_recognition.load_image_file(unknown_path)
#     face_locations = face_recognition.face_locations(unknown_image)
#     face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

#     image_bgr = cv2.cvtColor(unknown_image, cv2.COLOR_RGB2BGR)

#     for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
#         matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
#         name = "Unknown"

#         if True in matches:
#             match_index = matches.index(True)
#             name = known_face_names[match_index]
#         else:
#             # Crop face
#             face_image = unknown_image[top:bottom, left:right]
#             cv2.imshow("Unknown Face - Enter Name", cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR))
#             cv2.waitKey(1)
#             name = input(f"Enter name for the new face from file '{unknown_file}': ").strip()
#             if name:
#                 save_path = os.path.join(known_dir, f"{name}.jpg")
#                 cv2.imwrite(save_path, cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR))
#                 known_face_encodings.append(face_encoding)
#                 known_face_names.append(name)
#             cv2.destroyWindow("Unknown Face - Enter Name")

#         # Draw label and box
#         cv2.rectangle(image_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
#         cv2.putText(image_bgr, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

#     # Resize window to standard size and show result
#     fixed_width = 800
#     aspect_ratio = image_bgr.shape[0] / image_bgr.shape[1]
#     resized_image = cv2.resize(image_bgr, (fixed_width, int(fixed_width * aspect_ratio)))
    
#     cv2.imshow(f'Result - {unknown_file}', resized_image)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()