import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
import pickle
import os

# -------------------------------
# Load YOLOv8 Nano Model (fast CPU)
# -------------------------------
model = YOLO("yolov8n.pt")  # YOLOv8-nano for CPU

# -------------------------------
# Initialize DeepSORT Tracker (humans only)
# -------------------------------
tracker = DeepSort(max_age=30, n_init=3, max_cosine_distance=0.4)

# -------------------------------
# Persistent human ID storage
# -------------------------------
id_file = "human_ids.pkl"
if os.path.exists(id_file):
    with open(id_file, "rb") as f:
        id_memory = pickle.load(f)  # Dict: id -> feature vector
else:
    id_memory = {}

SIMILARITY_THRESHOLD = 0.4  # Cosine similarity for same human

# -------------------------------
# Start webcam
# -------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

prev_time = 0

# -------------------------------
# Main loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for CPU performance
    frame = cv2.resize(frame, (640, 480))

    # YOLO detection
    results = model(frame, conf=0.4)[0]

    human_detections = []
    other_objects = []

    # Separate humans and other objects
    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, cls = r
        width, height = x2 - x1, y2 - y1

        if int(cls) == 0:  # person
            human_detections.append(([x1, y1, width, height], conf, "person"))
        else:
            other_objects.append(([x1, y1, width, height], conf, int(cls)))

    # DeepSORT tracking for humans
    tracks = tracker.update_tracks(human_detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        l, t, r, b = track.to_ltrb()
        l, t, r, b = map(int, (l, t, r, b))

        # Get appearance feature vector
        feature = track.features[-1] if track.features else None
        track_id = track.track_id

        # Persistent ID check
        if feature is not None:
            found_existing = False
            for existing_id, stored_feat in id_memory.items():
                sim = np.dot(feature, stored_feat) / (np.linalg.norm(feature) * np.linalg.norm(stored_feat))
                if sim > (1 - SIMILARITY_THRESHOLD):
                    track_id = existing_id
                    id_memory[existing_id] = feature  # update feature
                    found_existing = True
                    break
            if not found_existing:
                id_memory[track_id] = feature

        # Draw human box + ID
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Draw other objects (no IDs, just label)
    for obj in other_objects:
        bbox, conf, cls = obj
        x1, y1, w, h = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (255, 0, 0), 2)
        cv2.putText(frame, f"{model.names[cls]}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # FPS counter
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Human Tracker + Object Detection", frame)

    if cv2.waitKey(1) == 27:  # ESC key
        break

# Save persistent human IDs
with open(id_file, "wb") as f:
    pickle.dump(id_memory, f)

cap.release()
cv2.destroyAllWindows()
