import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort



INPUT_PATH = "../input/input.mp4"
OUTPUT_PATH = "../output/output_video.mp4"

CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.5


model = YOLO("yolov8m.pt")

# INIT TRACKER

tracker = DeepSort(
    max_age=40,
    n_init=3,
    max_cosine_distance=0.2,
    nn_budget=100
)

# VIDEO SETUP (MP4 FIXED)
cap = cv2.VideoCapture(INPUT_PATH)

if not cap.isOpened():
    print("Error opening input video")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Fix FPS issue
if fps == 0 or fps is None:
    fps = 25
fps = int(fps)

print(f"Video Info → Width: {width}, Height: {height}, FPS: {fps}")

# Use mp4v codec
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

if not out.isOpened():
    print("ERROR: VideoWriter failed to open!")
    exit()

# PROCESS VIDEO

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Ensure frame is valid
    frame = cv2.resize(frame, (width, height))
    frame = frame.astype('uint8')

    # DETECTION
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)[0]

    detections = []

    if results.boxes is not None:
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        for box, score, cls in zip(boxes, scores, classes):
            if int(cls) == 0:  # person class only
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                detections.append(([x1, y1, w, h], score, 'person'))

    # TRACKING

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = track.to_ltrb()

        x1, y1, x2, y2 = int(l), int(t), int(r), int(b)

        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # DRAW ID
        cv2.putText(frame, f"ID {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    # WRITE FRAME
    out.write(frame)

    if frame_count % 30 == 0:
        print(f"Processed {frame_count} frames...")


# RELEASE RESOURCES
cap.release()
out.release()
cv2.destroyAllWindows()

print("SUCCESS: Video saved at:", OUTPUT_PATH)