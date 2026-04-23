import cv2
import os
import numpy as np
import mediapipe as mp
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from collections import Counter, defaultdict, deque

# ===================== CONFIG =====================
VIDEO_OUT = "data/outputs/videos/face_recognized2.mp4"
FACES_DB = "data/faces_db"
FACES_DETECTED_DIR = "data/outputs/faces_detected"
ENCODINGS_PATH = "data/faces_db/encodings.pkl"

TOLERANCE = 0.90
SMOOTHING_FRAMES = 10

# ===================== MEDIAPIPE INIT =====================
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.8
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,  # FIXED
    refine_landmarks=True,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# ===================== TRACKING =====================
face_trackers = {}  # {id: (x,y)}
face_buffers = {}   # {id: deque}

# ===================== SETUP =====================

def setup_folders():
    os.makedirs(os.path.dirname(VIDEO_OUT), exist_ok=True)
    os.makedirs(FACES_DB, exist_ok=True)
    os.makedirs(FACES_DETECTED_DIR, exist_ok=True)

# ===================== LANDMARK UTILS =====================

# Use more stable landmark subset (eyes, nose, jaw, etc.)
KEY_POINTS = list(set([
    33, 133, 160, 159, 158, 157, 173,   # left eye
    362, 263, 387, 386, 385, 384, 398,  # right eye
    1, 2, 98, 327,                      # nose
    61, 291, 78, 308,                   # mouth
    234, 454, 93, 323, 132, 361         # face edges
]))

def normalize_embedding(landmarks):
    pts = np.array(landmarks)

    center = np.mean(pts, axis=0)
    pts = pts - center

    scale = np.linalg.norm(pts)
    if scale > 0:
        pts = pts / scale

    return pts.flatten()

def extract_embedding(landmarks):
    selected = [
        [landmarks[i].x, landmarks[i].y, landmarks[i].z]
        for i in KEY_POINTS
    ]
    return normalize_embedding(selected)

# ===================== ENCODINGS =====================

def load_or_create_encodings():

    if os.path.exists(ENCODINGS_PATH):
        print("Loading saved embeddings...")
        with open(ENCODINGS_PATH, 'rb') as f:
            return pickle.load(f)

    print("Creating face database...")

    known_embeddings = []
    known_names = []

    for person_name in os.listdir(FACES_DB):

        person_dir = os.path.join(FACES_DB, person_name)

        if not os.path.isdir(person_dir):
            continue

        img_files = [f for f in os.listdir(person_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        embeddings_for_person = []

        for img_file in img_files:

            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:

                landmarks = results.multi_face_landmarks[0].landmark
                embedding = extract_embedding(landmarks)
                embeddings_for_person.append(embedding)

        if embeddings_for_person:

            avg_embedding = np.mean(embeddings_for_person, axis=0)

            known_embeddings.append(avg_embedding)
            known_names.append(person_name)

            print(f"✅ {person_name} ({len(embeddings_for_person)} images)")

    with open(ENCODINGS_PATH, 'wb') as f:
        pickle.dump((known_embeddings, known_names), f)

    return known_embeddings, known_names

# ===================== SIMPLE TRACKING =====================

def get_face_id(x, y):
    global face_trackers

    for fid, (tx, ty) in face_trackers.items():
        if abs(x - tx) < 50 and abs(y - ty) < 50:
            face_trackers[fid] = (x, y)
            return fid

    new_id = len(face_trackers) + 1
    face_trackers[new_id] = (x, y)
    return new_id

# ===================== FRAME PROCESSING =====================

def process_face_frame(known_embeddings, known_names, frame, w, h):

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    face_counts = Counter()
    crops = []
    last_faces = {}

    if results.detections:

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x = max(0, int(bbox.xmin * w))
            y = max(0, int(bbox.ymin * h))
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x2 = min(w, x + width)
            y2 = min(h, y + height)

            face_roi = frame[y:y2, x:x2]

            if face_roi.size == 0:
                continue

            # ✅ process mesh PER FACE
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            mesh_results = face_mesh.process(face_rgb)

            best_match = "Unknown"
            best_sim = 0

            if mesh_results.multi_face_landmarks:

                landmarks = mesh_results.multi_face_landmarks[0].landmark
                embedding = extract_embedding(landmarks)

                for i, known_emb in enumerate(known_embeddings):

                    sim = cosine_similarity(
                        [embedding],
                        [known_emb]
                    )[0][0]

                    if sim > TOLERANCE and sim > best_sim:
                        best_sim = sim
                        best_match = known_names[i]

            # ✅ per-face smoothing
            fid = get_face_id(x, y)

            if fid not in face_buffers:
                face_buffers[fid] = deque(maxlen=SMOOTHING_FRAMES)

            face_buffers[fid].append(best_match)

            best_match = Counter(face_buffers[fid]).most_common(1)[0][0]

            face_counts[best_match] += 1

            # crop center square
            h_roi, w_roi = face_roi.shape[:2]
            size = min(h_roi, w_roi)

            y1 = (h_roi - size) // 2
            x1 = (w_roi - size) // 2

            crop = face_roi[y1:y1+size, x1:x1+size]
            crop = cv2.resize(crop, (256, 256))

            crops.append((best_sim, best_match, crop))
            last_faces[(x, y, x2, y2)] = best_match

    for (x1, y1, x2, y2), name in last_faces.items():

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return frame, face_counts, crops

# ===================== SAVE CROPS =====================

def save_face_crops(face_counts, crops):

    saved = 0
    crops_by_name = defaultdict(list)

    for sim, name, crop in crops:
        crops_by_name[name].append((sim, crop))

    for name, crop_list in crops_by_name.items():

        filename = f"{name}_100.0%.png"
        filepath = os.path.join(FACES_DETECTED_DIR, filename)

        if os.path.exists(filepath):
            continue

        best_crop = max(crop_list, key=lambda x: x[0])[1]

        cv2.imwrite(filepath, best_crop)
        saved += 1

    print(f"Saved {saved} new faces")