import cv2
import numpy as np
from collections import Counter
from datetime import datetime

from geofencev3 import load_yolo_model, setup_geofence, process_geofence_frame
from facerecogv3 import setup_folders, load_or_create_encodings, process_face_frame, save_face_crops
from email_alert import send_unknown_breach_email


USE_WEBCAM = True
VIDEO_IN = 0 if USE_WEBCAM else "data/test/varuntest2.mp4"
VIDEO_OUT = "data/outputs/videos/final_output.mp4"

GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM = 0.0, 0.0, 0.3, 1.0

SHOW_WINDOW = True

# enhancement toggle
ENHANCE_WHEN_PERSON_DETECTED = True

breach_state = False

'''
def enhance_frame(frame):
    """
    Lightweight real-time enhancement.
    This creates a visible quality difference.
    """

    # upscale
    frame = cv2.resize(frame, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)

    # sharpening
    kernel = np.array([
        [-1,-1,-1],
        [-1, 9,-1],
        [-1,-1,-1]
    ])

    frame = cv2.filter2D(frame, -1, kernel)

    # contrast boost
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
    frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    return frame
'''
def enhance_frame(frame):

    # light noise reduction (very fast)
    frame = cv2.GaussianBlur(frame, (3,3), 0)

    # unsharp masking (clean sharpening)
    blur = cv2.GaussianBlur(frame, (0,0), 2)
    frame = cv2.addWeighted(frame, 2.0, blur, -0.9, 0)

    # mild contrast boost
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)

    l = cv2.equalizeHist(l)

    frame = cv2.merge((l,a,b))
    frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)

    return frame

def init_globals():

    global yolo_model, known_embeddings, known_names
    global cap, w, h, out, geofence

    print("Loading models...")

    yolo_model = load_yolo_model()
    known_embeddings, known_names = load_or_create_encodings()

    cap = cv2.VideoCapture(VIDEO_IN)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        VIDEO_OUT,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (w, h)
    )

    geofence = setup_geofence(w, h, GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM)


def main():

    global breach_state

    init_globals()

    setup_folders()

    if len(known_embeddings) == 0:
        print("❌ No face database")
        return

    all_face_counts = Counter()
    all_crops = []

    print("Running FULL SYSTEM...")

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        # ---------------------------------------------------
        # STEP 1 — Detect person first (normal frame)
        # ---------------------------------------------------

        geo_check = process_geofence_frame(
            yolo_model,
            frame,
            geofence,
            None
        )

        person_detected = len(geo_check.track_ids) > 0

        # ---------------------------------------------------
        # STEP 2 — Apply enhancement if person present
        # ---------------------------------------------------

        if person_detected and ENHANCE_WHEN_PERSON_DETECTED:

            enhanced_frame = enhance_frame(frame)

            proc_w = enhanced_frame.shape[1]
            proc_h = enhanced_frame.shape[0]

        else:

            enhanced_frame = frame
            proc_w = w
            proc_h = h

        # ---------------------------------------------------
        # STEP 3 — Face recognition
        # ---------------------------------------------------

        face_frame, face_counts, crops = process_face_frame(
            known_embeddings,
            known_names,
            enhanced_frame,
            proc_w,
            proc_h
        )

        # ---------------------------------------------------
        # STEP 4 — Geofence drawing / tracking
        # ---------------------------------------------------

        geo_result = process_geofence_frame(
            yolo_model,
            face_frame,
            geofence,
            out
        )

        # ---------------------------------------------------
        # STEP 5 — Breach detection
        # ---------------------------------------------------

        if geo_result.breaches and not breach_state:

            breach_state = True

            if crops:

                best_crop = max(crops, key=lambda x: x[0])

                name = best_crop[1]
                face_crop = best_crop[2]

                if name == "Unknown":

                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    send_unknown_breach_email(
                        face_crop,
                        timestamp
                    )

        elif not geo_result.breaches:

            breach_state = False

        all_face_counts.update(face_counts)
        all_crops.extend(crops)

        # ---------------------------------------------------
        # STEP 6 — Display
        # ---------------------------------------------------

        if SHOW_WINDOW:

            cv2.imshow("FULL SYSTEM", geo_result.frame)

            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break

    cap.release()
    out.release()

    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    save_face_crops(all_face_counts, all_crops)

    print(f"✅ COMPLETE! Video: {VIDEO_OUT}")


if __name__ == "__main__":
    main()