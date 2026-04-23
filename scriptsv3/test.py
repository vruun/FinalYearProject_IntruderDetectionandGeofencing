import cv2
import requests
import time
from collections import Counter

from scriptsv3.geofencev3 import load_yolo_model, setup_geofence, process_geofence_frame
from scriptsv3.facerecogv3 import (
    setup_folders,
    load_or_create_encodings,
    process_face_frame,
    save_face_crops
)

# ================= CONFIG =================
USE_WEBCAM = True
VIDEO_IN = 0 if USE_WEBCAM else "data/test/varuntest2.mp4"
VIDEO_OUT = "data/outputs/videos/full_systemoutput_withnef.mp4"

GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM = 0.0, 0.0, 0.5, 1.0

NEF_URL = "http://localhost:8080/nef/qos-request"
NEF_COOLDOWN_SECONDS = 10  # Once per event

# =========================================

def request_qos_from_nef(intruder_id, camera_id="cam01"):
    try:
        r = requests.post(
            NEF_URL,
            json={
                "intruder_id": intruder_id,
                "camera_id": camera_id
            },
            timeout=3
        )
        return r.status_code == 200
    except Exception as e:
        print("❌ NEF unreachable:", e)
        return False


def main():
    setup_folders()

    print("Loading models...")
    yolo_model = load_yolo_model()
    known_embeddings, known_names = load_or_create_encodings()

    if len(known_embeddings) == 0:
        print("❌ No face database")
        return

    cap = cv2.VideoCapture(VIDEO_IN)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        VIDEO_OUT,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (w, h)
    )

    geofence = setup_geofence(w, h, GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM)

    all_face_counts = Counter()
    all_crops = []

    last_nef_time = 0
    frame_id = 0

    print("SYSTEM RUNNING (Geofence → NEF → Face Save)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1

        # STEP 1: Geofence detection
        geo_result = process_geofence_frame(
            yolo_model,
            frame.copy(),
            geofence,
            out
        )

        final_frame = geo_result.frame

        # STEP 2: Any person detected → NEF (cooldown controlled)
        now = time.time()
        if geo_result.person_detected and (now - last_nef_time > NEF_COOLDOWN_SECONDS):

            print(f"🚨 Person detected at frame {frame_id}")
            print("Requesting QoS from NEF...")

            qos_granted = request_qos_from_nef(
                intruder_id=f"frame_{frame_id}",
                camera_id="cam01"
            )

            if qos_granted:
                print("✅ QoS GRANTED → Running face recognition")

                final_frame, face_counts, crops = process_face_frame(
                    known_embeddings,
                    known_names,
                    geo_result.frame,
                    w,
                    h,
                    out
                )

                all_face_counts.update(face_counts)
                all_crops.extend(crops)

                last_nef_time = now

        # Display
        if USE_WEBCAM:
            cv2.imshow("FULL SYSTEM (NEF-GATED)", final_frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    save_face_crops(all_face_counts, all_crops)
    print("✅ SYSTEM COMPLETE")


if __name__ == "__main__":
    main()