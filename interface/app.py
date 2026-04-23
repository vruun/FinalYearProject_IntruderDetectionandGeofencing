import os
import sys
import cv2
import numpy as np

from flask import Flask, render_template, Response, jsonify, request
from datetime import datetime

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from scriptsv3.geofencev3 import load_yolo_model, setup_geofence, process_geofence_frame
from scriptsv3.facerecogv3 import setup_folders, load_or_create_encodings, process_face_frame
from scriptsv3.email_alert import send_unknown_breach_email

app = Flask(__name__)

USE_WEBCAM = True
VIDEO_IN = 0 if USE_WEBCAM else "data/test/varuntest2.mp4"
VIDEO_OUT = os.path.join(ROOT_DIR, "data/outputs/videos/dashboard_output.mp4")

# DEFAULT GEOFENCE
GEO_LEFT = 0.0
GEO_TOP = 0.0
GEO_RIGHT = 0.3
GEO_BOTTOM = 1.0

breach_state = False
system_running = False

latest_face_crop = None
latest_face_time = None
latest_face_name = None


def init_globals():
    global yolo_model, known_embeddings, known_names
    print("Loading models...")
    yolo_model = load_yolo_model()
    known_embeddings, known_names = load_or_create_encodings()
    setup_folders()
    print("System ready")


init_globals()


def start_system():
    global cap, out, w, h, geofence, system_running

    if system_running:
        return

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

    system_running = True
    print("System STARTED")


def stop_system():
    global system_running
    if not system_running:
        return

    cap.release()
    out.release()
    system_running = False
    print("System STOPPED")


def generate_frames():
    global breach_state, latest_face_crop, latest_face_time, latest_face_name

    while True:

        if not system_running:
            blank = np.ones((480, 640, 3), dtype=np.uint8) * 255
            ret, buffer = cv2.imencode(".jpg", blank)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                   buffer.tobytes() + b"\r\n")
            continue

        ret, frame = cap.read()
        if not ret:
            break

        face_frame, face_counts, crops = process_face_frame(
            known_embeddings, known_names, frame, w, h
        )

        geo_result = process_geofence_frame(
            yolo_model,
            face_frame,
            geofence,
            out
        )

        if geo_result.breaches and not breach_state:
            breach_state = True

            if crops:
                best_crop = max(crops, key=lambda x: x[0])

                name = best_crop[1]
                face_crop = best_crop[2]
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                latest_face_crop = face_crop
                latest_face_time = timestamp
                latest_face_name = name

                if name == "Unknown":
                    send_unknown_breach_email(face_crop, timestamp)

        elif not geo_result.breaches:
            breach_state = False

        ret, buffer = cv2.imencode(".jpg", geo_result.frame)

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/geofence_editor")
def geofence_editor():
    return render_template("geofence_editor.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/geofence_frame")
def geofence_frame():
    cap = cv2.VideoCapture(VIDEO_IN)
    ret, frame = cap.read()
    cap.release()

    ret, buffer = cv2.imencode(".jpg", frame)

    return Response(buffer.tobytes(), mimetype="image/jpeg")


@app.route("/get_geofence")
def get_geofence():
    return jsonify({
        "left": GEO_LEFT,
        "top": GEO_TOP,
        "right": GEO_RIGHT,
        "bottom": GEO_BOTTOM
    })


@app.route("/save_geofence", methods=["POST"])
def save_geofence():
    global GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM

    data = request.json

    GEO_LEFT = float(data["left"])
    GEO_TOP = float(data["top"])
    GEO_RIGHT = float(data["right"])
    GEO_BOTTOM = float(data["bottom"])

    print("Updated Geofence:", GEO_LEFT, GEO_TOP, GEO_RIGHT, GEO_BOTTOM)

    return jsonify({"status": "saved"})


@app.route("/latest_face")
def latest_face():

    if latest_face_crop is None:
        return "", 204

    ret, buffer = cv2.imencode(".jpg", latest_face_crop)

    return Response(buffer.tobytes(), mimetype="image/jpeg")


@app.route("/latest_info")
def latest_info():

    if latest_face_time is None:
        return jsonify({"time": "No breach yet", "name": ""})

    return jsonify({
        "time": latest_face_time,
        "name": latest_face_name
    })


@app.route("/start", methods=["POST"])
def start():
    start_system()
    return jsonify({"status": "started"})


@app.route("/stop", methods=["POST"])
def stop():
    stop_system()
    return jsonify({"status": "stopped"})


if __name__ == "__main__":
    app.run(debug=True, threaded=True)