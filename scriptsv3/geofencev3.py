import cv2
import os
from ultralytics import YOLO
from collections import namedtuple

GeofenceResult = namedtuple('GeofenceResult', ['frame', 'breaches', 'track_ids'])

# ---------------- CONFIG ---------------- #
MODEL_PATH = "models/person_detection/yolov8n.pt"

def setup_geofence(w, h, geo_left=0.0, geo_top=0.0, geo_right=0.5, geo_bottom=1.0):
    """Setup geofence coordinates"""
    return {
        'x1': int(geo_left * w),
        'y1': int(geo_top * h),
        'x2': int(geo_right * w),
        'y2': int(geo_bottom * h)
    }

def load_yolo_model():
    """Load YOLO model once"""
    return YOLO(MODEL_PATH)

def process_geofence_frame(model, frame, geofence, out_writer=None):
    """Process single frame with geofencing - FIXED: clean frame for face rec"""
    # YOLO on clean frame copy (don't modify original)
    results = model.track(frame.copy(), persist=True, classes=[0], conf=0.4, verbose=False)
    
    # Display frame for drawing only (face rec gets clean frame)
    display_frame = frame.copy()
    
    # Draw geofence on display only
    cv2.rectangle(display_frame, (geofence['x1'], geofence['y1']), 
                  (geofence['x2'], geofence['y2']), (0, 0, 255), 1)
    
    breaches = []
    track_ids = []
    
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            track_id = int(box.id[0]) if box.id is not None else -1
            
            # Check breach
            breach = not (x2 < geofence['x1'] or x1 > geofence['x2'] or 
                         y2 < geofence['y1'] or y1 > geofence['y2'])
            color = (0, 0, 255) if breach else (0, 255, 0)
            
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            
            if breach:
                cv2.putText(display_frame, f"ID {track_id} BREACH", (x1, max(15, y1-5)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                breaches.append(track_id)
            else:
                cv2.putText(display_frame, f"ID {track_id}", (x1, max(15, y1-5)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            track_ids.append(track_id)
    
    if out_writer:
        out_writer.write(display_frame)
    
    return GeofenceResult(display_frame, breaches, track_ids)

# ---------------- STANDALONE EXECUTION ---------------- #
if __name__ == "__main__":
    USE_WEBCAM = True
    VIDEO_FILE = "data/test/12.avi"
    VIDEO_OUT = "data/outputs/videos/webcam3_geofence.mp4"
    SAVE_OUTPUT = True
    
    VIDEO_IN = 0 if USE_WEBCAM else VIDEO_FILE
    cap = cv2.VideoCapture(VIDEO_IN)
    
    fps = 20 if USE_WEBCAM else cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if SAVE_OUTPUT:
        os.makedirs(os.path.dirname(VIDEO_OUT), exist_ok=True)
        out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    else:
        out = None
    
    geofence = setup_geofence(w, h)
    model = load_yolo_model()
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        result = process_geofence_frame(model, frame, geofence, out)
        
        cv2.imshow("Geofence Tracking", result.frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Processed {frame_count} frames...")
    
    cap.release()
    if out: out.release()
    cv2.destroyAllWindows()
    print(f"✅ Done. Output: {VIDEO_OUT if SAVE_OUTPUT else 'Not saved'}")
