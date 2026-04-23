import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime
import cv2
import numpy as np

EMAIL_FROM = "varunboi60@gmail.com"
EMAIL_TO = "varunboi60@gmail.com"
SMTP_PASSWORD = "wgvi ieee pqum kmoh" # Gmail App Password

def send_unknown_breach_email(face_crop, timestamp):
    """Send Unknown breach with face image"""
    subject = "🚨 UNKNOWN PERSON GEOFENCE BREACH"
    body = f"""
🚨 UNKNOWN PERSON detected breaching geofence!

Time: {timestamp}
Status: HIGH PRIORITY - Unknown intruder
"""
    
    msg = MIMEMultipart()
    msg['Subject'] = subject
    msg['From'] = EMAIL_FROM
    msg['To'] = EMAIL_TO
    msg.attach(MIMEText(body))
    
    # Attach face image
    _, buffer = cv2.imencode('.jpg', face_crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img = MIMEImage(buffer.tobytes(), name="unknown_face.jpg")
    msg.attach(img)
    
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(EMAIL_FROM, SMTP_PASSWORD)
            server.send_message(msg)
        print("📧 Unknown breach email sent WITH image")
    except Exception as e:
        print(f"❌ Email failed: {e}")
