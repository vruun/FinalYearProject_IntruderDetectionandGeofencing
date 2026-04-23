from flask import Flask, request, jsonify
from tkinter import messagebox
import tkinter as tk

app = Flask(__name__)

@app.route("/nef/qos-request", methods=["POST"])
def qos_request():
    data = request.json

    intruder_id = data.get("intruder_id", "unknown")
    camera_id = data.get("camera_id", "unknown")

    # Show dialog box
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo(
        "NEF Emulator",
        f"QoS GRANTED\n\nIntruder: {intruder_id}\nCamera: {camera_id}"
    )
    root.destroy()

    return jsonify({
        "qosStatus": "GRANTED",
        "qfi": 9,
        "message": "QoS granted for detected intruder"
    }), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)