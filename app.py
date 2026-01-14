from flask import Flask, render_template, Response
import cv2
from deepface import DeepFace

app = Flask(__name__)

# Webcam
camera = cv2.VideoCapture(0)

# Face detector (STABLE)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Emotion to Emoji
EMOJI_MAP = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😡",
    "surprise": "🤯",
    "fear": "😨",
    "neutral": "😐",
    "disgust": "🤢"
}

frame_count = 0
current_emotion = "Detecting..."

def generate_frames():
    global frame_count, current_emotion

    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]

            # Analyze every 10th frame (PERFORMANCE + STABILITY)
            if frame_count % 10 == 0:
                try:
                    result = DeepFace.analyze(
                        face,
                        actions=["emotion"],
                        enforce_detection=False
                    )
                    emotion = result[0]["dominant_emotion"]
                    current_emotion = emotion
                except:
                    pass

            emoji = EMOJI_MAP.get(current_emotion, "")
            label = f"{current_emotion.upper()} {emoji}"

            # GREEN BOUNDING BOX (ALWAYS)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)

            cv2.putText(
                frame, label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        frame_count += 1

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        )

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

if __name__ == "__main__":
    app.run(debug=True)
