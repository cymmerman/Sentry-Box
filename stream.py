import cv2
import time
import ollama
from datetime import datetime
from ultralytics import YOLO
from flask import Flask, Response, request

model = YOLO("yolov8n_openvino_model/")
app = Flask(__name__)
cap = cv2.VideoCapture(0)

active_ids = set()
GRACE_PERIOD = 5
last_seen = {}

events = []

def log_event(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)
    events.append(line)
    with open("events.log", "a") as f:
        f.write(line + "\n")

def generate_frames():
    global active_ids, last_seen

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml",
            conf=0.4,
            iou=0.5
        )
        annotated_frame = results[0].plot()

        now = time.time()
        current_frame_ids = set()

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            for box, track_id in zip(boxes, boxes.id):
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])
                tid = int(track_id)

                if label == "person" and conf > 0.5:
                    current_frame_ids.add(tid)
                    last_seen[tid] = now

                    if tid not in active_ids:
                        active_ids.add(tid)
                        log_event(f"Person #{tid} detected - ENTERED")

        for tid in list(active_ids):
            if tid not in current_frame_ids:
                if now - last_seen.get(tid, 0) > GRACE_PERIOD:
                    active_ids.discard(tid)
                    log_event(f"Person #{tid} no longer detected - LEFT")

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return '''
    <html>
    <head>
        <title>Sentry Box</title>
        <style>
            body { background: #111; color: #eee; font-family: monospace; padding: 20px; }
            h1 { color: #4caf50; }
            .container { display: flex; gap: 30px; }
            .video { border: 2px solid #4caf50; }
            .events { background: #000; padding: 15px; border: 1px solid #444; width: 400px; height: 480px; overflow-y: scroll; }
            .status { font-size: 18px; margin-bottom: 10px; }
            .ask-box { margin-top: 20px; }
            #question { width: 500px; padding: 8px; background: #000; color: #0f0; border: 1px solid #4caf50; font-family: monospace; }
            #askBtn { padding: 8px 16px; background: #4caf50; color: #000; border: none; cursor: pointer; font-family: monospace; }
            #answer { margin-top: 15px; padding: 15px; background: #000; border: 1px solid #444; width: 700px; min-height: 40px; white-space: pre-wrap; }
        </style>
    </head>
    <body>
        <h1>Sentry Box Dashboard</h1>
        <div class="status" id="statusLine">People currently in frame: ''' + str(len(active_ids)) + '''</div>
        <div class="container">
            <img class="video" src="/video_feed" width="800">
            <div class="events" id="eventsBox">
                <h3>Recent Events</h3>
                <pre>''' + "\n".join(events[-30:][::-1]) + '''</pre>
            </div>
        </div>

        <div class="ask-box">
            <h3>Ask the Sentry Box</h3>
            <input type="text" id="question" placeholder="e.g. who was here today?">
            <button id="askBtn" onclick="askQuestion()">Ask</button>
            <div id="answer">Answers will appear here...</div>
        </div>

        <script>
        async function askQuestion() {
            const question = document.getElementById('question').value;
            const answerBox = document.getElementById('answer');
            answerBox.innerText = "Thinking...";

            const res = await fetch('/ask', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({question: question})
            });
            const data = await res.json();
            answerBox.innerText = data.answer;
        }
        </script>
    </body>
    </html>
    '''

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/ask', methods=['POST'])
def ask():
    question = request.json.get('question', '')

    try:
        with open('events.log', 'r') as f:
            log_contents = f.read()
    except FileNotFoundError:
        log_contents = "No events logged yet."

    recent_log = "\n".join(log_contents.strip().split("\n")[-200:])

    prompt = f"""Here is a security camera event log:

{recent_log}

Based only on this log, answer this question concisely in 1-3 sentences: {question}"""

    response = ollama.chat(
        model='llama3.2:3b',
        messages=[{'role': 'user', 'content': prompt}]
    )

    answer = response['message']['content']
    return {"answer": answer}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
