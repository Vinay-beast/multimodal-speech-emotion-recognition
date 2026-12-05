"""Run the speech emotion interface at http://127.0.0.1:5050."""

from pathlib import Path
import os
from threading import Lock

from flask import Flask, jsonify, request

from inference import ROOT, ARTIFACT_NAMES, SpeechEmotionRecognizer, read_audio

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
artifact_directory = Path(os.environ.get("SPEECH_ARTIFACT_DIR", ROOT / "artifacts"))
recognizer = None
model_lock = Lock()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def health():
    missing = [name for name in ARTIFACT_NAMES if not (artifact_directory / name).is_file()]
    return jsonify(ready=not missing, missing=missing)


@app.post("/api/predict")
def predict():
    global recognizer
    transcript = request.form.get("transcript", "").strip()
    audio = request.files.get("audio")
    if not transcript or len(transcript) > 4000:
        return jsonify(error="Enter a transcript between 1 and 4,000 characters."), 400
    if audio is None:
        return jsonify(error="Record or upload an audio clip."), 400
    try:
        waveform = read_audio(audio.stream)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    with model_lock:
        if recognizer is None:
            try:
                recognizer = SpeechEmotionRecognizer(artifact_directory)
            except (FileNotFoundError, OSError) as exc:
                app.logger.warning("Model setup failed: %s", exc)
                return jsonify(error=str(exc)), 503
            except Exception:
                app.logger.exception("Failed to load the speech model")
                return jsonify(error="Could not load the saved model and preprocessing files."), 500
        try:
            return jsonify(recognizer.predict(waveform, transcript))
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify(error="Prediction failed. Try a new clip."), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="Audio uploads must be smaller than 32 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
