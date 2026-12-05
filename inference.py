"""Local inference with the trained notebook checkpoint."""

from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, AutoTokenizer, HubertModel

from speech_model import AttentionPooling, EmotionVADModel

ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
MAX_SECONDS = 10
VAD_NAMES = ("valence", "arousal", "dominance")
ARTIFACT_NAMES = ("best_complete_model.pth", "acoustic_scaler.pkl", "label_encoder.pkl")
AUDIO_REPO = "facebook/hubert-base-ls960"
TEXT_REPO = "distilbert/distilbert-base-uncased"


def model_assets(repo, filenames):
    directory = ROOT / "assets" / repo.split("/")[-1]
    directory.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        destination = directory / filename
        if destination.is_file():
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            temporary.write(data)
        Path(temporary.name).replace(destination)
    return directory


def read_audio(stream):
    try:
        with sf.SoundFile(stream) as audio:
            sample_rate = audio.samplerate
            waveform = audio.read(sample_rate * MAX_SECONDS, dtype="float32", always_2d=True).mean(axis=1)
    except (sf.SoundFileError, ValueError) as exc:
        raise ValueError("Could not read this audio. Try a WAV, MP3, FLAC, or Ogg file.") from exc
    if not np.isfinite(waveform).all() or len(waveform) < sample_rate * 0.3:
        raise ValueError("Use at least 0.3 seconds of valid audio.")
    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    if np.max(np.abs(waveform)) < 1e-5:
        raise ValueError("This clip is silent. Record or upload a clip containing speech.")
    return waveform


def acoustic_features(waveform, transcript):
    """Estimate the five acoustic fields supplied by the training dataset."""
    pitch = librosa.yin(waveform, fmin=50, fmax=650, sr=SAMPLE_RATE, frame_length=1024, hop_length=160)
    frame_rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=160)[0]
    voiced = pitch[(frame_rms >= frame_rms.max() * 0.1) & (frame_rms > 1e-5) & (pitch < 625)]
    rms = float(frame_rms.mean())
    relative_db = float(librosa.amplitude_to_db(frame_rms, ref=np.max).mean())
    duration = len(waveform) / SAMPLE_RATE
    speaking_rate = len(re.findall(r"[A-Za-z]", transcript)) / duration
    return np.array([[
        speaking_rate,
        voiced.mean() if len(voiced) else 0.0,
        voiced.std() if len(voiced) else 0.0,
        rms,
        relative_db,
    ]], dtype=np.float32)


class SpeechEmotionRecognizer:
    def __init__(self, artifact_directory):
        paths = [artifact_directory / name for name in ARTIFACT_NAMES]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files in {artifact_directory}: {', '.join(missing)}")

        checkpoint_path, scaler_path, encoder_path = paths
        self.scaler = joblib.load(scaler_path)
        self.labels = joblib.load(encoder_path).classes_.tolist()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))

        audio_assets = model_assets(AUDIO_REPO, ("config.json", "preprocessor_config.json"))
        text_assets = model_assets(TEXT_REPO, ("config.json", "tokenizer.json", "tokenizer_config.json"))
        self.audio_processor = AutoFeatureExtractor.from_pretrained(audio_assets)
        self.tokenizer = AutoTokenizer.from_pretrained(text_assets)
        audio_config = AutoConfig.from_pretrained(audio_assets)
        hidden_size = audio_config.hidden_size
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)

        self.audio_encoder = self._load(HubertModel(audio_config), checkpoint["hubert_state"])
        self.text_encoder = self._load(AutoModel.from_config(AutoConfig.from_pretrained(text_assets)), checkpoint["text_state"])
        self.audio_pool = self._load(AttentionPooling(hidden_size), checkpoint["audio_pooling_state"])
        head = EmotionVADModel(self.scaler.n_features_in_, len(self.labels), hidden_size)
        self.head = self._load(head, checkpoint["model_state"])

    def _load(self, module, weights):
        module.load_state_dict(weights, assign=True)
        return module.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, waveform, transcript):
        audio_inputs = self.audio_processor(
            waveform, sampling_rate=SAMPLE_RATE, return_attention_mask=True, return_tensors="pt"
        ).to(self.device)
        audio_frames = self.audio_encoder(**audio_inputs).last_hidden_state
        valid_lengths = self.audio_encoder._get_feat_extract_output_lengths(audio_inputs.attention_mask.sum(dim=-1))
        frame_ids = torch.arange(audio_frames.size(1), device=self.device)
        audio_vector = self.audio_pool(audio_frames, frame_ids.unsqueeze(0) < valid_lengths.unsqueeze(1))

        text_inputs = self.tokenizer(transcript, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        text_frames = self.text_encoder(**text_inputs).last_hidden_state
        mask = text_inputs.attention_mask.unsqueeze(-1)
        text_vector = (text_frames * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        features = self.scaler.transform(acoustic_features(waveform, transcript))
        acoustic = torch.from_numpy(features).to(self.device)
        logits, vad, _ = self.head(audio_vector, text_vector, acoustic)
        scores = logits[0].softmax(dim=-1).cpu().tolist()
        emotion_scores = sorted(zip(self.labels, scores), key=lambda item: item[1], reverse=True)
        ratings = dict(zip(VAD_NAMES, (vad[0] * 4 + 1).cpu().tolist()))
        if ratings["arousal"] > 3 and ratings["valence"] < 3:
            indicator = "Stress-related"
        elif ratings["arousal"] > 3 and ratings["valence"] > 3:
            indicator = "Engagement-related"
        else:
            indicator = "Neither flagged"
        return {
            "emotion": emotion_scores[0][0],
            "scores": [{"label": label, "score": score} for label, score in emotion_scores],
            "vad": ratings,
            "indicator": indicator,
        }
