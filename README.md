# Speech Emotion Recognition using HuBERT and DistilBERT

A local web app that predicts an emotion from a speech clip and its transcript. It classifies **angry, excited, frustrated, happy, neutral, and sad** and estimates **valence, arousal, and dominance** on a 1–5 scale.

## Run locally

Use Python 3.12. Put the three exported Colab files in an `artifacts/` folder at the project root.

| File | Purpose |
| --- | --- |
| `best_complete_model.pth` | Trained HuBERT, DistilBERT, audio pooling, and multimodal prediction weights |
| `acoustic_scaler.pkl` | Training-set normalization for the acoustic features |
| `label_encoder.pkl` | Emotion names in the checkpoint's class order |

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.venv\Scripts\python.exe` in the last two commands.

Open [127.0.0.1:5050](http://127.0.0.1:5050). Record or upload a clip, enter the transcript for its first 10 seconds, and select **Analyze speech**. The app can also use a model folder specified through `SPEECH_ARTIFACT_DIR`. On first inference it fetches the model configurations, audio processor configuration, and tokenizer from Hugging Face. The trained weights come from the local checkpoint. After those small files are cached, inference runs entirely on the machine.

Keep the model files from your trusted Colab export. The checkpoint and the two preprocessing files are excluded from Git.

## How the model works

| Component | Implementation and purpose |
| --- | --- |
| **HuBERT** | Encodes the 16 kHz waveform into contextual speech frames. Its audio representations capture information such as intonation and timing. Learned attention pooling combines the valid frames into one vector. |
| **DistilBERT** | Encodes the transcript into contextual token vectors. The text branch contributes what was said, which can clarify cues that are ambiguous in audio. The model mean-pools the valid tokens. |
| **Acoustic MLP** | Maps five standardized features into the same embedding size as the other branches. The features are speaking rate, mean and standard deviation of pitch, RMS, and relative dB. The MLP learns a nonlinear representation from these compact measurements. |
| **Attention and gated fusion** | Multi-head attention lets the three branches interact. A learned gate weights the branches for each clip, producing a shared representation for the output heads. |
| **Emotion and VAD heads** | The classifier predicts one of six labels. The regression head predicts valence (positivity), arousal (activation), and dominance (perceived control). The UI converts the VAD values back to the original 1–5 scale. |

[Final_code.ipynb](Final_code.ipynb) uses [IEMOCAP](https://huggingface.co/datasets/AbstractTTS/IEMOCAP), with Sessions 1–3 for training, Session 4 for validation, and Session 5 for testing. The scaler is fitted on training features. The model is trained jointly on categorical emotion and annotated VAD, and the checkpoint is selected using validation macro F1. The displayed emotion scores are softmax outputs.

The dataset supplied precomputed acoustic features. For new recordings, the app estimates the same five fields from the clip and transcript. The feature recipes may differ from those used in the dataset, which can affect predictions on uploaded audio.

The UI flags the stress-related pattern when valence is below 3 and arousal is above 3, and the engagement-related pattern when both are above 3. These threshold rules are indicators derived from the predicted ratings.
