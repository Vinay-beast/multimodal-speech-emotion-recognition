"""Checkpoint-compatible layers from multimodal_speech_emotion_recognition.ipynb."""

import torch
from torch import nn


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(hidden_dim, 256), nn.Tanh(), nn.Linear(256, 1))

    def forward(self, hidden_states, mask=None):
        scores = self.attention(hidden_states).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.sum(hidden_states * weights, dim=1)


class AcousticEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=768):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, hidden_dim),
        )

    def forward(self, x):
        return self.network(x)


class FusionModule(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.gate = nn.Sequential(nn.Linear(embed_dim * 3, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, audio, text, acoustic):
        x = torch.stack([audio, text, acoustic], dim=1)
        attention_output, _ = self.attention(x, x, x)
        x = self.norm(attention_output + x)
        concat = torch.cat([x[:, 0, :], x[:, 1, :], x[:, 2, :]], dim=-1)
        gate_logits = self.gate(concat)
        gate_weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)
        fused = torch.sum(x * gate_weights, dim=1)
        return (fused, gate_weights)


class EmotionVADModel(nn.Module):
    """
    Multitask network.

    Shared multimodal representation
            |
            +--> emotion classifier
            |
            +--> VAD regressor
    """

    def __init__(self, acoustic_input_dim, num_classes, embed_dim=768):
        super().__init__()
        self.acoustic_encoder = AcousticEncoder(input_dim=acoustic_input_dim, hidden_dim=embed_dim)
        self.fusion_module = FusionModule(embed_dim=embed_dim, num_heads=8)
        self.shared = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
        )
        self.emotion_head = nn.Linear(256, num_classes)
        self.vad_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 3), nn.Sigmoid(),
        )

    def forward(self, audio_embedding, text_embedding, acoustic_features):
        acoustic_embedding = self.acoustic_encoder(acoustic_features)
        fused, gate_weights = self.fusion_module(audio_embedding, text_embedding, acoustic_embedding)
        representation = self.shared(fused)
        emotion_logits = self.emotion_head(representation)
        vad_prediction = self.vad_head(representation)
        return (emotion_logits, vad_prediction, gate_weights)
