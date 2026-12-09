"""Causal wav2vec2 / HuBERT features: frame f sees only the first f * 320 + 400 samples.

Each frame is the last position of a forward pass on its own prefix, with the
prefix normalised on its own, so no frame depends on future audio. Doing that
one prefix at a time costs one full forward pass per frame. Here the CNN and
feature projection still run per prefix (per-prefix input normalisation and
the first conv layer's group norm both depend on the prefix's length, so
padding would change them), but the Transformer runs on batches of prefixes,
right-padded and masked. The encoder zeroes masked positions before its
positional convolution, so a padded pass matches an unpadded one.

Verified for post-LN models (do_stable_layer_norm=False): facebook/wav2vec2-base,
facebook/wav2vec2-base-960h and facebook/hubert-base-ls960. Stable-layer-norm
models are refused because their L0 is a different tensor.
"""

import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

SAMPLE_RATE = 16000
HOP = 320
WIN = 400


def frame_count(n_samples):
    """Frames produced for `n_samples` of 16 kHz audio."""
    return n_samples // HOP


class CausalWav2Vec2Features:
    """All hidden states of every causal prefix of one utterance.

    `extractor(wav)` returns [L0, ..., Ln] as (len(wav) // 320, hidden) float32
    arrays, where layer i matches `hidden_states[i]` of a full forward pass.
    """

    def __init__(self, model, processor, device="cpu", batch_size=32):
        if model.config.do_stable_layer_norm:
            raise NotImplementedError("stable-layer-norm models are unverified: its L0 is not encoder.layer_norm's output")
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(cls, model_id, revision=None, device="cpu", batch_size=32):
        return cls(AutoModel.from_pretrained(model_id, revision=revision),
                   Wav2Vec2FeatureExtractor.from_pretrained(model_id, revision=revision), device, batch_size)

    def _embed(self, prefix):
        inputs = self.processor(prefix, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
        features = self.model.feature_extractor(inputs.to(self.device)).transpose(1, 2)
        if features.shape[1] == 0:
            raise ValueError(f"a {len(prefix)}-sample prefix is shorter than the {WIN}-sample receptive field")
        projected = self.model.feature_projection(features)
        # wav2vec2 returns (projected, normed features); HuBERT returns the projection alone.
        return (projected[0] if isinstance(projected, tuple) else projected)[0]

    def _encode(self, embeddings):
        """[L0, ..., Ln] as (B, T_max, H) for right-padded `embeddings`."""
        lengths = [len(e) for e in embeddings]
        hidden = torch.zeros(len(embeddings), max(lengths), embeddings[0].shape[-1], device=self.device)
        mask = torch.zeros(len(embeddings), max(lengths), dtype=torch.bool, device=self.device)
        for j, e in enumerate(embeddings):
            hidden[j, :len(e)] = e
            mask[j, :len(e)] = True
        # Wav2Vec2Encoder does not return hidden states itself; L0 is its input layer norm's output.
        states = []
        keep = lambda module, args, output: states.append(output[0] if isinstance(output, tuple) else output)
        hooks = [self.model.encoder.layer_norm.register_forward_hook(keep)]
        hooks += [layer.register_forward_hook(keep) for layer in self.model.encoder.layers]
        try:
            self.model.encoder(hidden, attention_mask=mask)
        finally:
            for hook in hooks:
                hook.remove()
        return states

    def __call__(self, wav):
        n_frames = frame_count(len(wav))
        layers = [[] for _ in range(self.model.config.num_hidden_layers + 1)]
        with torch.inference_mode():
            for start in range(0, n_frames, self.batch_size):
                frames = range(start, min(start + self.batch_size, n_frames))
                embeddings = [self._embed(wav[:f * HOP + WIN]) for f in frames]
                states = self._encode(embeddings)
                last = torch.tensor([len(e) - 1 for e in embeddings], device=self.device)
                rows = torch.arange(len(embeddings), device=self.device)
                for layer, state in zip(layers, states):
                    layer.append(state[rows, last].float().cpu().numpy())
        return [np.concatenate(layer) for layer in layers]


def reference_features(wav, processor, model):
    """The unbatched definition: one full forward pass per prefix. (layers, frames, hidden)."""
    frames = []
    for f in range(frame_count(len(wav))):
        inputs = processor(wav[:f * HOP + WIN], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=False)
        with torch.no_grad():
            outputs = model(**inputs.to(model.device), output_hidden_states=True)
        frames.append(np.stack([hs[0, -1, :].cpu().numpy() for hs in outputs.hidden_states]))
    return np.stack(frames).transpose(1, 0, 2)
