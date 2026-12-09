"""pytest test_causal_wav2vec2.py; set CAUSAL_W2V2_MODEL (e.g. facebook/hubert-base-ls960) to also check a real checkpoint."""

import os

import numpy as np
import pytest
import torch
from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from causal_wav2vec2 import CausalWav2Vec2Features, frame_count, reference_features


TINY = dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64, conv_dim=(16,) * 7,
            num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)


@pytest.fixture(scope="module", params=["wav2vec2", "hubert"])
def tiny_wav2vec2(request):
    """A small random wav2vec2 or HuBERT with the base models' architecture (group-norm CNN, post-LN encoder)."""
    classes = {"wav2vec2": (Wav2Vec2Config, Wav2Vec2Model), "hubert": (HubertConfig, HubertModel)}
    config_cls, model_cls = classes[request.param]
    torch.manual_seed(0)
    return model_cls(config_cls(**TINY, feat_extract_norm="group", do_stable_layer_norm=False)).eval(), Wav2Vec2FeatureExtractor(do_normalize=True, return_attention_mask=False)


@pytest.mark.parametrize("n_samples", [4000, 4050, 4300])  # 4050 % 320 < 80: the last prefix is truncated
def test_batched_prefixes_match_one_pass_per_frame(tiny_wav2vec2, n_samples):
    model, processor = tiny_wav2vec2
    wav = 0.1 * np.random.default_rng(n_samples).standard_normal(n_samples).astype(np.float32)
    layers = CausalWav2Vec2Features(model, processor, "cpu", batch_size=4)(wav)
    assert len(layers) == 4 and layers[0].shape == (frame_count(n_samples), 32)
    np.testing.assert_allclose(np.stack(layers), reference_features(wav, processor, model), rtol=1e-4, atol=1e-5)


def test_stable_layer_norm_is_refused():
    config = Wav2Vec2Config(**TINY, feat_extract_norm="layer", do_stable_layer_norm=True)
    with pytest.raises(NotImplementedError):
        CausalWav2Vec2Features(Wav2Vec2Model(config), Wav2Vec2FeatureExtractor())


@pytest.mark.skipif("CAUSAL_W2V2_MODEL" not in os.environ, reason="set CAUSAL_W2V2_MODEL to check a real checkpoint")
def test_real_checkpoint_matches_one_pass_per_frame():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    extractor = CausalWav2Vec2Features.from_pretrained(os.environ["CAUSAL_W2V2_MODEL"], batch_size=8)
    wav = 0.1 * np.random.default_rng(0).standard_normal(8000).astype(np.float32)
    np.testing.assert_allclose(np.stack(extractor(wav)), reference_features(wav, extractor.processor, extractor.model),
                               rtol=1e-3, atol=1e-4)
