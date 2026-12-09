# Batched causal wav2vec2 / HuBERT features

Causal features put frame *f* at the last position of a forward pass on the first `f·320 + 400` samples, with each prefix normalised on its own, so no frame sees future audio. The straightforward way (`reference_features`) costs one full forward pass per frame.

`CausalWav2Vec2Features` gives the same output (within ~1e-4) with the Transformer batched:

- **Still one prefix at a time:** input normalisation, CNN and feature projection. Per-prefix normalisation and the first conv layer's group norm both depend on the prefix's length, so padding would change them.
- **Batched:** the Transformer encoder, over `batch_size` prefixes, right-padded and masked. The encoder zeroes masked positions before its positional convolution, so a padded pass matches an unpadded one. Layer outputs are captured with forward hooks, and only each prefix's last position is kept.

```python
from causal_wav2vec2 import CausalWav2Vec2Features

extractor = CausalWav2Vec2Features.from_pretrained("facebook/wav2vec2-base-960h", device="cuda", batch_size=32)
layers = extractor(wav)   # 16 kHz float32 mono -> [L0, ..., L12], each (len(wav) // 320, 768)
```

Layer *i* matches `hidden_states[i]` of a full forward pass of the same model.

## Checking it

```
pytest test_causal_wav2vec2.py                                               # tiny random model
CAUSAL_W2V2_MODEL=facebook/wav2vec2-base-960h pytest test_causal_wav2vec2.py   # plus a real checkpoint
```

The equivalence depends on transformers internals, so rerun the tests after upgrading. Tested with torch 2.14.1 and transformers 5.20.1. For exact agreement on GPU, turn TF32 off (`torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False`).

**Scope.** Verified for post-LN models (`do_stable_layer_norm=False`): `facebook/wav2vec2-base`, `facebook/wav2vec2-base-960h` and `facebook/hubert-base-ls960`. Stable-layer-norm models, such as `wav2vec2-large-960h-lv60-self` and the HuBERT large checkpoints, are refused, because there `encoder.layer_norm` runs after the last layer, so the L0 hook would capture the wrong tensor.

## Cost

Total work still grows with the square of utterance length, because the Transformer runs once per prefix. Measured so far:

- **CPU, 12 threads:** 127 frames of TIMIT with wav2vec2-base took 10.5 s batched against 18.9 s for one pass per frame (1.8×). Max abs difference 5e-5.
- **GPU, Titan V, batch 32:** 499 TIMIT sentences (50,856 frames) with wav2vec2-base-960h took about 2m45s.

From [hans/word-circles@a587e8c](https://github.com/hans/word-circles/blob/a587e8c34bcc2991c9583eb5b7fae0999d78e0f0/src/word_circles/causal.py), which also has an HDF5 cache writer and parity checks against per-frame extraction.
