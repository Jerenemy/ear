# Ear App Overview

High-level: `ear-website/app.py` runs a Flask server that does cross-modal retrieval. You upload audio or an image; it embeds the query with a CLIP-style model (ResNet-50 + Wav2Vec2 + projection heads) and returns the nearest items from a pre-indexed local dataset (audio clips and video frames). There is no classifier head—everything is nearest-neighbor search in the shared embedding space.

## How indexing works
- At startup, `index_dataset()` scans `ear-website/dataset/`:
  - Audio: `dataset/audio/**.wav` are trimmed/mono-ized to ≤10 s and embedded via `model.encode_audio(...)`.
  - Images: `dataset/frames/**.jpg` are embedded via `model.encode_image(...)`.
- Each item saves metadata: `{"type": "audio" | "image", "url": "/data/<rel_path>", "label": <second path component>}`.
- Embeddings are concatenated into `DB_TENSOR` (CPU/GPU) and cached to `indexed_db.pt` so restarts avoid recompute.
- Model weights are loaded from `pretrained_models/best_audio_visual_clip.pt`; heavy encoders are ResNet-50 (ImageNet) and Wav2Vec2 base, plus learnable projection heads.

## Query flow
- Endpoint: `POST /query` with an uploaded file.
- File handling:
  - Images (`.jpg/.jpeg/.png`): transformed with the ResNet weights’ preprocessing and embedded with `encode_image`.
  - Audio (`.wav/.mp3/.webm/.mp4/.m4a`): loaded with torchaudio, downmixed to mono, clipped to 10 s, resampled inside `AudioEncoder` if needed, then embedded with `encode_audio`.
- Retrieval:
  - Compute dot-product similarity between the query embedding and `DB_TENSOR` (embeddings are normalized, so this is cosine).
  - Take top-k (up to 100) and split into two buckets: same-modality and cross-modality. Return up to 5 from each with scores and labels.

## Classification vs zero-shot
- This is retrieval, not classification: there is no softmax over classes. Results are the nearest neighbors in the indexed set.
- It behaves “zero-shot” only to the extent the indexed set covers what you care about; unseen concepts won’t appear unless similar items already exist in `dataset/`.
- Labels shown are derived from folder names (second path component), not from a trained classifier.

## Practical usefulness
- Good for: browsing/searching a curated dataset across modalities (e.g., find frames similar to a hummed melody, or audio clips similar to an uploaded image/scene).
- Not suited for: open-world tagging, strict genre/instrument classification, or production-scale retrieval without further indexing (e.g., ANN) and larger coverage.
- Performance depends on the quality/size of `dataset/` and the pretrained projection weights loaded from `pretrained_models/best_audio_visual_clip.pt`.
