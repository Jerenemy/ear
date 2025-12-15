import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tvm
import torchaudio
import gc
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image

# --- 1. MODEL ARCHITECTURE ---

class AudioEncoder(nn.Module):
    def __init__(self, model, sample_rate, embed_dim):
        super().__init__()
        self.model = model
        self.sample_rate = sample_rate
        self.embed_dim = embed_dim

    def forward(self, wav, sr):
        if isinstance(sr, torch.Tensor):
            sr = sr.item()
        if sr != self.sample_rate: 
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0) 
        
        with torch.no_grad():
            feats, _ = self.model.extract_features(wav)
            x = feats[-1].mean(dim=1) 
        return x

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1)

class AudioVisualCLIP(nn.Module):
    def __init__(self, image_encoder, audio_encoder, img_dim=2048, audio_dim=768, embed_dim=512):
        super().__init__()
        self.image_encoder = image_encoder
        self.audio_encoder = audio_encoder
        self.image_proj = ProjectionHead(img_dim, embed_dim)
        self.audio_proj = ProjectionHead(audio_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor((1 / 0.07)).log())

    def encode_image(self, images):
        with torch.no_grad():
            feats = self.image_encoder(images)
        return self.image_proj(feats)

    def encode_audio(self, audio, sr):
        audio_feats = self.audio_encoder(audio, sr)
        return self.audio_proj(audio_feats)


# --- 2. SERVER SETUP ---

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, 'dataset')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'pretrained_models', 'best_audio_visual_clip.pt')
CACHE_PATH = os.path.join(BASE_DIR, 'indexed_db.pt')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
    print("Running on GPU")
else:
    print("Running on CPU")


# --- 3. INITIALIZE MODEL ---

print("Initializing model architecture...")

resnet_weights = tvm.models.ResNet50_Weights.IMAGENET1K_V2
resnet = tvm.models.resnet50(weights=resnet_weights).eval()
image_encoder = torch.nn.Sequential(*(list(resnet.children())[:-1]), torch.nn.Flatten(1))
img_transforms = resnet_weights.transforms()

bundle = torchaudio.pipelines.WAV2VEC2_BASE
w2v = bundle.get_model().eval()
with torch.no_grad():
    dummy = torch.zeros(1, bundle.sample_rate)
    feats, _ = w2v.extract_features(dummy)
    d_a = feats[-1].shape[-1]
audio_encoder = AudioEncoder(w2v, bundle.sample_rate, d_a)

model = AudioVisualCLIP(image_encoder, audio_encoder, audio_dim=d_a, embed_dim=512)
model.to(device)

if os.path.exists(MODEL_PATH):
    print(f"Loading weights from {MODEL_PATH}...")
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
else:
    print(f"ERROR: Model file not found at {MODEL_PATH}")
    exit(1)


# --- 4. INDEX DATASET ---

DB_METADATA = [] 
DB_TENSOR = None
MAX_AUDIO_SEC = 10 

def index_dataset():
    global DB_METADATA, DB_TENSOR

    # Try loading cache
    if os.path.exists(CACHE_PATH):
        print(f"Found cached database at {CACHE_PATH}!")
        try:
            cache_data = torch.load(CACHE_PATH, map_location=device)
            DB_METADATA = cache_data['metadata']
            DB_TENSOR = cache_data['tensor']
            print(f"Success! Loaded {len(DB_METADATA)} items.")
            return 
        except Exception as e:
            print(f"Cache corrupted ({e}), rebuilding...")

    print(f"Indexing dataset at {DATASET_ROOT}...")
    DB_EMBEDDINGS = []
    
    # Audio
    audio_files = glob.glob(os.path.join(DATASET_ROOT, 'audio', '**', '*.wav'), recursive=True)
    for i, fpath in enumerate(audio_files):
        try:
            wav, sr = torchaudio.load(fpath)
            max_frames = int(sr * MAX_AUDIO_SEC)
            if wav.shape[1] > max_frames: wav = wav[:, :max_frames]
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            wav = wav.to(device)
            
            emb = model.encode_audio(wav, sr).detach().cpu()
            
            rel_path = os.path.relpath(fpath, DATASET_ROOT).replace('\\', '/')
            DB_METADATA.append({ "type": "audio", "url": f"/data/{rel_path}", "label": rel_path.split('/')[1] })
            DB_EMBEDDINGS.append(emb)

            if i % 50 == 0: gc.collect()
        except Exception as e:
            print(f"Skipping audio {fpath}: {e}")

    # Images
    image_files = glob.glob(os.path.join(DATASET_ROOT, 'frames', '**', '*.jpg'), recursive=True)
    for i, fpath in enumerate(image_files):
        try:
            img = Image.open(fpath).convert("RGB")
            tensor = img_transforms(img).unsqueeze(0).to(device)
            emb = model.encode_image(tensor).detach().cpu()
            
            rel_path = os.path.relpath(fpath, DATASET_ROOT).replace('\\', '/')
            DB_METADATA.append({ "type": "image", "url": f"/data/{rel_path}", "label": rel_path.split('/')[1] })
            DB_EMBEDDINGS.append(emb)
            
            if i % 50 == 0: gc.collect()
        except Exception as e:
            print(f"Skipping image {fpath}: {e}")

    if len(DB_EMBEDDINGS) > 0:
        DB_TENSOR = torch.cat(DB_EMBEDDINGS, dim=0).to(device)
        print(f"Saving cache to {CACHE_PATH}...")
        torch.save({ 'metadata': DB_METADATA, 'tensor': DB_TENSOR }, CACHE_PATH)
    else:
        print("Warning: No files found in dataset.")

index_dataset()


# --- 5. ROUTES ---

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/data/<path:filename>')
def serve_data(filename):
    return send_from_directory(DATASET_ROOT, filename)

@app.route('/query', methods=['POST'])
def query_endpoint():
    if 'file' not in request.files: return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    if file.filename == '': return jsonify({'error': 'No file'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        query_emb = None
        query_type = ""
        
        # 1. Embed the Query
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            query_type = "image"
            img = Image.open(filepath).convert("RGB")
            tensor = img_transforms(img).unsqueeze(0).to(device)
            query_emb = model.encode_image(tensor)
            
        # UPDATE: Added .webm support for browser recordings
        elif filename.lower().endswith(('.wav', '.mp3', '.webm', '.mp4', '.m4a')):
            query_type = "audio"
            wav, sr = torchaudio.load(filepath)
            max_frames = int(sr * MAX_AUDIO_SEC)
            if wav.shape[1] > max_frames: wav = wav[:, :max_frames]
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            wav = wav.to(device)
            query_emb = model.encode_audio(wav, sr)
        else:
            return jsonify({'error': 'Unsupported file type'}), 400

        # 2. Similarity Search (Fetch top 100 to ensure we have enough of both types)
        similarities = (query_emb @ DB_TENSOR.T).squeeze(0)
        topk_scores, topk_indices = torch.topk(similarities, min(100, len(DB_METADATA)))
        
        same_modality_results = []
        cross_modality_results = []
        
        # 3. Filter into buckets
        for score, idx in zip(topk_scores, topk_indices):
            item = DB_METADATA[idx.item()]
            result_obj = {
                "type": item['type'],
                "url": item['url'],
                "label": item['label'],
                "score": round(score.item(), 3)
            }
            
            if item['type'] == query_type:
                if len(same_modality_results) < 5:
                    same_modality_results.append(result_obj)
            else:
                if len(cross_modality_results) < 5:
                    cross_modality_results.append(result_obj)
            
            # Stop if both buckets are full
            if len(same_modality_results) >= 5 and len(cross_modality_results) >= 5:
                break

        return jsonify({
            "query_type": query_type,
            "same_modality": same_modality_results,
            "cross_modality": cross_modality_results
        })

    except Exception as e:
        print(e)
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == '__main__':
    app.run(debug=True, port=5000)