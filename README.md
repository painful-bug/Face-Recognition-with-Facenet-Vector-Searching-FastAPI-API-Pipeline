# Face Recognition Upgraded (Qdrant + FastAPI)

Real‑time, incrementally trainable face recognition system combining:

- Face detection: `MTCNN` (facenet-pytorch)
- Embeddings: `InceptionResnetV1` (VGGFace2 pretrained, 512‑D)
- Vector similarity search: **Qdrant** (cosine similarity)
- Optional SVM classifier (confidence layer; currently distance-first)
- API layer: **FastAPI** + PostgreSQL (stores original training images) 
- Incremental updates: add a single image → immediately searchable (no full re‑index) 
- Annotated recognition output image generation

---
## ✨ Key Features
- Vector DB powered (Qdrant) instead of brute KNN — scalable & fast.
- Incremental ingestion endpoint (`/train`) retrains classifier (if viable) after each image.
- Automatic face detection, alignment, embedding, and storage.
- Distance gating with adaptive thresholds (cosine distance < 0.35 ≈ match).
- Returns annotated image for recognition (`/recognize`).
- Dataset bootstrap via Kaggle (auto-download on first run) — can be replaced with your own.
- Clean memory handling + device aware (CPU/GPU) execution.
- Modular code: separation of concerns (config, db, crud, models, FR core, API layer).

---
## 🗂 Project Structure
```
face-recognition-upgraded/
  api.py                # FastAPI service (train + recognize)
  final_fr.py           # Core FaceRecognitionSystem class
  qdrant_util.py        # QdrantDB wrapper (expected – ensure present)
  config.py             # Pydantic settings (env / .env)
  db.py                 # SQLAlchemy engine + session
  models.py             # ORM model for stored images
  schemas.py            # Pydantic response / request models
  crud.py               # Persistence & temp file utilities
  requirements.txt      # Python dependencies
  faces/                # Temp & uploaded/train staging dir
  output/               # Annotated recognition output images
  images/ or Dataset/   # (Optional) Local dataset root (if not using Kaggle path)
```
> NOTE: `qdrant_util.py` is referenced in `final_fr.py` (ensure it provides: init/create collection, insert_embeddings, search_embeddings, get_all_embeddings, delete_all_vectors, db_exists).

---
## 🔧 Installation & Setup
### 1. Clone
```bash
git clone <repo-url> && cd face-recognition-upgraded
```

### 2. Python Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Infrastructure (Postgres + Qdrant)
Minimal Docker example:
```bash
# Postgres (adjust password / DB)
docker run -d --name pg-face -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=training_images_face_recognition -p 5432:5432 postgres:15

# Qdrant
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest
```

### 4. Environment Variables (`.env`)
Create a `.env` file (values below are examples / defaults):
```
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/training_images_face_recognition
APP_NAME=Face Recognition Training API
FACE_TEMP_DIR=faces
LOG_LEVEL=info
QDRANT_URL=http://localhost:6333
QDRANT_ACCESS_KEY=   # (leave blank if not using auth)
```

### 5. Run the API
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```
Then open: http://localhost:8000/docs

---
## 🚀 API Quick Start
### Health
```
GET /health
→ {"status": "ok"}
```

### Upload & Train (Incremental)
```
POST /train (multipart/form-data)
  person_name: <string>
  file: <image/jpeg|png>
→ {"message": "Training image ingested and classifier retrained", "person_name": "Alice", "retrained": true}
```
- Embeds the face(s), inserts vectors into Qdrant, retrains SVM if >1 class.
- Handles multi-face images (each face stored separately under the same person label).

### List Stored Training Images
```
GET /images
→ [{ id, person_name, filename, content_type, created_at }, ...]
```

### Recognize Faces in an Image
```
POST /recognize (multipart/form-data)
  file: <image>
→ (binary JPEG) annotated image with bounding boxes + labels (saved also to output/output_with_boxes.jpg)
```

---
## 🤖 Recognition Logic
1. Detect faces (MTCNN) → aligned tensors.
2. Embed (InceptionResnetV1) → 512‑D float32 vectors.
3. Search Qdrant (cosine similarity). Distance = 1 - score.
4. Apply distance threshold (default 0.35 for cosine distance). Above → "Unknown".
5. (Optional) SVM probability logic present but currently commented for simplification.

---
## 🧠 Incremental Indexing
`/train` → calls `update_index()` in `final_fr.py`:
- Extracts all detected face embeddings from the uploaded image.
- Each embedding inserted immediately to Qdrant.
- SVM retraining only if >1 unique class (else distance-only search is used).

No full rebuild required; Qdrant holds the canonical vector store.

---
## ⚙️ Configuration Reference
| Setting | Description | Default |
|---------|-------------|---------|
| DATABASE_URL | SQLAlchemy DSN | Postgres local |
| APP_NAME | Service title | Face Recognition Training API |
| FACE_TEMP_DIR | Where uploads are staged | faces |
| LOG_LEVEL | Logging level | info |
| QDRANT_URL | Qdrant base URL | null (must set) |
| QDRANT_ACCESS_KEY | Auth key (if enabled) | null |

Distance threshold is code-level (0.35 for cosine) – adjust in `final_fr.py` if needed.

---
## 🛠 Extending
Ideas:
- Add `/recognize/json` returning bounding boxes + distances + labels.
- Batch ingestion endpoint (zip upload).
- Background task for async training (Celery / RQ / FastAPI background tasks).
- Authentication + RBAC.
- WebSocket live stream recognition.
- Add ONNX export + edge deployment.
- Batch delete / reassign label endpoints (with Qdrant delete by payload filter).

---
## 🧪 Testing (Manual)
Example using `curl`:
```bash
# Train
curl -X POST -F person_name=Alice -F file=@images/aishik/aishik_1.jpeg http://localhost:8000/train

# Recognize
curl -X POST -F file=@images/friends_group.jpg http://localhost:8000/recognize --output result.jpg
```
View `result.jpg` or `output/output_with_boxes.jpg`.

---
## 📐 Model & Threshold Notes
- Embeddings: L2‑normalized inside Facenet model (cosine similarity consistent).
- If switching to Euclidean search locally, typical threshold ≈ 0.8–1.0 (depends on dataset variability).
- Tune threshold empirically: gather genuine vs impostor pairs → plot distances → choose EER or desired FAR.

---
## 📦 Performance Considerations
- Qdrant: Use `hnsw_ef` tuning for larger datasets (not yet exposed here).
- Batch inserts: current flow inserts one vector at a time; can be optimized via bulk upload.
- GPU: Ensure `torch.cuda.is_available()` returns True to leverage GPU; else CPU fallback.
- Use `opencv-python-headless` for server deployments (no GUI libs).

---
## 🔐 Security & Privacy
- This code stores raw images (binary) in Postgres; consider encrypting at rest or storing in object storage (S3/minio) with signed access.
- Add authentication before exposing publicly.
- Face recognition has legal & ethical implications (GDPR, consent). Deploy responsibly.

---
## 🧭 Roadmap (Suggested)
- JSON recognition metadata endpoint.
- Per-person statistics endpoint.
- Vector purge / dataset reset endpoint.
- Confidence fusion (SVM + distance ensemble reactivated).
- Streaming ingestion & real-time overlay (WebRTC).
- Evaluation script (ROC, confusion matrix) vs validation split.

---
## 🪲 Troubleshooting
| Symptom | Cause | Fix |
|---------|-------|-----|
| `torch.cuda.FloatTensor` vs `torch.FloatTensor` error | Device mismatch | Ensure faces & model on same device (already fixed in code) |
| `No faces detected` | Poor image quality / angle | Try higher-res image / frontal face |
| `Recognition failed to produce output image` | No accepted predictions | Lower distance threshold cautiously |
| Qdrant connection errors | Service not running / wrong URL | Check container and `QDRANT_URL` |
| SVM not retraining | Only one unique class | Add a second person |

---
## 📝 License
Add your chosen license (MIT / Apache-2.0 / etc.).

---
## 🙏 Acknowledgements
- facenet-pytorch
- Qdrant
- PyTorch / FastAPI / scikit-learn
- Kaggle dataset (cybersimar08/face-recognition-dataset)

---
## ⚠️ Ethical Use Disclaimer
Face recognition technology can be invasive. Always:
- Obtain explicit consent.
- Follow regional regulations (GDPR, CCPA, etc.).
- Avoid surveillance misuse.

---
## 📣 Demo Caption (Example)
From raw images to real-time recognition: Qdrant-powered vector search + FastAPI incremental training delivering adaptive computer vision. The future of AI is continuous, searchable, and real-time.

---
## ✅ Summary
You now have:
- Incremental training API (`/train`)
- Recognition API (`/recognize`)
- Vector search backbone (Qdrant)
- Configurable, extensible Python codebase

Happy building! 🎯
