from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, Form
from fastapi.responses import Response, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
import traceback

from config import get_settings
from db import Base, engine, get_db
from models import PersonImage
from schemas import PersonImageCreate, PersonImageResponse, TrainResponse
from crud import save_person_image, write_temp_image, delete_temp_image

# Import the face recognition system
from final_fr import FaceRecognitionSystem

settings = get_settings()

# Ensure DB tables exist
Base.metadata.create_all(bind=engine)

app = FastAPI(title=settings.APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared system instance (Qdrant-backed)
fr_system = FaceRecognitionSystem(use_qdrant=True)

@app.post("/train", response_model=TrainResponse, summary="Upload a training image & retrain index")
async def train_face(person_name: str = Form(...), file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not person_name or not person_name.strip():
        raise HTTPException(status_code=400, detail="person_name is required")
    try:
        # 1. Persist image bytes in Postgres
        record = save_person_image(db, person_name=person_name, file=file)
        # 2. Write temp file
        temp_path = write_temp_image(record)
        # 3. Update Qdrant index with this single image
        fr_system.update_index(person_name=person_name, image_path=temp_path)
        # 4. Retrain classifier referencing Qdrant
        fr_system.train_classifier(retrain=True)
        # 5. Delete temp file
        delete_temp_image(temp_path)
        return TrainResponse(message="Training image ingested and classifier retrained", person_name=person_name, retrained=True)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")


@app.get("/images", response_model=List[PersonImageResponse], summary="List stored training images")
async def list_images(db: Session = Depends(get_db)):
    items = db.query(PersonImage).order_by(PersonImage.created_at.desc()).limit(100).all()
    return items

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/recognize", summary="Upload an image and get annotated recognition result")
async def recognize_face(file: UploadFile = File(...)):
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required")
    # Basic content-type guard
    if file.content_type not in ("image/jpeg", "image/jpg", "image/png"):
        raise HTTPException(status_code=415, detail="Unsupported file type. Use JPEG or PNG.")
    import uuid, os
    temp_dir = settings.FACE_TEMP_DIR
    os.makedirs(temp_dir, exist_ok=True)
    temp_filename = f"test_{uuid.uuid4().hex}_{file.filename}"
    temp_path = os.path.join(temp_dir, temp_filename)
    try:
        with open(temp_path, 'wb') as out:
            out.write(await file.read())
        # Run recognition (does its own detection; returns image array or None)
        fr_system.recognize_faces(temp_path, retrain=False)
        output_path = os.path.join(fr_system.output_dir, "output_with_boxes.jpg")
        if not os.path.exists(output_path):
            raise HTTPException(status_code=500, detail="Recognition failed to produce output image.")
        # Return annotated image bytes
        with open(output_path, 'rb') as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Recognition failed: {e}")
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass

# Optional root
@app.get("/")
async def root():
    return {"service": settings.APP_NAME, "qdrant_index": fr_system.index_name}
