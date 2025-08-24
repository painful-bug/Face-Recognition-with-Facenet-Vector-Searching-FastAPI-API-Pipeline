import os
import uuid
from sqlalchemy.orm import Session
from fastapi import UploadFile
from models import PersonImage
from config import get_settings

settings = get_settings()

def save_person_image(db: Session, person_name: str, file: UploadFile) -> PersonImage:
    data = file.file.read()
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    db_obj = PersonImage(
        person_name=person_name.strip(),
        filename=filename,
        content_type=file.content_type or 'application/octet-stream',
        image_data=data,
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def write_temp_image(record: PersonImage) -> str:
    os.makedirs(settings.FACE_TEMP_DIR, exist_ok=True)
    temp_path = os.path.join(settings.FACE_TEMP_DIR, record.filename)
    with open(temp_path, 'wb') as f:
        f.write(record.image_data)
    return temp_path

def delete_temp_image(path: str):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
