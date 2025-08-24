from pydantic import BaseModel, Field
from datetime import datetime

class PersonImageCreate(BaseModel):
    person_name: str = Field(..., min_length=1, max_length=150)

class PersonImageResponse(BaseModel):
    id: int
    person_name: str
    filename: str
    content_type: str
    created_at: datetime
    class Config:
        orm_mode = True

class TrainResponse(BaseModel):
    message: str
    person_name: str
    retrained: bool
