from sqlalchemy import Column, Integer, String, LargeBinary, DateTime, func, UniqueConstraint
from db import Base

class PersonImage(Base):
    __tablename__ = "person_images"
    id = Column(Integer, primary_key=True, index=True)
    person_name = Column(String(150), index=True, nullable=False)
    filename = Column(String(255), nullable=False)
    content_type = Column(String(100), nullable=False)
    image_data = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint('person_name', 'filename', name='uq_person_filename'),
    )
