import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL не задан в .env файле!")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    rtsp_url = Column(String(500), nullable=True)
    active = Column(Boolean, default=True)
    slots = relationship("ParkingSlot", back_populates="camera", cascade="all, delete-orphan")

class ParkingSlot(Base):
    __tablename__ = "parking_slots"
    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    polygon_roi = Column(JSONB, nullable=False)
    status = Column(Boolean, default=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    ref_width = Column(Integer, default=640)
    ref_height = Column(Integer, default=640)
    camera = relationship("Camera", back_populates="slots")
    events = relationship("EventLog", back_populates="slot", cascade="all, delete-orphan")

class ParkingMap(Base):
    __tablename__ = "parking_maps"
    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    image_data = Column(String, nullable=False)
    polygons = Column(JSONB, nullable=False)
    ref_width = Column(Integer, nullable=False)
    ref_height = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class EventLog(Base):
    __tablename__ = "event_logs"
    id = Column(Integer, primary_key=True, index=True)
    slot_id = Column(Integer, ForeignKey("parking_slots.id", ondelete="CASCADE"), nullable=False)
    event_type = Column(String(20), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    slot = relationship("ParkingSlot", back_populates="events")

Base.metadata.create_all(bind=engine)