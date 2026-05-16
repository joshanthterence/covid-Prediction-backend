#!/usr/bin/env python3
"""
Database models for user management and predictions
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os

DATABASE_URL = "sqlite:///./predictions.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    """User model"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    full_name = Column(String)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    predictions = relationship("Prediction", back_populates="user", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<User {self.username}>"

class Prediction(Base):
    """Prediction history model"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    
    # Patient data
    age = Column(Integer)
    sex_male = Column(Integer)
    sex_female = Column(Integer)
    
    # Vaccine info
    vax_pfizer = Column(Integer)
    vax_moderna = Column(Integer)
    vax_jnj = Column(Integer)
    dose_1 = Column(Integer)
    dose_2 = Column(Integer)
    dose_booster = Column(Integer)
    
    # Medical history
    has_history = Column(Integer)
    history_hypertension = Column(Integer)
    history_diabetes = Column(Integer)
    history_heart = Column(Integer)
    history_lung = Column(Integer)
    history_immune = Column(Integer)
    history_cancer = Column(Integer)
    
    # Allergies
    has_allergies = Column(Integer)
    allergy_drug = Column(Integer)
    allergy_food = Column(Integer)
    allergy_latex = Column(Integer)
    
    # Other factors
    has_current_illness = Column(Integer)
    prior_vax = Column(Integer)
    recovered = Column(Integer)
    days_to_onset = Column(Integer)
    onset_same_day = Column(Integer)
    onset_1_3_days = Column(Integer)
    onset_4_7_days = Column(Integer)
    onset_over_7_days = Column(Integer)
    
    # Prediction results
    prediction = Column(Integer)
    response_type = Column(String)
    probability = Column(Float)
    confidence_percent = Column(Float)
    risk_level = Column(String)
    model_name = Column(String)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    notes = Column(String, nullable=True)
    
    # Relationships
    user = relationship("User", back_populates="predictions")
    
    def __repr__(self):
        return f"<Prediction {self.id} - {self.response_type}>"

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()