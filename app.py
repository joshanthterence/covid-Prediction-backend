#!/usr/bin/env python3
"""
Production-Ready COVID-19 Vaccine Response Prediction API
With User Authentication, Data Storage, and Insights
"""

from fastapi import FastAPI, HTTPException, status, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, EmailStr, validator
from sqlalchemy.orm import Session
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import pickle
from joblib import load
import numpy as np
import logging
from sqlalchemy import func

from models import User, Prediction, get_db, Base, engine
from auth import (
    hash_password, verify_password, create_access_token,
    decode_token, Token, ACCESS_TOKEN_EXPIRE_MINUTES
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="COVID-19 Vaccine Response Prediction API",
    description="Production API with Auth, Storage & Insights",
    version="3.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
scaler = None
features = None
metadata = None

# ============= REQUEST/RESPONSE MODELS =============

class UserRegister(BaseModel):
    """User registration"""
    username: str = Field(..., min_length=3, max_length=50, description="Username (3-50 chars)")
    email: EmailStr = Field(..., description="Valid email address")
    password: str = Field(..., min_length=8, description="Password (min 8 chars)")
    full_name: str = Field(..., min_length=2, max_length=100, description="Full name")

class UserLogin(BaseModel):
    """User login"""
    username: str = Field(..., description="Username")
    password: str = Field(..., description="Password")

class UserResponse(BaseModel):
    """User response"""
    id: int
    username: str
    email: str
    full_name: str
    created_at: datetime
    
    class Config:
        from_attributes = True

class PatientData(BaseModel):
    """Patient data with validation"""
    age: int = Field(..., ge=0, le=120, description="Age in years (0-120)")
    sex_male: int = Field(..., ge=0, le=1, description="1 if male, 0 otherwise")
    sex_female: int = Field(..., ge=0, le=1, description="1 if female, 0 otherwise")
    vax_pfizer: int = Field(..., ge=0, le=1, description="1 if Pfizer vaccine")
    vax_moderna: int = Field(..., ge=0, le=1, description="1 if Moderna vaccine")
    vax_jnj: int = Field(..., ge=0, le=1, description="1 if J&J vaccine")
    dose_1: int = Field(..., ge=0, le=1, description="1 if first dose")
    dose_2: int = Field(..., ge=0, le=1, description="1 if second dose")
    dose_booster: int = Field(..., ge=0, le=1, description="1 if booster dose")
    has_history: int = Field(..., ge=0, le=1, description="1 if has medical history")
    history_hypertension: int = Field(..., ge=0, le=1, description="1 if hypertension")
    history_diabetes: int = Field(..., ge=0, le=1, description="1 if diabetes")
    history_heart: int = Field(..., ge=0, le=1, description="1 if heart condition")
    history_lung: int = Field(..., ge=0, le=1, description="1 if lung condition")
    history_immune: int = Field(..., ge=0, le=1, description="1 if immune condition")
    history_cancer: int = Field(..., ge=0, le=1, description="1 if cancer")
    has_allergies: int = Field(..., ge=0, le=1, description="1 if has allergies")
    allergy_drug: int = Field(..., ge=0, le=1, description="1 if drug allergy")
    allergy_food: int = Field(..., ge=0, le=1, description="1 if food allergy")
    allergy_latex: int = Field(..., ge=0, le=1, description="1 if latex allergy")
    has_current_illness: int = Field(..., ge=0, le=1, description="1 if currently ill")
    prior_vax: int = Field(..., ge=0, le=1, description="1 if prior vaccination")
    recovered: int = Field(..., ge=0, le=1, description="1 if recovered from COVID")
    days_to_onset: int = Field(..., ge=-1, le=365, description="Days to symptom onset (-1 to 365)")
    onset_same_day: int = Field(..., ge=0, le=1, description="1 if symptoms same day")
    onset_1_3_days: int = Field(..., ge=0, le=1, description="1 if symptoms 1-3 days")
    onset_4_7_days: int = Field(..., ge=0, le=1, description="1 if symptoms 4-7 days")
    onset_over_7_days: int = Field(..., ge=0, le=1, description="1 if symptoms >7 days")
    notes: Optional[str] = Field(None, max_length=500, description="Optional notes about patient")
    
    @validator('age')
    def validate_age(cls, v):
        """Validate age is reasonable"""
        if v < 0 or v > 120:
            raise ValueError('Age must be between 0 and 120')
        return v

class PredictionResponse(BaseModel):
    """Prediction response"""
    id: int
    prediction: int
    response_type: str
    probability: float
    confidence_percent: float
    risk_level: str
    model_name: str
    created_at: datetime
    notes: Optional[str] = None
    
    class Config:
        from_attributes = True

class PredictionDetailResponse(BaseModel):
    """Detailed prediction response"""
    id: int
    user_id: int
    age: int
    sex_male: int
    sex_female: int
    vax_pfizer: int
    vax_moderna: int
    vax_jnj: int
    dose_1: int
    dose_2: int
    dose_booster: int
    prediction: int
    response_type: str
    probability: float
    confidence_percent: float
    risk_level: str
    model_name: str
    created_at: datetime
    notes: Optional[str] = None
    
    class Config:
        from_attributes = True

class InsightResponse(BaseModel):
    """User insights"""
    total_predictions: int
    strong_responses: int
    weak_responses: int
    average_confidence: float
    most_common_vaccine: str
    most_common_age_group: str
    risk_distribution: Dict[str, int]

class StatsResponse(BaseModel):
    """Statistics response"""
    total_predictions: int
    first_prediction: datetime
    last_prediction: datetime
    predictions_by_response: Dict[str, int]
    average_probability: float
    confidence_range: Dict[str, float]

# ============= STARTUP =============

@app.on_event("startup")
async def startup_event():
    """Load model and create tables"""
    global model, scaler, features, metadata
    
    try:
        logger.info("🔄 Loading model...")
        model = load('best_model.pkl')
        
        logger.info("🔄 Loading scaler...")
        scaler = load('scaler.pkl')
        
        logger.info("🔄 Loading metadata...")
        with open('model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        features = metadata['features']
        
        logger.info(f"✅ Model: {metadata['model_name']}")
        logger.info(f"✅ ROC-AUC: {metadata['roc_auc']:.4f}")
        
        # Create tables
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database initialized")
        
    except FileNotFoundError as e:
        logger.error(f"❌ File not found: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ Startup error: {e}")
        raise

# ============= DEPENDENCIES =============

async def get_current_user(
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db)
) -> User:
    """Get current authenticated user from Bearer token"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    token = authorization.replace("Bearer ", "")
    token_data = decode_token(token)
    
    if not token_data:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    username = token_data.get("username")
    user = db.query(User).filter(User.username == username).first()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found"
        )
    
    return user

# ============= AUTH ENDPOINTS =============

@app.post("/auth/register", response_model=UserResponse, tags=["Authentication"])
async def register(user_data: UserRegister, db: Session = Depends(get_db)):
    """Register new user"""
    try:
        # Check if user exists
        existing_user = db.query(User).filter(
            (User.username == user_data.username) | (User.email == user_data.email)
        ).first()
        
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username or email already registered"
            )
        
        # Create user
        hashed_password = hash_password(user_data.password)
        new_user = User(
            username=user_data.username,
            email=user_data.email,
            full_name=user_data.full_name,
            hashed_password=hashed_password
        )
        
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        
        logger.info(f"✅ User registered: {user_data.username}")
        return new_user
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Registration error: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Registration failed")

@app.post("/auth/login", response_model=Token, tags=["Authentication"])
async def login(user_data: UserLogin, db: Session = Depends(get_db)):
    """Login user and return JWT token"""
    try:
        user = db.query(User).filter(User.username == user_data.username).first()
        
        if not user or not verify_password(user_data.password, user.hashed_password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password"
            )
        
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is disabled"
            )
        
        # Create token
        access_token = create_access_token(
            data={"sub": user.username},
            expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        )
        
        logger.info(f"✅ User logged in: {user.username}")
        
        return Token(
            access_token=access_token,
            token_type="bearer",
            user_id=user.id,
            username=user.username
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Login error: {e}")
        raise HTTPException(status_code=500, detail="Login failed")

@app.get("/auth/me", response_model=UserResponse, tags=["Authentication"])
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current authenticated user info"""
    return current_user

# ============= PREDICTION ENDPOINTS =============

def calculate_risk_level(probability: float) -> str:
    """Calculate risk level from probability"""
    if probability >= 0.9:
        return "VERY_HIGH_RESPONSE"
    elif probability >= 0.75:
        return "HIGH_RESPONSE"
    elif probability >= 0.6:
        return "MODERATE_RESPONSE"
    elif probability >= 0.4:
        return "LOW_RESPONSE"
    else:
        return "VERY_LOW_RESPONSE"

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    patient: PatientData,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Make prediction and store in database"""
    try:
        patient_dict = patient.dict()
        
        # Validate vaccines (exactly one)
        vaccines = [patient_dict['vax_pfizer'], patient_dict['vax_moderna'], patient_dict['vax_jnj']]
        if sum(vaccines) != 1:
            raise ValueError("Exactly one vaccine type must be selected")
        
        # Validate sex (exactly one)
        sex = [patient_dict['sex_male'], patient_dict['sex_female']]
        if sum(sex) != 1:
            raise ValueError("Exactly one sex must be selected")
        
        # Make prediction
        feature_values = [patient_dict.get(f, 0) for f in features]
        X_scaled = scaler.transform([feature_values])
        
        prediction = int(model.predict(X_scaled)[0])
        probability = float(model.predict_proba(X_scaled)[0][1])
        response_type = "Strong Response" if prediction == 1 else "Weak Response"
        risk_level = calculate_risk_level(probability)
        
        # Store in database
        db_prediction = Prediction(
            user_id=current_user.id,
            age=patient_dict['age'],
            sex_male=patient_dict['sex_male'],
            sex_female=patient_dict['sex_female'],
            vax_pfizer=patient_dict['vax_pfizer'],
            vax_moderna=patient_dict['vax_moderna'],
            vax_jnj=patient_dict['vax_jnj'],
            dose_1=patient_dict['dose_1'],
            dose_2=patient_dict['dose_2'],
            dose_booster=patient_dict['dose_booster'],
            has_history=patient_dict['has_history'],
            history_hypertension=patient_dict['history_hypertension'],
            history_diabetes=patient_dict['history_diabetes'],
            history_heart=patient_dict['history_heart'],
            history_lung=patient_dict['history_lung'],
            history_immune=patient_dict['history_immune'],
            history_cancer=patient_dict['history_cancer'],
            has_allergies=patient_dict['has_allergies'],
            allergy_drug=patient_dict['allergy_drug'],
            allergy_food=patient_dict['allergy_food'],
            allergy_latex=patient_dict['allergy_latex'],
            has_current_illness=patient_dict['has_current_illness'],
            prior_vax=patient_dict['prior_vax'],
            recovered=patient_dict['recovered'],
            days_to_onset=patient_dict['days_to_onset'],
            onset_same_day=patient_dict['onset_same_day'],
            onset_1_3_days=patient_dict['onset_1_3_days'],
            onset_4_7_days=patient_dict['onset_4_7_days'],
            onset_over_7_days=patient_dict['onset_over_7_days'],
            prediction=prediction,
            response_type=response_type,
            probability=probability,
            confidence_percent=round(probability * 100, 1),
            risk_level=risk_level,
            model_name=metadata['model_name'],
            notes=patient_dict.get('notes')
        )
        
        db.add(db_prediction)
        db.commit()
        db.refresh(db_prediction)
        
        logger.info(f"✅ Prediction saved: {current_user.username} - {response_type}")
        
        return db_prediction
        
    except ValueError as e:
        logger.warning(f"⚠️ Validation error: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Prediction failed")

@app.get("/predictions", tags=["Prediction"])
async def get_predictions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    skip: int = 0,
    limit: int = 10
):
    """Get user's prediction history (paginated)"""
    try:
        predictions = db.query(Prediction).filter(
            Prediction.user_id == current_user.id
        ).order_by(Prediction.created_at.desc()).offset(skip).limit(limit).all()
        
        return predictions
    except Exception as e:
        logger.error(f"❌ Error fetching predictions: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch predictions")

@app.get("/predictions/{prediction_id}", response_model=PredictionDetailResponse, tags=["Prediction"])
async def get_prediction(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get single prediction details"""
    try:
        prediction = db.query(Prediction).filter(
            (Prediction.id == prediction_id) & (Prediction.user_id == current_user.id)
        ).first()
        
        if not prediction:
            raise HTTPException(status_code=404, detail="Prediction not found")
        
        return prediction
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error fetching prediction: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch prediction")

@app.delete("/predictions/{prediction_id}", tags=["Prediction"])
async def delete_prediction(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a prediction"""
    try:
        prediction = db.query(Prediction).filter(
            (Prediction.id == prediction_id) & (Prediction.user_id == current_user.id)
        ).first()
        
        if not prediction:
            raise HTTPException(status_code=404, detail="Prediction not found")
        
        db.delete(prediction)
        db.commit()
        
        logger.info(f"✅ Prediction deleted: {current_user.username} - {prediction_id}")
        
        return {"message": "Prediction deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error deleting prediction: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to delete prediction")

# ============= INSIGHTS ENDPOINTS =============

@app.get("/insights", response_model=InsightResponse, tags=["Insights"])
async def get_insights(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get user's prediction insights and statistics"""
    try:
        predictions = db.query(Prediction).filter(
            Prediction.user_id == current_user.id
        ).all()
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found. Make some predictions first!")
        
        # Calculate insights
        total = len(predictions)
        strong = sum(1 for p in predictions if p.prediction == 1)
        weak = total - strong
        avg_confidence = sum(p.confidence_percent for p in predictions) / total if total > 0 else 0
        
        # Most common vaccine
        vaccine_counts = {
            'pfizer': sum(1 for p in predictions if p.vax_pfizer == 1),
            'moderna': sum(1 for p in predictions if p.vax_moderna == 1),
            'jnj': sum(1 for p in predictions if p.vax_jnj == 1)
        }
        most_common_vaccine = max(vaccine_counts, key=vaccine_counts.get)
        
        # Age groups
        age_groups = {
            '0-18': sum(1 for p in predictions if 0 <= p.age <= 18),
            '19-30': sum(1 for p in predictions if 19 <= p.age <= 30),
            '31-50': sum(1 for p in predictions if 31 <= p.age <= 50),
            '51-65': sum(1 for p in predictions if 51 <= p.age <= 65),
            '65+': sum(1 for p in predictions if p.age > 65)
        }
        most_common_age_group = max(age_groups, key=age_groups.get)
        
        # Risk distribution
        risk_distribution = {
            'VERY_HIGH_RESPONSE': sum(1 for p in predictions if p.risk_level == 'VERY_HIGH_RESPONSE'),
            'HIGH_RESPONSE': sum(1 for p in predictions if p.risk_level == 'HIGH_RESPONSE'),
            'MODERATE_RESPONSE': sum(1 for p in predictions if p.risk_level == 'MODERATE_RESPONSE'),
            'LOW_RESPONSE': sum(1 for p in predictions if p.risk_level == 'LOW_RESPONSE'),
            'VERY_LOW_RESPONSE': sum(1 for p in predictions if p.risk_level == 'VERY_LOW_RESPONSE')
        }
        
        logger.info(f"✅ Insights retrieved for user: {current_user.username}")
        
        return InsightResponse(
            total_predictions=total,
            strong_responses=strong,
            weak_responses=weak,
            average_confidence=round(avg_confidence, 1),
            most_common_vaccine=most_common_vaccine,
            most_common_age_group=most_common_age_group,
            risk_distribution=risk_distribution
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error generating insights: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate insights")

@app.get("/insights/stats", response_model=StatsResponse, tags=["Insights"])
async def get_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get detailed statistics about user's predictions"""
    try:
        predictions = db.query(Prediction).filter(
            Prediction.user_id == current_user.id
        ).all()
        
        if not predictions:
            raise HTTPException(status_code=404, detail="No predictions found")
        
        total = len(predictions)
        
        return StatsResponse(
            total_predictions=total,
            first_prediction=min(p.created_at for p in predictions),
            last_prediction=max(p.created_at for p in predictions),
            predictions_by_response={
                "strong": sum(1 for p in predictions if p.prediction == 1),
                "weak": sum(1 for p in predictions if p.prediction == 0)
            },
            average_probability=round(sum(p.probability for p in predictions) / total, 3),
            confidence_range={
                "min": min(p.confidence_percent for p in predictions),
                "max": max(p.confidence_percent for p in predictions),
                "avg": round(sum(p.confidence_percent for p in predictions) / total, 1)
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error generating stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate statistics")

# ============= HEALTH ENDPOINTS =============

@app.get("/health", tags=["Health"])
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy ✅",
        "model": metadata['model_name'],
        "roc_auc": metadata['roc_auc']
    }

@app.get("/info", tags=["Info"])
async def model_info():
    """Get model information"""
    return {
        "model_name": metadata['model_name'],
        "roc_auc": metadata['roc_auc'],
        "accuracy": metadata['accuracy'],
        "features": len(features),
        "version": "3.0"
    }

@app.get("/", tags=["Info"])
async def root():
    """API root endpoint"""
    return {
        "service": "COVID-19 Vaccine Response Prediction API",
        "version": "3.0",
        "status": "running",
        "docs": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)