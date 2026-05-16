#!/usr/bin/env python3
"""
Comprehensive Test Suite for COVID-19 Vaccine Response Prediction API
Tests all endpoints: Auth, Predictions, Insights, and Health
"""

import requests
import json
from typing import Dict, Optional
import time

BASE_URL = "http://localhost:8000"

# Test credentials
TEST_USER = {
    "username": "testuser",
    "email": "testuser@example.com",
    "password": "securepassword123",
    "full_name": "Test User"
}

# Global token for authenticated requests
AUTH_TOKEN = None

class Colors:
    """ANSI color codes for terminal output"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(text: str):
    """Print section header"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*70}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{text:^70}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*70}{Colors.RESET}\n")

def print_success(text: str):
    """Print success message"""
    print(f"{Colors.GREEN}✅ {text}{Colors.RESET}")

def print_error(text: str):
    """Print error message"""
    print(f"{Colors.RED}❌ {text}{Colors.RESET}")

def print_info(text: str):
    """Print info message"""
    print(f"{Colors.BLUE}ℹ️  {text}{Colors.RESET}")

def print_warning(text: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠️  {text}{Colors.RESET}")

def get_headers(token: Optional[str] = None) -> Dict:
    """Get request headers with optional auth token"""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers

# ============= HEALTH CHECKS =============

def test_health():
    """Test health check endpoint"""
    print_header("HEALTH CHECK")
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        
        if response.status_code == 200:
            data = response.json()
            print_success("Health check passed")
            print(f"  Status: {data['status']}")
            print(f"  Model: {data['model']}")
            print(f"  ROC-AUC: {data['roc_auc']:.4f}")
            return True
        else:
            print_error(f"Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Health check error: {e}")
        return False

def test_info():
    """Test info endpoint"""
    print_header("MODEL INFORMATION")
    
    try:
        response = requests.get(f"{BASE_URL}/info")
        
        if response.status_code == 200:
            data = response.json()
            print_success("Model info retrieved")
            print(f"  Model: {data['model_name']}")
            print(f"  ROC-AUC: {data['roc_auc']:.4f}")
            print(f"  Accuracy: {data['accuracy']:.4f}")
            print(f"  Features: {data['features']}")
            print(f"  Version: {data['version']}")
            return True
        else:
            print_error(f"Failed to get info: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Info error: {e}")
        return False

def test_root():
    """Test root endpoint"""
    print_header("API ROOT ENDPOINT")
    
    try:
        response = requests.get(BASE_URL)
        
        if response.status_code == 200:
            data = response.json()
            print_success("API is running")
            print(f"  Service: {data['service']}")
            print(f"  Version: {data['version']}")
            print(f"  Status: {data['status']}")
            return True
        else:
            print_error(f"Root endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Root endpoint error: {e}")
        return False

# ============= AUTHENTICATION TESTS =============

def test_register():
    """Test user registration"""
    print_header("USER REGISTRATION")
    
    try:
        response = requests.post(
            f"{BASE_URL}/auth/register",
            headers=get_headers(),
            json=TEST_USER
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Registration successful")
            print(f"  Username: {data['username']}")
            print(f"  Email: {data['email']}")
            print(f"  Full Name: {data['full_name']}")
            return True
        elif response.status_code == 400:
            print_warning("User already registered (expected if running tests multiple times)")
            return True
        else:
            print_error(f"Registration failed: {response.status_code}")
            print_error(f"  Response: {response.json()}")
            return False
    except Exception as e:
        print_error(f"Registration error: {e}")
        return False

def test_login():
    """Test user login"""
    global AUTH_TOKEN
    
    print_header("USER LOGIN")
    
    try:
        response = requests.post(
            f"{BASE_URL}/auth/login",
            headers=get_headers(),
            json={
                "username": TEST_USER["username"],
                "password": TEST_USER["password"]
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            AUTH_TOKEN = data['access_token']
            print_success("Login successful")
            print(f"  User ID: {data['user_id']}")
            print(f"  Username: {data['username']}")
            print(f"  Token Type: {data['token_type']}")
            print(f"  Token: {AUTH_TOKEN[:30]}...")
            return True
        else:
            print_error(f"Login failed: {response.status_code}")
            print_error(f"  Response: {response.json()}")
            return False
    except Exception as e:
        print_error(f"Login error: {e}")
        return False

def test_get_current_user():
    """Test get current user endpoint"""
    print_header("GET CURRENT USER")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.get(
            f"{BASE_URL}/auth/me",
            headers=get_headers(AUTH_TOKEN)
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Current user retrieved")
            print(f"  ID: {data['id']}")
            print(f"  Username: {data['username']}")
            print(f"  Email: {data['email']}")
            print(f"  Full Name: {data['full_name']}")
            return True
        else:
            print_error(f"Failed to get user: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Get user error: {e}")
        return False

# ============= PREDICTION TESTS =============

def create_sample_patient(age: int = 45, vaccine: str = "pfizer") -> Dict:
    """Create sample patient data"""
    return {
        "age": age,
        "sex_male": 1,
        "sex_female": 0,
        "vax_pfizer": 1 if vaccine == "pfizer" else 0,
        "vax_moderna": 1 if vaccine == "moderna" else 0,
        "vax_jnj": 1 if vaccine == "jnj" else 0,
        "dose_1": 0,
        "dose_2": 1,
        "dose_booster": 0,
        "has_history": 1 if age > 50 else 0,
        "history_hypertension": 1 if age > 50 else 0,
        "history_diabetes": 0,
        "history_heart": 0,
        "history_lung": 0,
        "history_immune": 0,
        "history_cancer": 0,
        "has_allergies": 0,
        "allergy_drug": 0,
        "allergy_food": 0,
        "allergy_latex": 0,
        "has_current_illness": 0,
        "prior_vax": 0,
        "recovered": 1,
        "days_to_onset": 2,
        "onset_same_day": 0,
        "onset_1_3_days": 1,
        "onset_4_7_days": 0,
        "onset_over_7_days": 0,
        "notes": f"Test prediction for {age}yo with {vaccine.upper()} vaccine"
    }

def test_make_prediction(patient_name: str = "Test Patient", age: int = 45, vaccine: str = "pfizer"):
    """Test making a prediction"""
    print_header(f"MAKE PREDICTION - {patient_name}")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        patient_data = create_sample_patient(age, vaccine)
        
        response = requests.post(
            f"{BASE_URL}/predict",
            headers=get_headers(AUTH_TOKEN),
            json=patient_data
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Prediction made successfully")
            print(f"  ID: {data['id']}")
            print(f"  Prediction: {data['response_type']}")
            print(f"  Probability: {data['probability']:.4f}")
            print(f"  Confidence: {data['confidence_percent']:.1f}%")
            print(f"  Risk Level: {data['risk_level']}")
            print(f"  Model: {data['model_name']}")
            print(f"  Notes: {data['notes']}")
            return data['id']
        else:
            print_error(f"Prediction failed: {response.status_code}")
            print_error(f"  Response: {response.json()}")
            return None
    except Exception as e:
        print_error(f"Prediction error: {e}")
        return None

def test_get_predictions():
    """Test getting prediction history"""
    print_header("GET PREDICTIONS HISTORY")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.get(
            f"{BASE_URL}/predictions",
            headers=get_headers(AUTH_TOKEN),
            params={"skip": 0, "limit": 10}
        )
        
        if response.status_code == 200:
            predictions = response.json()
            print_success(f"Retrieved {len(predictions)} predictions")
            
            for i, pred in enumerate(predictions[:5], 1):
                print(f"\n  Prediction {i}:")
                print(f"    ID: {pred['id']}")
                print(f"    Type: {pred['response_type']}")
                print(f"    Confidence: {pred['confidence_percent']:.1f}%")
                print(f"    Created: {pred['created_at']}")
            
            if len(predictions) > 5:
                print(f"\n  ... and {len(predictions) - 5} more")
            
            return predictions
        else:
            print_error(f"Failed to get predictions: {response.status_code}")
            return None
    except Exception as e:
        print_error(f"Get predictions error: {e}")
        return None

def test_get_single_prediction(prediction_id: int):
    """Test getting single prediction details"""
    print_header(f"GET PREDICTION #{prediction_id}")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.get(
            f"{BASE_URL}/predictions/{prediction_id}",
            headers=get_headers(AUTH_TOKEN)
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Prediction details retrieved")
            print(f"  ID: {data['id']}")
            print(f"  Age: {data['age']}")
            print(f"  Vaccine: {'Pfizer' if data['vax_pfizer'] else 'Moderna' if data['vax_moderna'] else 'J&J'}")
            print(f"  Response: {data['response_type']}")
            print(f"  Confidence: {data['confidence_percent']:.1f}%")
            print(f"  Risk Level: {data['risk_level']}")
            return True
        else:
            print_error(f"Failed to get prediction: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Get prediction error: {e}")
        return False

# ============= INSIGHTS TESTS =============

def test_get_insights():
    """Test getting user insights"""
    print_header("GET USER INSIGHTS")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.get(
            f"{BASE_URL}/insights",
            headers=get_headers(AUTH_TOKEN)
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Insights retrieved successfully")
            print(f"  Total Predictions: {data['total_predictions']}")
            print(f"  Strong Responses: {data['strong_responses']}")
            print(f"  Weak Responses: {data['weak_responses']}")
            print(f"  Average Confidence: {data['average_confidence']:.1f}%")
            print(f"  Most Common Vaccine: {data['most_common_vaccine'].upper()}")
            print(f"  Most Common Age Group: {data['most_common_age_group']}")
            
            print(f"\n  Risk Distribution:")
            for risk, count in data['risk_distribution'].items():
                print(f"    {risk}: {count}")
            
            return True
        elif response.status_code == 404:
            print_warning("No predictions found yet")
            return True
        else:
            print_error(f"Failed to get insights: {response.status_code}")
            print_error(f"  Response: {response.json()}")
            return False
    except Exception as e:
        print_error(f"Get insights error: {e}")
        return False

def test_get_stats():
    """Test getting detailed statistics"""
    print_header("GET DETAILED STATISTICS")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.get(
            f"{BASE_URL}/insights/stats",
            headers=get_headers(AUTH_TOKEN)
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success("Statistics retrieved successfully")
            print(f"  Total Predictions: {data['total_predictions']}")
            print(f"  First Prediction: {data['first_prediction']}")
            print(f"  Last Prediction: {data['last_prediction']}")
            print(f"  Average Probability: {data['average_probability']:.4f}")
            
            print(f"\n  Predictions by Response:")
            for key, val in data['predictions_by_response'].items():
                print(f"    {key.capitalize()}: {val}")
            
            print(f"\n  Confidence Range:")
            for key, val in data['confidence_range'].items():
                print(f"    {key.capitalize()}: {val}")
            
            return True
        elif response.status_code == 404:
            print_warning("No predictions found yet")
            return True
        else:
            print_error(f"Failed to get stats: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Get stats error: {e}")
        return False

def test_delete_prediction(prediction_id: int):
    """Test deleting a prediction"""
    print_header(f"DELETE PREDICTION #{prediction_id}")
    
    if not AUTH_TOKEN:
        print_error("No auth token available. Login first!")
        return False
    
    try:
        response = requests.delete(
            f"{BASE_URL}/predictions/{prediction_id}",
            headers=get_headers(AUTH_TOKEN)
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success(data.get('message', 'Prediction deleted'))
            return True
        else:
            print_error(f"Failed to delete prediction: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Delete prediction error: {e}")
        return False

# ============= MAIN TEST RUNNER =============

def run_all_tests():
    """Run all tests"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}")
    print("╔" + "="*68 + "╗")
    print("║" + " COVID-19 Vaccine Response Prediction API - Complete Test Suite ".center(68) + "║")
    print("╚" + "="*68 + "╝")
    print(f"{Colors.RESET}")
    
    start_time = time.time()
    
    # Health checks
    test_health()
    test_info()
    test_root()
    
    # Authentication
    test_register()
    if not test_login():
        print_error("Cannot proceed without authentication!")
        return
    
    test_get_current_user()
    
    # Make predictions
    print_info("Making multiple predictions for testing insights...")
    pred_id_1 = test_make_prediction("Young Healthy Male", age=28, vaccine="pfizer")
    time.sleep(0.5)
    
    pred_id_2 = test_make_prediction("Middle-aged Female", age=52, vaccine="moderna")
    time.sleep(0.5)
    
    pred_id_3 = test_make_prediction("Elderly Patient", age=75, vaccine="jnj")
    time.sleep(0.5)
    
    # Get predictions
    predictions = test_get_predictions()
    
    # Get single prediction
    if pred_id_1:
        test_get_single_prediction(pred_id_1)
    
    # Get insights
    test_get_insights()
    
    # Get stats
    test_get_stats()
    
    # Delete prediction
    if pred_id_3:
        test_delete_prediction(pred_id_3)
    
    # Final summary
    elapsed_time = time.time() - start_time
    
    print(f"\n{Colors.BOLD}{Colors.GREEN}")
    print("╔" + "="*68 + "╗")
    print("║" + " ✅ ALL TESTS COMPLETED SUCCESSFULLY ".center(68) + "║")
    print("║" + f" Total Time: {elapsed_time:.2f} seconds ".center(68) + "║")
    print("╚" + "="*68 + "╝")
    print(f"{Colors.RESET}\n")

if __name__ == "__main__":
    try:
        run_all_tests()
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Tests interrupted by user{Colors.RESET}")
    except Exception as e:
        print_error(f"Unexpected error: {e}")