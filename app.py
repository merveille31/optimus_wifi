import os
from flask import Flask, request, jsonify
from flasgger import Swagger, swag_from
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
from typing import Dict, Any, Optional
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
import secrets
import json
from functools import wraps
import time


# Chargement des variables d'environnement
load_dotenv()

# Configuration sécurisée
class Config:
    MODEL_DIR = Path(os.getenv('MODEL_DIR', '/app/modeles'))
    CONFIG_PATH = Path(os.getenv('CONFIG_PATH', '/app/config/config.yaml'))
    LOG_DIR = Path(os.getenv('LOG_DIR', '/app/logs'))
    SECRET_KEY = os.getenv('SECRET_KEY', secrets.token_hex(32))
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max payload
    MODEL_FILE = 'optimus1.joblib'
    DEBUG = os.getenv('DEBUG', 'false').lower() == 'true'
    PORT = int(os.getenv('PORT', 5000))
    HOST = os.getenv('HOST', '0.0.0.0')
    
    # Création des répertoires
    for directory in [MODEL_DIR, CONFIG_PATH.parent, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

# Initialisation Flask
app = Flask(__name__)
app.config.from_object(Config)


# Configuration Swagger sécurisée
swagger_config = {
    "headers": [],
    "specs": [
        {
            "endpoint": 'apispec',
            "route": '/apispec.json',
            "rule_filter": lambda rule: True,
            "model_filter": lambda tag: True,
        }
    ],
    "static_url_path": "/flasgger_static",
    "swagger_ui": True,
    "specs_route": "/docs/",
    "securityDefinitions": {
        "APIKeyHeader": {
            "type": "apiKey",
            "name": "X-API-KEY",
            "in": "header"
        }
    }
}

Swagger(app, config=swagger_config, template={
    "info": {
        "title": "API WiFi Optimus",
        "description": "API sécurisée pour la gestion intelligente des réseaux WiFi",
        "contact": {
            "email": "dotapok@gmail.com"
        },
        "version": "1.0.0"
    },
    "schemes": ["https", "http"],
    "security": [{"APIKeyHeader": []}]
})


# Middleware de sécurité avec CORS
@app.after_request
def add_security_headers(response):
    """Ajoute des en-têtes de sécurité et CORS"""
    # En-têtes CORS
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS, PUT, DELETE'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-API-KEY, Authorization'
    response.headers['Access-Control-Allow-Credentials'] = 'true'
    response.headers['Access-Control-Max-Age'] = '86400'  # 24 heures
    
    # En-têtes de sécurité existants
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    
    return response

# Gestion spécifique des requêtes OPTIONS pour CORS
@app.before_request
def handle_options_request():
    if request.method == 'OPTIONS':
        resp = app.make_default_options_response()
        # Ajouter les headers CORS
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS, PUT, DELETE'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-API-KEY, Authorization'
        return resp


# Configuration du logging sécurisé
handler = RotatingFileHandler(
    Config.LOG_DIR / 'api.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s %(message)s'
))
app.logger.addHandler(handler)
app.logger.setLevel(logging.INFO if not Config.DEBUG else logging.DEBUG)

class ModelLoader:
    """Chargeur de modèle sécurisé avec vérification d'intégrité"""
    
    @staticmethod
    def load_model():
        try:
            model_path = Config.MODEL_DIR / Config.MODEL_FILE
            if not model_path.exists():
                raise FileNotFoundError(f"Fichier modèle introuvable: {model_path}")
                
            # Vérification basique du fichier
            if model_path.stat().st_size < 1024:  # 1KB minimum
                raise ValueError("Fichier modèle corrompu")
                
            model = joblib.load(model_path)
            app.logger.info(f"Modèle chargé avec succès: {model_path}")
            return model
        except Exception as e:
            app.logger.error(f"Erreur de chargement du modèle: {str(e)}")
            raise

class APISecurity:
    """Couche de sécurité pour les requêtes API"""
    
    @staticmethod
    def validate_api_key(headers: Dict) -> bool:
        api_key = headers.get('X-API-KEY')
        valid_key = os.getenv('API_KEY')
        return secrets.compare_digest(api_key, valid_key) if valid_key else False
    
    @staticmethod
    def sanitize_input(data: Dict) -> Dict:
        sanitized = {}
        for k, v in data.items():
            if isinstance(v, str):
                sanitized[k] = v.strip()[:100]  # Limite à 100 caractères
            else:
                sanitized[k] = v
        return sanitized
    
    @staticmethod
    def rate_limit_decorator(max_requests=100, window=60):
        """Décorateur pour limiter le taux de requêtes"""
        requests = {}
        
        def decorator(f):
            @wraps(f)
            def decorated_function(*args, **kwargs):
                client_ip = request.remote_addr
                now = time.time()
                
                # Nettoyer les anciennes requêtes
                requests[client_ip] = [req_time for req_time in requests.get(client_ip, []) 
                                     if now - req_time < window]
                
                if len(requests[client_ip]) >= max_requests:
                    return jsonify({"error": "Limite de taux dépassée"}), 429
                
                requests[client_ip].append(now)
                return f(*args, **kwargs)
            return decorated_function
        return decorator

class WiFiPredictor:
    """Gestionnaire principal des prédictions"""
    
    def __init__(self):
        try:
            self.pipeline = ModelLoader.load_model()
            self.version = "1.0.0"
            self.feature_names = self._get_feature_names()
            self.model_loaded = True
            app.logger.info("WiFiPredictor initialisé avec succès")
        except Exception as e:
            app.logger.error(f"Erreur d'initialisation WiFiPredictor: {str(e)}")
            self.model_loaded = False
            self.pipeline = None
            self.feature_names = []
        
    def _get_feature_names(self) -> list:
        """Récupère les noms des features après prétraitement"""
        try:
            if hasattr(self.pipeline, 'named_steps') and 'preprocessor' in self.pipeline.named_steps:
                return self.pipeline.named_steps['preprocessor'].get_feature_names_out().tolist()
            return []
        except Exception as e:
            app.logger.error(f"Erreur feature names: {str(e)}")
            return []
    
    def validate_input(self, data: Dict) -> Optional[str]:
        """Valide les données d'entrée"""
        required = {
            'rssi': (float, -90, -30),
            'snr': (float, 0, 40),
            'user_type': (str, ['guest', 'employee', 'vip']),
            'device_os': (str, ['Android', 'iOS', 'Windows', 'macOS']),
            'traffic_upload': (float, 0, 10000),
            'traffic_download': (float, 0, 10000)
        }
        
        for field, (field_type, *constraints) in required.items():
            if field not in data:
                return f"Champ manquant: {field}"
                
            if not isinstance(data[field], field_type):
                return f"Type invalide pour {field}"
                
            if field_type == str and data[field] not in constraints[0]:
                return f"Valeur invalide pour {field}"
                
            if field_type in (float, int) and not (constraints[0] <= data[field] <= constraints[1]):
                return f"Valeur hors limites pour {field}"
        
        return None
    
    def predict(self, data: Dict) -> Dict:
        """Effectue une prédiction sécurisée"""
        try:
            if not self.model_loaded:
                raise RuntimeError("Modèle non chargé")
                
            # Validation et nettoyage
            #if error := self.validate_input(data):
                #raise ValueError(error)
                
            clean_data = APISecurity.sanitize_input(data)
            
            # Conversion en DataFrame
            input_df = pd.DataFrame([clean_data])
            
            # Prédiction
            prediction = self.pipeline.predict(input_df)[0]
            proba = np.max(self.pipeline.predict_proba(input_df))
            
            return {
                "decision": str(prediction),
                "confidence": float(proba),
                "model_version": self.version,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "features_used": self.feature_names
            }
            
        except Exception as e:
            app.logger.error(f"Erreur prédiction: {str(e)}")
            raise

# Initialisation
predictor = WiFiPredictor()

# Middleware de sécurité
@app.before_request
def check_auth():
    # Endpoints publics
    public_endpoints = ['/health', '/docs/', '/apispec.json', '/flasgger_static']
    if any(request.path.startswith(endpoint) for endpoint in public_endpoints):
        return
        
    if not APISecurity.validate_api_key(request.headers):
        app.logger.warning(f"Accès non autorisé depuis {request.remote_addr}")
        return jsonify({"error": "Accès non autorisé"}), 401

@app.after_request
def add_security_headers(response):
    """Ajoute des en-têtes de sécurité"""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    return response

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint non trouvé"}), 404

@app.errorhandler(500)
def internal_error(error):
    app.logger.error(f"Erreur interne: {str(error)}")
    return jsonify({"error": "Erreur interne du serveur"}), 500

# Endpoints
@app.route('/prediction', methods=['POST'])
@APISecurity.rate_limit_decorator(max_requests=100, window=60)
@swag_from({
    'tags': ['Prédictions'],
    'security': [{"APIKeyHeader": []}],
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': True,
        'schema': {
            'type': 'object',
            'properties': {
                'rssi': {'type': 'number', 'minimum': -90, 'maximum': -30},
                'snr': {'type': 'number', 'minimum': 0, 'maximum': 40},
                'user_type': {'type': 'string', 'enum': ['guest', 'employee', 'vip']},
                'device_os': {'type': 'string', 'enum': ['Android', 'iOS', 'Windows', 'macOS']},
                'traffic_upload': {'type': 'number', 'minimum': 0, 'maximum': 10000},
                'traffic_download': {'type': 'number', 'minimum': 0, 'maximum': 10000}
            },
            'required': ['rssi', 'snr', 'user_type', 'device_os', 'traffic_upload', 'traffic_download']
        }
    }],
    'responses': {
        200: {
            'description': 'Prédiction réussie',
            'schema': {
                'type': 'object',
                'properties': {
                    'decision': {'type': 'string'},
                    'confidence': {'type': 'number'},
                    'model_version': {'type': 'string'},
                    'timestamp': {'type': 'string'},
                    'features_used': {'type': 'array', 'items': {'type': 'string'}}
                }
            }
        },
        400: {'description': 'Requête invalide'},
        401: {'description': 'Non autorisé'},
        429: {'description': 'Limite de taux dépassée'},
        500: {'description': 'Erreur serveur'}
    }
})
def prediction_endpoint():
    """Endpoint principal de prédiction"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Données JSON requises"}), 400
            
        result = predictor.predict(data)
        app.logger.info(f"Prédiction réussie: {result['decision']} (confiance: {result['confidence']:.2f})")
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        app.logger.error(f"Erreur: {str(e)}")
        return jsonify({"error": "Erreur de traitement"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de vérification de santé"""
    model_status = "loaded" if predictor.model_loaded else "error"
    return jsonify({
        "status": "healthy",
        "model_status": model_status,
        "version": predictor.version,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "endpoints": {
            "prediction": "/prediction",
            "health": "/health",
            "docs": "/docs/"
        }
    })

@app.route('/model/info', methods=['GET'])
@swag_from({
    'tags': ['Modèle'],
    'security': [{"APIKeyHeader": []}],
    'responses': {
        200: {'description': 'Informations du modèle'},
        401: {'description': 'Non autorisé'}
    }
})
def model_info():
    """Informations sur le modèle"""
    return jsonify({
        "version": predictor.version,
        "feature_names": predictor.feature_names,
        "model_loaded": predictor.model_loaded,
        "model_file": Config.MODEL_FILE
    })

if __name__ == '__main__':
    ssl_context = None
    if os.path.exists('cert.pem') and os.path.exists('key.pem'):
        ssl_context = ('cert.pem', 'key.pem')
    
    app.logger.info(f"Démarrage de l'API WiFi Optimus sur {Config.HOST}:{Config.PORT}")
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        ssl_context=ssl_context,
        debug=Config.DEBUG
    )