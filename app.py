import os
import json
import logging
import requests
from functools import wraps
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template, session, g
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv
import secrets

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def ascii_safe(value: str) -> str:
    """Convert string to ASCII-safe format for HTTP headers."""
    if value is None:
        return ""
    # Replace common problematic unicode characters
    replacements = {
        "→": "->", "–": "-", "—": "-", 
        """: '"', """: '"', "'": "'", "'": "'"
    }
    for unicode_char, ascii_char in replacements.items():
        value = value.replace(unicode_char, ascii_char)
    
    # Ensure ASCII-only for HTTP headers
    return value.encode("ascii", "ignore").decode("ascii")

def create_app():
    """Application factory pattern for better testing and deployment."""
    app = Flask(__name__)
    
    # Production configuration
    app.config.update(
        SECRET_KEY=os.getenv('SECRET_KEY', secrets.token_urlsafe(32)),
        SESSION_COOKIE_SECURE=os.getenv('FLASK_ENV') == 'production',
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
        PERMANENT_SESSION_LIFETIME=timedelta(hours=1),
        MAX_CONTENT_LENGTH=1024 * 1024,  # 1MB max request size
    )
    
    # Trust proxy headers in production
    if os.getenv('FLASK_ENV') == 'production':
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
    
    # Enable CORS for API endpoints
    CORS(app, origins=os.getenv('ALLOWED_ORIGINS', '*').split(','))
    
    # Rate limiting
    # NOTE: pass `app` and `key_func` as keyword args to match Limiter signature
    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=["200 per day", "50 per hour"],
        storage_uri=os.getenv('REDIS_URL', 'memory://'),
    )
    
    return app, limiter

app, limiter = create_app()

# API Configuration
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = os.getenv('MODEL', "openrouter/sonoma-sky-alpha")
MAX_TEXT_LENGTH = int(os.getenv('MAX_TEXT_LENGTH', 2000))

SYSTEM_PROMPT = """You are a professional Turkish→English translator. Return STRICT JSON only (no code fences, no prose).

Steps:
1) Tokenize the Turkish input into words and punctuation preserving order. Output as `tr_tokens`. For each token, include:
   - i (sequential index starting from 0)
   - text (surface form)
   - pos (part of speech: NOUN, VERB, ADJ, PROPN, etc.)
   - morph (morphological features: ACC, DAT, 1SG|PRS, etc.)

2) Produce a natural, idiomatic English translation. Output as `translation`.

3) Tokenize the English translation into words and punctuation preserving order. Output as `en_tokens`. Each token has: i, text, pos.

4) Provide alignment pairs as `align`, a list of [tr_index, en_index] pairs. Many-to-many mappings are allowed.

Output Schema:
{
  "translation": string,
  "tr_tokens": [{"i": int, "text": string, "pos": string, "morph": string}],
  "en_tokens": [{"i": int, "text": string, "pos": string}],
  "align": [[int, int]]
}

Rules:
- Output MUST be valid JSON only
- Preserve diacritics and punctuation as separate tokens
- Indices start at 0 and increase sequentially  
- Always include all four keys: translation, tr_tokens, en_tokens, align
"""

def log_request():
    """Log incoming requests for monitoring."""
    g.start_time = datetime.now()
    logger.info(f"Request: {request.method} {request.path} from {request.remote_addr}")

def log_response(response):
    """Log response details."""
    duration = datetime.now() - g.start_time
    logger.info(f"Response: {response.status_code} in {duration.total_seconds():.3f}s")
    return response

app.before_request(log_request)
app.after_request(log_response)

def validate_input():
    """Decorator to validate API input."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            data = request.get_json(force=True, silent=True) or {}
            
            # Validate text
            text = (data.get("text") or "").strip()
            if not text:
                return jsonify({"error": "Text cannot be empty", "code": "EMPTY_TEXT"}), 400
            
            if len(text) > MAX_TEXT_LENGTH:
                return jsonify({
                    "error": f"Text too long. Maximum {MAX_TEXT_LENGTH} characters allowed", 
                    "code": "TEXT_TOO_LONG"
                }), 400
            
            # Validate pronoun
            pronoun = (data.get("pronoun") or "they").strip().lower()
            if pronoun not in ["they", "he", "she"]:
                pronoun = "they"
            
            # Store validated data in g
            g.validated_data = {"text": text, "pronoun": pronoun}
            return f(*args, **kwargs)
        return decorated_function
    return decorator

@app.route("/")
def index():
    """Serve the main application page."""
    return render_template("index.html")

@app.route("/health")
def health_check():
    """Health check endpoint for monitoring."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })

@app.route("/api/translate", methods=["POST"])
@limiter.limit("30 per minute")  # Stricter rate limit for translation API
@validate_input()
def translate():
    """
    Translate Turkish text to English with token alignment.
    
    Request Body:
    {
        "text": "Turkish text to translate",
        "pronoun": "they|he|she"
    }
    
    Returns:
    {
        "translation": "English translation",
        "tr_tokens": [...],
        "en_tokens": [...], 
        "align": [...]
    }
    """
    try:
        text = g.validated_data["text"]
        pronoun = g.validated_data["pronoun"]
        
        # Prepare API request
        payload = {
            "model": MODEL,
            "temperature": 0.2,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user", 
                    "content": f"sourceLang=tr\ntargetLang=en\npreferences.pronoun={pronoun}\ntext={text}"
                }
            ],
            "response_format": {"type": "json_object"}
        }
        
        # Prepare headers
        api_key = os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            logger.error("OpenRouter API key not configured")
            return jsonify({"error": "Service configuration error", "code": "CONFIG_ERROR"}), 500
        
        x_title = ascii_safe(os.getenv("OPENROUTER_APP_NAME", "Turkish-English Translator"))
        referer = ascii_safe(os.getenv("OPENROUTER_SITE_URL", request.host_url.rstrip('/')))
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": referer,
            "X-Title": x_title,
            "User-Agent": f"TurkishTranslator/1.0 ({request.host_url})"
        }
        
        # Make API request
        logger.info(f"Translating text: {text[:50]}...")
        response = requests.post(
            OPENROUTER_URL, 
            headers=headers, 
            json=payload, 
            timeout=30
        )
        
        # Handle API errors
        if not response.ok:
            error_msg = f"API Error: {response.status_code}"
            try:
                error_detail = response.json().get('error', {})
                if isinstance(error_detail, dict):
                    error_msg += f" - {error_detail.get('message', response.reason)}"
                else:
                    error_msg += f" - {error_detail}"
            except:
                error_msg += f" - {response.reason}"
            
            logger.error(error_msg)
            return jsonify({
                "error": "Translation service unavailable", 
                "code": "API_ERROR"
            }), 502
        
        # Parse response
        api_response = response.json()
        content = api_response.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        
        try:
            parsed_result = json.loads(content)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse API response: {e}")
            return jsonify({
                "error": "Invalid response from translation service", 
                "code": "PARSE_ERROR"
            }), 500
        
        # Validate response schema
        required_keys = ["translation", "tr_tokens", "en_tokens", "align"]
        if not all(key in parsed_result for key in required_keys):
            logger.error(f"Missing required keys in response: {parsed_result.keys()}")
            return jsonify({
                "error": "Incomplete translation response", 
                "code": "SCHEMA_ERROR"
            }), 500
        
        # Log successful translation
        logger.info(f"Translation successful: {len(parsed_result.get('tr_tokens', []))} TR tokens, {len(parsed_result.get('en_tokens', []))} EN tokens")
        
        # Add metadata
        parsed_result["metadata"] = {
            "model": MODEL,
            "timestamp": datetime.now().isoformat(),
            "input_length": len(text),
            "translation_length": len(parsed_result.get("translation", ""))
        }
        
        return jsonify(parsed_result)
        
    except requests.RequestException as e:
        logger.error(f"Network error: {e}")
        return jsonify({
            "error": "Network error occurred", 
            "code": "NETWORK_ERROR"
        }), 502
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return jsonify({
            "error": "An unexpected error occurred", 
            "code": "INTERNAL_ERROR"
        }), 500

@app.errorhandler(429)
def ratelimit_handler(e):
    """Handle rate limiting errors."""
    return jsonify({
        "error": "Too many requests. Please try again later.",
        "code": "RATE_LIMIT",
        "retry_after": e.retry_after
    }), 429

@app.errorhandler(413)
def request_entity_too_large(e):
    """Handle request size errors."""
    return jsonify({
        "error": "Request too large",
        "code": "REQUEST_TOO_LARGE"
    }), 413

@app.errorhandler(500)
def internal_server_error(e):
    """Handle internal server errors."""
    logger.error(f"Internal server error: {e}")
    return jsonify({
        "error": "Internal server error",
        "code": "INTERNAL_ERROR"
    }), 500

if __name__ == "__main__":
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') != 'production'
    
    logger.info(f"Starting application on port {port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)