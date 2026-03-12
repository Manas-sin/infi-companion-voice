import hashlib
import hmac
import time
from base64 import b64encode

from app.config import settings


def generate_turn_credentials(user_id: str, ttl_seconds: int = 86400) -> dict:
    """Generate short-lived TURN credentials using coturn's HMAC-SHA1 scheme."""
    timestamp = int(time.time()) + ttl_seconds
    username = f"{timestamp}:{user_id}"
    credential = b64encode(
        hmac.new(
            settings.TURN_SECRET.encode(),
            username.encode(),
            hashlib.sha1,
        ).digest()
    ).decode()

    return {
        "urls": [f"turn:{settings.VOICE_PROXY_HOST}:3478"],
        "username": username,
        "credential": credential,
    }
