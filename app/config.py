from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    TURN_SECRET: str
    INFI_BACKEND_URL: str = "https://api.infinotes.in"
    VOICE_PROXY_HOST: str = "0.0.0.0"
    VOICE_PROXY_PORT: int = 8001

    class Config:
        env_file = ".env"


settings = Settings()
