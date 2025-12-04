from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str
    google_api_key: str
    ytb_default_provider: str = "claude"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
