from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM settings
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    small_model: str = "gpt-4o-mini"
    frontier_model: str = "gpt-4o"

    # Pricing per 1M tokens (USD)
    small_input_cost_per_1m: float = 0.15
    small_output_cost_per_1m: float = 0.60
    frontier_input_cost_per_1m: float = 2.50
    frontier_output_cost_per_1m: float = 10.00

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/research_agent"

    # Guardrails
    max_run_budget_usd: float = 0.10
    max_retries: int = 2
    tool_timeout_seconds: float = 10.0


settings = Settings()