import os

import psycopg2
from dotenv import load_dotenv

DEFAULT_DB_HOST = "localhost"
DEFAULT_DB_PORT = "5432"
DEFAULT_DB_NAME = "postgres"
DEFAULT_DB_USER = "postgres"

load_dotenv()

database_url = (
    os.getenv("DATABASE_URL", "").strip()
    or os.getenv("DB_URL", "").strip()
    or (
        "postgresql://"
        f"{os.getenv('DB_USER', DEFAULT_DB_USER).strip() or DEFAULT_DB_USER}:"
        f"{os.getenv('DB_PASSWORD', '').strip()}@"
        f"{os.getenv('DB_HOST', DEFAULT_DB_HOST).strip() or DEFAULT_DB_HOST}:"
        f"{os.getenv('DB_PORT', DEFAULT_DB_PORT).strip() or DEFAULT_DB_PORT}/"
        f"{os.getenv('DB_NAME', DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME}"
        "?sslmode=disable"
    )
)

print("Connecting...")

try:
    conn = psycopg2.connect(database_url, connect_timeout=5)
    print("Connected!")
except Exception as exc:
    print("Error:", exc)
