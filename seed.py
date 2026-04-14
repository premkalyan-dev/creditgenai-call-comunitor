from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:
    _load_dotenv = None


# Expected CSV format:
# bank_name, loan_type, description, interest_rate, interest_rate_min, interest_rate_max,
# min_amount, max_amount, min_cibil_score, repayment_policy, preclosure_charges, terms_conditions

DEFAULT_CSV_PATH = "data/loan_offers.csv"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
REQUIRED_FIELDS = (
    "bank_name",
    "loan_type",
    "interest_rate_min",
    "interest_rate_max",
    "min_amount",
    "max_amount",
    "min_cibil_score",
)
DEFAULT_DB_HOST = "db.tzfokjbbrrtzejybiboa.supabase.co"
DEFAULT_DB_PORT = "5432"
DEFAULT_DB_NAME = "postgres"
DEFAULT_DB_USER = "postgres"
DEFAULT_DB_SSLMODE = "require"


def load_env_file(env_path: str = ".env") -> None:
    path = Path(env_path)
    if not path.exists():
        return

    if _load_dotenv is not None:
        _load_dotenv(dotenv_path=path, override=False)
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_database_url(
    *,
    dbname: str,
    user: str,
    password: str,
    host: str,
    port: str,
    sslmode: str,
) -> str:
    encoded_user = quote(user, safe="")
    encoded_password = quote(password, safe="")
    encoded_dbname = quote(dbname, safe="")
    return (
        f"postgresql://{encoded_user}:{encoded_password}@{host}:{port}/{encoded_dbname}"
        f"?{urlencode({'sslmode': sslmode})}"
    )


def ensure_sslmode_in_db_url(database_url: str, sslmode: str) -> str:
    parsed_url = urlsplit(database_url)
    query_params = dict(parse_qsl(parsed_url.query, keep_blank_values=True))
    query_params["sslmode"] = sslmode
    return urlunsplit(
        (
            parsed_url.scheme,
            parsed_url.netloc,
            parsed_url.path,
            urlencode(query_params),
            parsed_url.fragment,
        )
    )


def getenv_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def normalize_space(value: str) -> str:
    return " ".join(value.split()).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed avinash.bank_offers from a CSV file."
    )
    parser.add_argument(
        "--csv",
        default=DEFAULT_CSV_PATH,
        help=f"Path to the CSV file to ingest. Default: {DEFAULT_CSV_PATH}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate rows and generate embeddings, but do not insert into the database.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete all existing rows from the target table before inserting new data.",
    )
    return parser.parse_args()


def get_db_settings() -> dict[str, str]:
    dbname = os.getenv("DB_NAME", DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME
    user = os.getenv("DB_USER", DEFAULT_DB_USER).strip() or DEFAULT_DB_USER
    password = os.getenv("DB_PASSWORD", "").strip()
    host = os.getenv("DB_HOST", DEFAULT_DB_HOST).strip() or DEFAULT_DB_HOST
    port = os.getenv("DB_PORT", DEFAULT_DB_PORT).strip() or DEFAULT_DB_PORT
    sslmode = os.getenv("DB_SSLMODE", DEFAULT_DB_SSLMODE).strip() or DEFAULT_DB_SSLMODE
    configured_database_url = (
        os.getenv("DATABASE_URL", "").strip() or os.getenv("DB_URL", "").strip()
    )
    database_url = (
        ensure_sslmode_in_db_url(configured_database_url, sslmode)
        if configured_database_url
        else build_database_url(
            dbname=dbname,
            user=user,
            password=password,
            host=host,
            port=port,
            sslmode=sslmode,
        )
    )
    return {
        "dbname": dbname,
        "user": user,
        "password": password,
        "host": host,
        "port": port,
        "sslmode": sslmode,
        "schema": os.getenv("DB_SCHEMA", "avinash").strip() or "avinash",
        "table": os.getenv("DB_TABLE", "bank_offers").strip() or "bank_offers",
        "embedding_column": os.getenv("EMBEDDING_COLUMN", "embedding_bge_m3").strip()
        or "embedding_bge_m3",
        "database_url": database_url,
    }


def validate_db_settings(settings: dict[str, str]) -> None:
    required = ("dbname", "user", "password", "host", "port", "schema", "table")
    missing = [key for key in required if not settings.get(key)]
    if missing:
        raise RuntimeError(
            "Missing required DB settings in .env: " + ", ".join(sorted(missing))
        )


def require_embedding_settings() -> str:
    if not getenv_bool("ENABLE_EMBEDDINGS", False):
        raise RuntimeError(
            "ENABLE_EMBEDDINGS is disabled. Set ENABLE_EMBEDDINGS=true before running seed.py."
        )

    os.environ.setdefault(
        "HF_HUB_ETAG_TIMEOUT",
        os.getenv("EMBEDDING_DOWNLOAD_TIMEOUT", "60").strip() or "60",
    )
    os.environ.setdefault(
        "HF_HUB_DOWNLOAD_TIMEOUT",
        os.getenv("EMBEDDING_DOWNLOAD_TIMEOUT", "60").strip() or "60",
    )
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL


def parse_float(raw_value: str, field_name: str, row_number: int) -> float:
    value = normalize_space(raw_value)
    if not value:
        raise ValueError(f"Row {row_number}: missing required field '{field_name}'.")
    try:
        return float(value.replace(",", ""))
    except ValueError as exc:
        raise ValueError(
            f"Row {row_number}: field '{field_name}' must be numeric, got {raw_value!r}."
        ) from exc


def parse_int(raw_value: str, field_name: str, row_number: int) -> int:
    value = normalize_space(raw_value)
    if not value:
        raise ValueError(f"Row {row_number}: missing required field '{field_name}'.")
    try:
        return int(float(value.replace(",", "")))
    except ValueError as exc:
        raise ValueError(
            f"Row {row_number}: field '{field_name}' must be an integer, got {raw_value!r}."
        ) from exc


def build_interest_rate_text(row: dict[str, str]) -> str:
    interest_rate = normalize_space(row.get("interest_rate", ""))
    if interest_rate:
        return interest_rate

    interest_rate_min = normalize_space(row.get("interest_rate_min", ""))
    interest_rate_max = normalize_space(row.get("interest_rate_max", ""))
    if interest_rate_min and interest_rate_max:
        return f"{interest_rate_min}% - {interest_rate_max}%"
    if interest_rate_min:
        return f"{interest_rate_min}%"
    return "Not available"


def build_embedding_text(row: dict[str, Any]) -> str:
    return normalize_space(
        " ".join(
            [
                str(row.get("bank_name", "")),
                str(row.get("loan_type", "")),
                str(row.get("description", "")),
                str(row.get("interest_rate", "")),
                str(row.get("min_cibil_score", "")),
            ]
        )
    )


def validate_and_prepare_row(raw_row: dict[str, str], row_number: int) -> dict[str, Any]:
    for field in REQUIRED_FIELDS:
        if not normalize_space(raw_row.get(field, "")):
            raise ValueError(f"Row {row_number}: missing required field '{field}'.")

    bank_name = normalize_space(raw_row.get("bank_name", ""))
    loan_type = normalize_space(raw_row.get("loan_type", ""))
    description = normalize_space(raw_row.get("description", ""))
    interest_rate = build_interest_rate_text(raw_row)
    interest_rate_min = parse_float(raw_row.get("interest_rate_min", ""), "interest_rate_min", row_number)
    interest_rate_max = parse_float(raw_row.get("interest_rate_max", ""), "interest_rate_max", row_number)
    min_amount = parse_float(raw_row.get("min_amount", ""), "min_amount", row_number)
    max_amount = parse_float(raw_row.get("max_amount", ""), "max_amount", row_number)
    min_cibil_score = parse_int(raw_row.get("min_cibil_score", ""), "min_cibil_score", row_number)

    if interest_rate_min > interest_rate_max:
        raise ValueError(
            f"Row {row_number}: interest_rate_min cannot be greater than interest_rate_max."
        )
    if min_amount > max_amount:
        raise ValueError(
            f"Row {row_number}: min_amount cannot be greater than max_amount."
        )

    record = {
        "bank_name": bank_name,
        "loan_type": loan_type,
        "description": description,
        "interest_rate": interest_rate,
        "interest_rate_min": interest_rate_min,
        "interest_rate_max": interest_rate_max,
        "min_amount": min_amount,
        "max_amount": max_amount,
        "min_cibil_score": min_cibil_score,
        "repayment_policy": normalize_space(raw_row.get("repayment_policy", "")),
        "preclosure_charges": normalize_space(raw_row.get("preclosure_charges", "")),
        "terms_conditions": normalize_space(raw_row.get("terms_conditions", "")),
    }
    record["embedding_text"] = build_embedding_text(record)
    return record


def load_csv_records(csv_path: Path) -> tuple[list[dict[str, Any]], int, int]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}. Create it or use --csv data/sample_loan_offers.csv."
        )

    prepared_records: list[dict[str, Any]] = []
    total_rows_read = 0
    failed_rows = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file is missing a header row.")

        for row_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue

            total_rows_read += 1
            try:
                prepared_records.append(validate_and_prepare_row(row, row_number))
            except Exception as exc:
                failed_rows += 1
                print(f"[FAILED] {exc}")

    return prepared_records, total_rows_read, failed_rows


def load_embedding_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    local_only = getenv_bool("EMBEDDING_LOCAL_ONLY", False)
    return SentenceTransformer(model_name, local_files_only=local_only)


def generate_embeddings(records: list[dict[str, Any]], model_name: str) -> None:
    if not records:
        return

    model = load_embedding_model(model_name)
    # TODO: Tata Capital embedding was copied from Bajaj Finance — regenerate
    # using the actual Tata Capital loan policy text before next seed run.
    texts = [record["embedding_text"] for record in records]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True)

    for record, vector in zip(records, vectors):
        record["embedding"] = vector.tolist()


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    return (
        normalize_space(str(record["bank_name"])).lower(),
        normalize_space(str(record["loan_type"])).lower(),
    )


def fetch_existing_keys(connection: Any, schema_name: str, table_name: str) -> set[tuple[str, str]]:
    from psycopg import sql

    query = sql.SQL(
        """
        SELECT bank_name, loan_type
        FROM {schema}.{table}
        """
    ).format(schema=sql.Identifier(schema_name), table=sql.Identifier(table_name))

    with connection.cursor() as cursor:
        cursor.execute(query)
        rows = cursor.fetchall()

    return {
        (normalize_space(str(bank_name)).lower(), normalize_space(str(loan_type)).lower())
        for bank_name, loan_type in rows
    }


def reset_table(connection: Any, schema_name: str, table_name: str) -> None:
    from psycopg import sql

    query = sql.SQL("DELETE FROM {schema}.{table}").format(
        schema=sql.Identifier(schema_name),
        table=sql.Identifier(table_name),
    )
    with connection.cursor() as cursor:
        cursor.execute(query)


def insert_records(
    connection: Any,
    settings: dict[str, str],
    records: list[dict[str, Any]],
) -> int:
    from psycopg import sql

    if not records:
        return 0

    embedding_column = settings["embedding_column"]
    query = sql.SQL(
        """
        INSERT INTO {schema}.{table} (
            bank_name,
            loan_type,
            description,
            interest_rate,
            interest_rate_min,
            interest_rate_max,
            min_amount,
            max_amount,
            min_cibil_score,
            repayment_policy,
            preclosure_charges,
            terms_conditions,
            {embedding_column}
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector
        )
        """
    ).format(
        schema=sql.Identifier(settings["schema"]),
        table=sql.Identifier(settings["table"]),
        embedding_column=sql.Identifier(embedding_column),
    )

    rows = [
        (
            record["bank_name"],
            record["loan_type"],
            record["description"],
            record["interest_rate"],
            record["interest_rate_min"],
            record["interest_rate_max"],
            record["min_amount"],
            record["max_amount"],
            record["min_cibil_score"],
            record["repayment_policy"] or None,
            record["preclosure_charges"] or None,
            record["terms_conditions"] or None,
            "[" + ",".join(f"{value:.10f}" for value in record["embedding"]) + "]",
        )
        for record in records
    ]

    with connection.cursor() as cursor:
        cursor.executemany(query, rows)

    return len(rows)


def connect_db(settings: dict[str, str]) -> Any:
    import psycopg

    return psycopg.connect(settings["database_url"])


def print_summary(total_rows_read: int, inserted: int, skipped: int, failed: int, dry_run: bool) -> None:
    print()
    print("Seed summary")
    print(f"Total rows read: {total_rows_read}")
    print(f"Inserted: {inserted}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    if dry_run:
        print("Dry run: no database rows were inserted.")


def main() -> int:
    load_env_file()
    args = parse_args()
    csv_path = Path(args.csv)
    settings = get_db_settings()
    model_name = require_embedding_settings()

    records, total_rows_read, failed_rows = load_csv_records(csv_path)
    skipped_rows = 0

    seen_keys: set[tuple[str, str]] = set()
    unique_records: list[dict[str, Any]] = []
    for record in records:
        key = record_key(record)
        if key in seen_keys:
            skipped_rows += 1
            print(
                f"[SKIPPED] Duplicate row in CSV for bank_name={record['bank_name']!r}, "
                f"loan_type={record['loan_type']!r}."
            )
            continue
        seen_keys.add(key)
        unique_records.append(record)

    generate_embeddings(unique_records, model_name)

    if args.dry_run:
        print_summary(
            total_rows_read=total_rows_read,
            inserted=0,
            skipped=skipped_rows,
            failed=failed_rows,
            dry_run=True,
        )
        return 0

    validate_db_settings(settings)

    inserted_rows = 0
    with connect_db(settings) as connection:
        if args.reset:
            print(
                f"[RESET] Deleting existing rows from {settings['schema']}.{settings['table']} before insert."
            )
            reset_table(connection, settings["schema"], settings["table"])
            existing_keys: set[tuple[str, str]] = set()
        else:
            existing_keys = fetch_existing_keys(connection, settings["schema"], settings["table"])

        records_to_insert: list[dict[str, Any]] = []
        for record in unique_records:
            key = record_key(record)
            if key in existing_keys:
                skipped_rows += 1
                print(
                    f"[SKIPPED] Existing row found for bank_name={record['bank_name']!r}, "
                    f"loan_type={record['loan_type']!r}."
                )
                continue
            existing_keys.add(key)
            records_to_insert.append(record)

        inserted_rows = insert_records(connection, settings, records_to_insert)
        connection.commit()

    print_summary(
        total_rows_read=total_rows_read,
        inserted=inserted_rows,
        skipped=skipped_rows,
        failed=failed_rows,
        dry_run=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
