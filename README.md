# Credit AI Call Communicator

Credit AI Call Communicator is a local Flask app for voice and text based loan lookup. It accepts a user query, searches a PostgreSQL table for matching loan offers, sends only a tiny cleaned result set to an LLM, and returns a compact answer. The database stays the source of truth.

For full engineering handoff and developer onboarding, see [PDR.md](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/PDR.md).

## What This Project Does

- Accepts loan questions from voice or text
- Transcribes voice with `faster-whisper`
- Detects greetings and loan-related queries
- Searches PostgreSQL for matching loan records
- Optionally uses embedding similarity when enabled
- Limits retrieval to the top 3 to 5 records
- Sends only these fields to the LLM:
  - `bank_name`
  - `loan_type`
  - `interest_rate`
- Returns the LLM response directly
- Falls back to a strict database message when nothing is found
- Generates spoken audio replies using OpenAI TTS
- Splits long replies into multiple TTS requests and merges them into one WAV response

## Actual Workflow

The current app flow is:

1. The user sends a query through `/api/text` or records audio through `/api/chat`.
2. If audio is provided, the app transcribes it with `faster-whisper`.
3. The query is normalized by trimming spaces and lowercasing.
4. The app checks whether the query is just a greeting.
5. For loan queries, the app searches PostgreSQL with hybrid retrieval.
6. The app extracts structured constraints such as loan type, bank, amount, CIBIL score, and low-interest intent.
7. It generates a normalized query embedding and runs pgvector similarity search inside the SQL-filtered candidate set.
8. Results are filtered, ranked, and capped to at most 5 records.
9. Before the LLM call, each record is reduced to:
   - `bank_name`
   - `loan_type`
   - `interest_rate`
10. The LLM receives only:
    - `SYSTEM_PROMPT`
    - `USER_QUERY`
    - `CLEANED_RECORDS`
11. If no records are found, the app skips the LLM and returns:
    `No relevant loan offers found based on your query.`
12. The final text reply is converted to audio with OpenAI TTS and returned to the frontend.
13. If a reply is too long for one TTS request, it is chunked and merged into one audio file automatically.
14. If the LLM is rate-limited or unavailable, the app falls back to a database-based reply instead of returning HTTP 500.

## Token-Minimization Rules

This project now enforces a compact retrieval-to-LLM contract:

- Never send raw database rows to the LLM
- Never send more than 5 records
- Never send large text fields like description, policy text, eligibility, repayment rules, or contact details
- Always reduce each record to `bank_name`, `loan_type`, and `interest_rate`
- Always skip the LLM when the database returns no relevant records

LLM context format:

```text
SBI | Home Loan | 8.5%
HDFC | Personal Loan | 10.2%
```

LLM output format:

```text
Bank: SBI
Loan: Home Loan
Interest: 8.5%

Bank: HDFC
Loan: Personal Loan
Interest: 10.2%
```

## Project Structure

- [main.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/main.py)
  Main backend application. Handles query normalization, routing, DB search, LLM calls, fallback replies, and response payloads.
- [prompt.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/prompt.py)
  Holds the strict LLM system prompt and the shared DB fallback message.
- [tts.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/tts.py)
  Generates audio replies with OpenAI TTS, splits long inputs into safe chunks, and merges WAV chunks when needed.
- [templates/index.html](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/templates/index.html)
  Browser UI for voice recording, text submission, and playback.
- [test_db.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/test_db.py)
  Unit tests for search filtering, compact prompt formatting, fallbacks, and query flow.
- [test_audio_pipeline.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/test_audio_pipeline.py)
  Tests for voice input, TTS, and API pipeline behavior.
- [test_db_integration.py](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/test_db_integration.py)
  Integration-style checks for database connectivity and schema expectations.
- [migrations/001_add_interest_rate_min.sql](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/migrations/001_add_interest_rate_min.sql)
  Adds and populates `interest_rate_min` to support low-interest sorting.
- [.env.example](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/.env.example)
  Example environment configuration.
- [requirements.txt](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/requirements.txt)
  Python dependencies.

## Tech Stack

- Backend: Python, Flask
- Speech-to-text: `faster-whisper`
- LLM provider: OpenAI
- Text-to-speech: OpenAI TTS
- Database: PostgreSQL with `psycopg`
- Embeddings: `sentence-transformers`
- Tests: `pytest`
- Frontend: HTML, CSS, browser JavaScript

## API Endpoints

### `GET /`

Returns the web interface.

### `POST /api/text`

Accepts JSON:

```json
{
  "query": "lowest interest car loan"
}
```

Returns JSON containing:

- normalized query
- reply text
- audio payload
- DB search metadata
- timing metrics

The `audio` object includes:

- `base64`
- `mime_type`
- `error`
- `debug`

### `POST /api/chat`

Accepts multipart form-data with:

- `audio`: uploaded audio file
- `draft_transcript`: optional browser transcript

If `draft_transcript` is present, the app can use that directly instead of running Whisper.

If the LLM call fails, the route still returns HTTP 200 with a database-based fallback reply when possible.

## Database Search Behavior

The backend does not answer from general knowledge. It searches the configured table and responds only from retrieved results.

Current search behavior:

- Detects canonical loan intent like `Car Loan`, `Home Loan`, `Personal Loan`, `Education Loan`, `Business Loan`, and `Gold Loan`
- Supports low-interest queries such as `lowest interest car loan`
- Applies structured SQL filters before ranking with vector similarity
- Uses `interest_rate_min` sorting when the query asks for the lowest or best rate
- Requires an embedding model and pgvector column for loan retrieval
- Filters and deduplicates results before building context
- Limits the final record set to at most 5

## Expected Database Columns

The app auto-detects common column names, but these are the most important concepts:

- `bank_name`
- `loan_type`
- `interest_rate` or `interest_rate_min`

Helpful optional columns:

- `description`
- `status`
- `interest_rate_max`
- `min_amount`
- `max_amount`
- `processing_fee`
- `min_tenure`
- `max_tenure`
- `min_cibil_score`
- `repayment_policy`
- `preclosure_charges`
- `terms_conditions`
- `contact_person`
- `contact_phone`
- `contact_email`
- embedding column such as `embedding` or `embedding_bge_m3`

Example table:

```sql
CREATE TABLE bank_offers (
    id SERIAL PRIMARY KEY,
    bank_name TEXT,
    loan_type TEXT,
    description TEXT,
    interest_rate TEXT,
    interest_rate_min DOUBLE PRECISION,
    interest_rate_max DOUBLE PRECISION,
    status TEXT,
    embedding_bge_m3 vector(1024)
);
```

## Environment Variables

Create a `.env` file from [.env.example](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/.env.example).

### OpenAI LLM

```env
OPENAI_API_KEY_LLM=your_openai_llm_key_here   # GPT model calls
OPENAI_API_KEY_STT=your_openai_stt_key_here   # Whisper transcription
OPENAI_API_KEY_TTS=your_openai_tts_key_here   # Text-to-speech
OPENAI_LLM_MODEL=gpt-5-nano-2025-08-07
OPENAI_TTS_MODEL=gpt-4o-mini-tts
OPENAI_TTS_VOICE=alloy
```

All three can be the same key or separate keys for independent billing and rotation.

Current audio output is returned as WAV data to make long-reply chunk merging reliable in the backend.

### Whisper

```env
WHISPER_MODEL=base
WHISPER_LANGUAGE=
WHISPER_BEAM_SIZE=1
```

### Database

```env
DB_NAME=your_database_name
DB_USER=postgres
DB_PASSWORD=your_password
DB_HOST=your_database_host
DB_PORT=5432
DB_SSLMODE=require
DB_SCHEMA=avinash
DB_TABLE=bank_offers
DB_RESULT_LIMIT=5
```

### Embeddings

```env
ENABLE_EMBEDDINGS=true
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_COLUMN=embedding_bge_m3
EMBEDDING_DOWNLOAD_TIMEOUT=60
EMBEDDING_LOCAL_ONLY=false
```

`EMBEDDING_DOWNLOAD_TIMEOUT` increases the Hugging Face download and metadata timeout when the embedding model is fetched for the first time.

`EMBEDDING_LOCAL_ONLY=true` forces the app to use only a locally cached embedding model and avoids any Hugging Face network request.

### Debug

```env
RAG_DEBUG=false
```

When `RAG_DEBUG=true`, the app includes:

- the compact DB context used for the reply
- a `USING DB DATA: YES/NO` marker
- hybrid retrieval debug details such as vector usage, SQL query text, filters applied, and retrieval type

## Installation

1. Create a virtual environment.

```powershell
python -m venv venv
```

2. Activate it.

```powershell
venv\Scripts\Activate.ps1
```

3. Install dependencies.

```powershell
pip install -r requirements.txt
```

4. Copy `.env.example` to `.env` and fill in your credentials.

The app reads `.env` at runtime. `.env.example` is only a template and is not loaded by the program.

## Run The App

Start the server:

```powershell
venv\Scripts\python.exe main.py
```

Open:

```text
http://127.0.0.1:5001
```

Useful command examples:

```powershell
venv\Scripts\python.exe main.py --debug
venv\Scripts\python.exe main.py --port 8000
venv\Scripts\python.exe main.py --whisper-model small
venv\Scripts\python.exe main.py --whisper-language en
venv\Scripts\python.exe main.py --beam-size 1
venv\Scripts\python.exe main.py --model gpt-5-nano-2025-08-07
venv\Scripts\python.exe main.py --rag-debug
```

## How The UI Works

From the browser, users can:

- type a text query
- record audio and let Whisper transcribe it
- optionally use browser live transcript support
- receive a text response
- listen to the same reply as generated audio
- view timing stats for STT, DB lookup, LLM, and TTS

## Testing

Run the main test suites with:

```powershell
venv\Scripts\python.exe -m pytest -q test_db.py
venv\Scripts\python.exe -m pytest -q test_audio_pipeline.py
```

Coverage includes:

- query cleaning
- intent detection
- interest-rate extraction
- result filtering
- compact context formatting
- compact LLM prompt construction
- empty-result fallback behavior
- text API flow
- audio API flow
- Whisper STT settings
- OpenAI TTS success path
- OpenAI TTS missing-key debug path
- long-text TTS chunk splitting
- WAV chunk merging
- TTS error handling

## Current Dependencies

From [requirements.txt](C:/Users/premk/OneDrive/Desktop/Credit-AI/call-comunitor/requirements.txt):

- `faster-whisper==1.1.1`
- `Flask==3.1.0`
- `numpy==2.2.4`
- `openai==1.75.0`
- `psycopg[binary]==3.2.9`
- `pytest==8.3.5`
- `requests==2.32.3`
- `sentence-transformers==3.4.1`

## Important Notes

- This is a development Flask server, not a production deployment
- The browser may request microphone permission
- The first Whisper run may download model files
- The app clamps `DB_RESULT_LIMIT` to a maximum of 5
- If the database finds nothing, the LLM is skipped
- If the LLM fails, the app returns a DB-based fallback reply
- If `RAG_DEBUG=true`, the reply also includes the raw LLM error details for troubleshooting
- If OpenAI TTS input is too long, the app splits the reply into multiple requests and merges the audio automatically
- Restart the Flask app after changing `.env`
- Keep `.env` local and out of version control

## Summary

This project is a compact database-first loan assistant with:

- local speech-to-text
- PostgreSQL retrieval
- optional embedding search
- strict LLM token minimization
- OpenAI text-to-speech
- browser-based voice and text interaction

The core idea is simple: search the database first, clean the results aggressively, send only minimal fields to the model, and keep answers grounded in stored loan data.
