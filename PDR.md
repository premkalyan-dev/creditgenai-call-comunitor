# Product Design Report (PDR)

## Project Name

**AI Loan Assistant (RAG-based)**

Repository implementation name: **Credit AI Call Communicator**

## 1. Project Overview

### Problem Statement

Loan information is often spread across bank documents, spreadsheets, and internal systems. A user may ask:

- "Which bank gives the lowest interest home loan?"
- "Can I get a personal loan with 720 CIBIL?"
- "Which bank offers a 5 lakh business loan?"

Without automation, these questions require manual filtering, repeated checks, and human support effort. This slows down response time and increases the chance of inconsistent answers.

### Objective

The objective of this project is to build a **database-first AI loan assistant** that:

- accepts text or voice queries from users
- understands the loan intent from natural language
- extracts important values such as **loan type**, **bank name**, **loan amount**, and **CIBIL score**
- retrieves matching loan offers from the database
- uses an LLM to generate a natural, easy-to-understand reply
- stays grounded in database data instead of answering from guesswork

This is a **RAG system** because the model first retrieves relevant records and then generates the final answer using those records.

### Target Users

- End customers looking for loan offers
- Customer support teams answering loan questions
- Sales or banking operations staff who need quick offer lookup
- Developers maintaining the product
- QA engineers validating business behavior

## 2. System Architecture

### High-Level Architecture

The current implementation is a **Flask web application** with a small browser frontend, a retrieval layer, an LLM layer, and a PostgreSQL database.

```text
User
  |
  v
Frontend (HTML/CSS/JS)
  |
  v
Flask Backend
  |--> Input Processing
  |--> Query Understanding
  |--> Retrieval Engine
  |--> LLM Response Builder
  |--> TTS Generator
  |
  +--> PostgreSQL + pgvector
  |
  +--> OpenAI API
  |
  +--> Hugging Face embedding model
```

### Component Explanation

#### Frontend

Current file: `templates/index.html`

Responsibilities:

- shows the chat-style user interface
- accepts text input
- records microphone audio
- optionally sends browser live transcript text
- displays assistant replies
- plays returned audio from the backend
- shows status and timing information

The frontend is intentionally lightweight. Most business logic lives in the backend.

#### Backend

Current file: `main.py`

Responsibilities:

- exposes Flask routes
- validates user input
- handles speech-to-text flow for voice queries
- cleans and normalizes query text
- extracts loan intent, bank name, CIBIL score, and amount
- connects to PostgreSQL
- builds SQL filters and embedding-based search
- formats retrieved records into LLM context
- calls the LLM
- applies fallback behavior if the database or LLM fails
- builds text-to-speech output
- returns a structured JSON response

This is the main orchestration layer of the project.

#### LLM Layer

Current files: `main.py`, `prompt.py`

Responsibilities:

- receives the original user question and retrieved database records
- generates a short, natural-language answer
- follows the system prompt rules defined in `prompt.py`
- avoids unsupported claims by answering only from retrieved data

Current implementation:

- **Generation provider:** OpenAI Chat Completions API
- **Prompt source:** `SYSTEM_PROMPT` and `USER_PROMPT_TEMPLATE`

Important note:

- The model does not search the database itself.
- The backend retrieves the records first and then sends only the relevant context to the model.
- For policy-related questions, the context can include extra fields such as repayment policy, preclosure charges, or terms.

#### Database Layer

Current implementation: **PostgreSQL**

Responsibilities:

- stores loan offers
- stores structured attributes such as bank name, loan type, interest rate, amount range, and minimum CIBIL score
- stores vector embeddings for semantic search
- acts as the source of truth for loan data

Important note:

- The repository currently implements **PostgreSQL + pgvector**.
- MySQL is not implemented in the current codebase.
- If MySQL support is needed later, the SQL and vector-search design will need a separate adapter.

### How Components Interact

1. The user enters text or records audio in the browser.
2. The frontend sends the request to Flask.
3. For audio requests, Flask uses Whisper to transcribe speech into text.
4. Flask cleans the query and extracts business signals like loan type and CIBIL score.
5. Flask connects to PostgreSQL and retrieves the best matching loan offers.
6. Flask builds a compact context block from the retrieved records.
7. Flask sends the user query and context to the LLM.
8. The LLM returns a natural-language answer.
9. Flask converts the final answer to speech using TTS.
10. Flask sends both text and audio back to the frontend.

## 3. End-to-End Workflow

### Text Query Flow

1. User sends a JSON request to `POST /api/text`.
2. Backend reads the `query` field.
3. Query text is cleaned and normalized.
4. Backend checks if the input is empty or just a greeting.
5. Backend detects:
   - loan type
   - bank mentions
   - CIBIL score
   - requested amount
   - low-interest preference
   - policy or comparison intent
6. Backend connects to PostgreSQL and reads table metadata.
7. Backend builds structured SQL filters using the extracted intent.
8. Backend generates an embedding for the cleaned query.
9. Backend runs hybrid retrieval using:
   - structured SQL filtering
   - pgvector similarity search
   - ranking logic such as interest sorting or CIBIL distance
10. Retrieved records are deduplicated and reduced to a compact LLM context.
11. Backend sends the context and query to the LLM.
12. Backend receives the reply.
13. Backend generates an audio version of the reply using OpenAI TTS.
14. Backend returns:
   - transcript
   - normalized query
   - reply text
   - audio payload
   - search metadata
   - timing information

### Audio Query Flow

1. User records audio in the frontend.
2. Frontend sends audio to `POST /api/chat`.
3. Backend validates that an audio file exists and is not empty.
4. If `draft_transcript` is present, backend uses it directly.
5. Otherwise backend transcribes the audio using `faster-whisper`.
6. The transcribed text follows the same flow as the text query path.

### Fallback Flow

If something fails, the system does not immediately crash for the end user.

- If query text is empty, backend returns HTTP `400`.
- If audio is missing or empty, backend returns HTTP `400`.
- If no speech is detected, backend returns HTTP `400`.
- If database retrieval returns no rows, backend returns a clear "no offers found" response.
- If the LLM fails, backend falls back to a database-based text reply.
- If TTS fails, backend still returns the text reply with an audio error field.

## 4. Data Flow Diagram (DFD)

### Level 0 DFD

Level 0 shows the system as one major process with external entities.

```text
[User]
   |
   | text / audio query
   v
[AI Loan Assistant System]
   |--> retrieves loan data from --> [PostgreSQL Database]
   |--> sends prompt/context to --> [OpenAI LLM]
   |--> sends reply text to --> [OpenAI TTS]
   |<-- optional model download / embeddings --> [Hugging Face Model Hub or local cache]
   |
   v
[User receives text + audio response]
```

#### Level 0 Explanation

- The user is the primary external entity.
- PostgreSQL stores the loan offers.
- OpenAI provides LLM generation and TTS generation.
- Hugging Face provides the embedding model used for semantic retrieval.
- The AI Loan Assistant System coordinates all these services.

### Level 1 DFD

Level 1 expands the internal flow of the AI Loan Assistant System.

```text
[User]
   |
   v
(1) Input Capture
   |
   +--> text query
   +--> audio file
   |
   v
(2) Input Processing
   |
   +--> query cleaning
   +--> speech-to-text
   +--> validation
   |
   v
(3) Query Understanding
   |
   +--> loan type detection
   +--> bank detection
   +--> CIBIL extraction
   +--> amount extraction
   +--> intent detection
   |
   v
(4) Retrieval Engine
   |
   +--> metadata lookup
   +--> SQL filter build
   +--> embedding generation
   +--> pgvector similarity search
   +--> ranking and deduplication
   |
   v
(5) Context Builder
   |
   +--> compact records for LLM
   |
   v
(6) Response Generator
   |
   +--> OpenAI LLM call
   +--> fallback reply if needed
   |
   v
(7) Audio Generator
   |
   +--> OpenAI TTS
   +--> chunk merge if reply is long
   |
   v
[Frontend Response]
```

#### Level 1 Explanation

- Process 1 captures the raw user input.
- Process 2 converts raw input into clean text.
- Process 3 extracts business meaning from the text.
- Process 4 retrieves the correct records from the database.
- Process 5 prepares safe and compact context for the LLM.
- Process 6 generates the final reply.
- Process 7 adds voice output for a better user experience.

## 5. Module Breakdown

### 5.1 Input Processing Module

Purpose: convert raw user input into a clean query string.

Current implementation areas:

- Flask routes in `main.py`
- `clean_query()`
- `normalize_space()`
- `normalize_text()`
- `transcribe_audio_bytes()`

Responsibilities:

- receive text or audio
- validate request body
- convert audio to text
- trim extra spaces and normalize casing
- reject blank or invalid input

Outputs:

- cleaned text query
- transcript source
- STT timing

### 5.2 CIBIL Extraction Module

Purpose: detect the user’s CIBIL score from natural language.

Current implementation area:

- `extract_cibil_score()` in `main.py`

Responsibilities:

- detect phrases like `cibil 750` or `credit score 720`
- validate score range between `300` and `900`
- ignore invalid values

Example:

- Input: `I need a personal loan with 760 cibil`
- Output: `760`

### 5.3 Query Understanding Module

Purpose: convert the user query into structured business intent.

Current implementation areas:

- `detect_loan_types()`
- `detect_bank_mentions()`
- `extract_requested_amount()`
- `detect_offer_preferences()`
- `detect_response_intent()`
- `understand_query()`

Responsibilities:

- detect loan category such as home, car, personal, gold, education, or business loan
- detect bank names from database records
- detect requested amount
- detect low-interest or policy/comparison intent
- assemble a final intent object used by retrieval

### 5.4 Retrieval Module

Purpose: fetch the best loan offers from the database.

Current implementation areas:

- `search_db_context()`
- `retrieve_hybrid_records()`
- `build_hybrid_filters()`
- `dedupe_records()`
- `filter_records_by_intent()`

Responsibilities:

- connect to PostgreSQL
- inspect table metadata
- build structured SQL filters
- generate query embeddings
- run pgvector similarity search
- rank results
- limit results
- prepare context-ready records

Current retrieval style:

- **Hybrid retrieval**
- Structured filtering + vector similarity + business ranking

### 5.5 Database Module

Purpose: manage database configuration, schema discovery, and query execution.

Current implementation areas:

- `get_db_settings()`
- `db_enabled()`
- `get_table_columns()`
- `get_table_metadata()`

Responsibilities:

- read DB config from environment variables
- verify the database is configured
- detect important columns dynamically
- support different column naming variations

Why this matters:

- A fresher can work with slightly different table schemas without rewriting everything immediately.

### 5.6 Response Generator Module

Purpose: create the final human-readable answer.

Current implementation areas:

- `build_llm_user_message()`
- `ask_llm()`
- `ask_openai_chat_completion()`
- `render_database_reply()`
- `build_llm_fallback_reply()`
- `get_database_unavailable_reply()`

Responsibilities:

- format retrieved records into LLM-safe context
- send the prompt to OpenAI
- parse the returned answer
- handle model failures
- produce fallback messages when needed

### 5.7 Text-to-Speech Module

Purpose: convert the final reply text into audio.

Current file:

- `tts.py`

Responsibilities:

- call OpenAI TTS
- split long text into safe chunks
- merge multiple WAV chunks into one output
- return base64 audio for frontend playback

### 5.8 UI Module

Purpose: allow users to interact with the assistant in a simple browser interface.

Current file:

- `templates/index.html`

Responsibilities:

- render the interface
- manage chat messages
- record audio
- display reply text
- play assistant audio
- show transcript/debug status to the user

## 6. Tech Stack Details

| Technology | Current Use | Why It Is Used |
|---|---|---|
| Python | Main language | Fast to build backend logic, easy for ML and API integration |
| Flask | Web framework | Lightweight, simple, beginner-friendly, good for small-to-medium backend services |
| OpenAI SDK | LLM + TTS integration | Easy access to chat generation and voice output |
| faster-whisper | Speech-to-text | Efficient local transcription for voice input |
| sentence-transformers | Query embeddings | Converts user queries into vectors for semantic search |
| BAAI/bge-m3 | Embedding model | Strong general-purpose embedding model for retrieval tasks |
| PostgreSQL | Primary database | Reliable relational database with strong SQL support |
| pgvector | Vector similarity search | Enables embedding-based semantic retrieval inside PostgreSQL |
| psycopg | PostgreSQL driver | Native Python connection layer for PostgreSQL |
| HTML/CSS/JavaScript | Frontend UI | Simple browser-based interface without a separate frontend framework |
| pytest | Testing | Easy-to-read testing framework for backend and pipeline validation |

### Why PostgreSQL Over MySQL in the Current Repo

- PostgreSQL works well with `pgvector`, which is important for semantic search.
- The current code already builds PostgreSQL-specific SQL.
- MySQL can support structured filtering, but vector search would need a different implementation.

## 7. Project Folder Structure

### Current Repository Structure

```text
call-comunitor/
├── main.py
├── prompt.py
├── tts.py
├── llm_health_check.py
├── requirements.txt
├── README.md
├── PDR.md
├── .env
├── .env.example
├── sample.py
├── test_db.py
├── test_db_integration.py
├── test_audio_pipeline.py
├── migrations/
│   └── 001_add_interest_rate_min.sql
├── templates/
│   └── index.html
├── server_stdout.log
└── server_stderr.log
```

### Purpose of Each File and Folder

- `main.py`
  Main Flask application. This is the entry point and contains most orchestration logic.

- `prompt.py`
  Contains the shared system prompt and standard fallback messages.

- `tts.py`
  Handles text-to-speech generation and WAV chunk merging.

- `llm_health_check.py`
  Small utility script to verify that the LLM connection is working.

- `requirements.txt`
  Python dependencies required to run the project.

- `README.md`
  Quick start and project summary.

- `PDR.md`
  Full product design and developer handoff document.

- `.env`
  Local environment file for secrets and runtime configuration.

- `.env.example`
  Safe template showing what environment variables must be configured.

- `sample.py`
  Helper or experimental script for local testing.

- `test_db.py`
  Unit tests for database retrieval and response flow.

- `test_db_integration.py`
  Integration-style tests for live database behavior.

- `test_audio_pipeline.py`
  Tests for speech and audio pipeline behavior.

- `migrations/`
  SQL migration files for database changes.

- `templates/`
  Flask HTML templates used by the browser UI.

- `server_stdout.log` and `server_stderr.log`
  Runtime logs useful during local debugging.

### Current Design Observation

The project is currently functional but **backend-heavy and flat**. For a production system, `main.py` should later be split into smaller modules such as:

- `routes/`
- `services/`
- `repositories/`
- `models/`
- `utils/`

This is recommended in the future enhancements section, but the current structure is still easy for a fresher to start with because the flow is centralized.

## 8. API Documentation

Base URL for local development:

```text
http://127.0.0.1:5001
```

### 8.1 `GET /`

Purpose:

- returns the main HTML page

Response:

- content type: `text/html`

Use case:

- open the local web UI in a browser

### 8.2 `POST /api/text`

Purpose:

- accepts a text query and returns the answer as text and audio

Request headers:

```http
Content-Type: application/json
```

Request body:

```json
{
  "query": "I need a home loan with 750 cibil and low interest"
}
```

Sample `curl`:

```bash
curl -X POST http://127.0.0.1:5001/api/text \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"I need a home loan with 750 cibil and low interest\"}"
```

Success response example:

```json
{
  "transcript": "I need a home loan with 750 cibil and low interest",
  "normalized_query": "i need a home loan with 750 cibil and low interest",
  "reply": "SBI Home Loan is a strong match. The interest rate starts at 8.5% and the minimum CIBIL score is 750.",
  "audio": {
    "base64": "UklGRlYAAABXQVZFZm10...",
    "mime_type": "audio/wav",
    "error": null,
    "debug": {
      "provider": "openai",
      "model": "gpt-4o-mini-tts",
      "voice": "marin",
      "response_format": "wav",
      "has_api_key": true
    }
  },
  "transcript_source": "text",
  "search": {
    "enabled": true,
    "table": "bank_offers",
    "matches": 3,
    "error": null,
    "llm_error": null,
    "strategy": "hybrid",
    "intent": {
      "cleaned_query": "i need a home loan with 750 cibil and low interest",
      "bank_name": null,
      "bank_names": [],
      "loan_type": "Home Loan",
      "loan_types": ["Home Loan"],
      "intent": "basic",
      "include_policy_fields": false,
      "apply_interest_sort": true,
      "user_cibil_score": 750,
      "requested_amount": null,
      "preferences": ["low_interest"]
    },
    "bank_mentions": [],
    "using_db_data": true,
    "query_type": "loan_query",
    "debug": {
      "vector_used": "YES",
      "query_embedding_generated": "YES",
      "sql_query_used": "SELECT ...",
      "filters_applied": ["loan_type", "cibil"],
      "retrieval_type": "HYBRID"
    }
  },
  "timings": {
    "stt_ms": 0,
    "db_ms": 83,
    "llm_ms": 911,
    "tts_ms": 420,
    "total_ms": 1414
  }
}
```

Common error responses:

```json
{
  "error": "No query text was provided."
}
```

Status codes:

- `200` on success
- `400` if the query is empty

Important runtime behavior:

- If no matching records are found, response still returns `200` with a clear fallback message.
- If the LLM fails, response still returns `200` with a database-based fallback reply.
- If TTS fails, `audio.error` is populated but the text reply is still returned.

### 8.3 `POST /api/chat`

Purpose:

- accepts voice input and returns text + audio output

Request type:

- `multipart/form-data`

Form fields:

- `audio`: required audio file
- `draft_transcript`: optional text transcript from browser speech recognition

Sample `curl`:

```bash
curl -X POST http://127.0.0.1:5001/api/chat \
  -F "audio=@sample.wav" \
  -F "draft_transcript=Need a personal loan with 730 cibil"
```

Success response:

- same JSON structure as `POST /api/text`

Common error responses:

```json
{
  "error": "No audio file received."
}
```

```json
{
  "error": "The uploaded audio file is empty."
}
```

```json
{
  "error": "No speech detected. Please try again."
}
```

Status codes:

- `200` on success
- `400` for invalid audio input

## 9. Setup Instructions

### Prerequisites

- Python installed locally
- Git installed locally
- PostgreSQL database available
- `pgvector` extension enabled in PostgreSQL
- OpenAI API key
- Internet access for the first embedding-model download, unless the model is already cached locally
- Microphone access if you want to test voice flow

### Step 1: Clone the Project Using Git

If the project is hosted in GitHub or another Git server, clone it first:

```bash
git clone <your-repository-url>
```

Example:

```bash
git clone https://github.com/your-org/ai-loan-assistant.git
```

### Step 2: Move Into the Project Folder

```bash
cd ai-loan-assistant
```

If your folder name is different, use that folder name instead.

### Step 3: Create a Virtual Environment

This creates an isolated Python environment for the project.

```powershell
python -m venv venv
```

### Step 4: Activate the Virtual Environment

#### Windows PowerShell

```powershell
venv\Scripts\Activate.ps1
```

#### Windows Command Prompt

```cmd
venv\Scripts\activate.bat
```

#### macOS or Linux

```bash
source venv/bin/activate
```

After activation, your terminal usually shows `(venv)` at the beginning.

### Step 5: Install the Required Libraries

Install all Python dependencies from `requirements.txt`.

```powershell
pip install -r requirements.txt
```

These libraries include:

- Flask
- OpenAI SDK
- faster-whisper
- psycopg
- sentence-transformers
- pytest

### Step 6: Configure Environment Variables

Create `.env` from `.env.example` and fill in real values.

#### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

#### macOS or Linux

```bash
cp .env.example .env
```

Minimum required variables:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_LLM_MODEL=gpt-5-nano-2025-08-07
OPENAI_TTS_MODEL=gpt-4o-mini-tts
OPENAI_TTS_VOICE=marin

WHISPER_MODEL=base
WHISPER_LANGUAGE=
WHISPER_BEAM_SIZE=1

DB_NAME=your_database_name
DB_USER=postgres
DB_PASSWORD=your_password
DB_HOST=your_database_host
DB_PORT=5432
DB_SSLMODE=require
DB_SCHEMA=avinash
DB_TABLE=bank_offers
DB_RESULT_LIMIT=5

ENABLE_EMBEDDINGS=true
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_COLUMN=embedding_bge_m3
EMBEDDING_DOWNLOAD_TIMEOUT=60
EMBEDDING_LOCAL_ONLY=false

RAG_DEBUG=false
```

### Step 7: Prepare the Database

Important:

- The current code expects PostgreSQL.
- The current retrieval path expects an embedding column to exist.
- Loan data must already be inserted into the table.

Recommended example schema:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS avinash;

CREATE TABLE IF NOT EXISTS avinash.bank_offers (
    id SERIAL PRIMARY KEY,
    bank_name TEXT NOT NULL,
    loan_type TEXT NOT NULL,
    description TEXT,
    interest_rate TEXT,
    interest_rate_min DOUBLE PRECISION,
    interest_rate_max DOUBLE PRECISION,
    min_amount DOUBLE PRECISION,
    max_amount DOUBLE PRECISION,
    min_cibil_score INTEGER,
    repayment_policy TEXT,
    preclosure_charges TEXT,
    terms_conditions TEXT,
    embedding_bge_m3 vector(1024)
);
```

Then run the included migration if needed:

```powershell
psql -h <host> -U <user> -d <db> -f migrations/001_add_interest_rate_min.sql
```

### Step 8: Load Loan Data

Insert sample loan offers into `avinash.bank_offers`.

Important note for freshers:

- This repository does **not** yet include a full data-ingestion script.
- That means database seeding and embedding generation must currently be handled separately.
- If you want a smoother onboarding flow later, add a dedicated ETL or seed script.

### Step 9: Run the Application

```powershell
venv\Scripts\python.exe main.py
```

The app starts at:

```text
http://127.0.0.1:5001
```

Useful run options:

```powershell
venv\Scripts\python.exe main.py --debug
venv\Scripts\python.exe main.py --port 8000
venv\Scripts\python.exe main.py --whisper-model small
venv\Scripts\python.exe main.py --whisper-language en
venv\Scripts\python.exe main.py --beam-size 1
venv\Scripts\python.exe main.py --model gpt-5-nano-2025-08-07
venv\Scripts\python.exe main.py --rag-debug
```

If your virtual environment is already activated, you can also run:

```powershell
python main.py
```

### Step 10: Validate the System

Run tests:

```powershell
venv\Scripts\python.exe -m pytest -q test_db.py
venv\Scripts\python.exe -m pytest -q test_audio_pipeline.py
venv\Scripts\python.exe -m pytest -q test_db_integration.py
```

Optional health check:

```powershell
venv\Scripts\python.exe llm_health_check.py
```

### Beginner Quick Start Summary

For a fresher developer, the simplest flow is:

```bash
git clone <your-repository-url>
cd ai-loan-assistant
python -m venv venv
```

Then activate the environment:

```powershell
venv\Scripts\Activate.ps1
```

Then install the libraries:

```powershell
pip install -r requirements.txt
```

Then configure `.env`, prepare the database, and run:

```powershell
python main.py
```

## 10. Error Handling and Edge Cases

### Request Validation

- Empty text query returns HTTP `400`
- Missing audio file returns HTTP `400`
- Empty audio file returns HTTP `400`
- No speech detected returns HTTP `400`

### Retrieval Edge Cases

- Database not configured: system returns a safe fallback message
- Required table columns missing: system returns a safe fallback message
- Embedding column missing: retrieval cannot complete and fallback is used
- No records found: user gets a clear "no relevant loan offers found" reply

### Query Understanding Edge Cases

- Invalid CIBIL values outside `300-900` are ignored
- Ambiguous loan types may reduce retrieval quality
- Unknown bank names are ignored if not found in DB aliases
- Amount values without units may not be extracted correctly

### Model and Audio Edge Cases

- LLM API failure: database fallback reply is returned
- Empty LLM response: treated as failure
- TTS failure: text response is still returned
- Long reply text: backend splits it into smaller TTS chunks and merges them

### Recommended Fallback Scenarios

- If PostgreSQL is down, return a polite service-unavailable message and log the real reason internally.
- If the embedding model is unavailable, consider adding a structured-search-only fallback in future versions.
- If OpenAI is rate-limited, respond from retrieved DB data without blocking the user.
- If the query is too broad, return top results and ask a clarifying follow-up question in the next version.

## 11. Security Considerations

### Secrets Management

- Store API keys in `.env` or a secret manager
- Never commit real secrets to Git
- Use `.env.example` only as a template

### Input Safety

- Validate all incoming text and files
- Set file-size limits for uploaded audio
- Reject unsupported file types for audio uploads

### Database Safety

- Use parameterized SQL queries
- Keep DB credentials out of source code
- Give the application only the minimum DB permissions it needs

### API Safety

- Add authentication if the API is exposed outside localhost
- Add rate limiting to avoid abuse or accidental cost spikes
- Add request logging with PII masking

### Privacy

- CIBIL score and loan queries are sensitive financial data
- Avoid logging full personal queries in production
- Mask secrets and personal data in error logs

### Model Safety

- Keep the LLM grounded in retrieved records
- Do not allow the model to invent loan offers
- Add output review rules for regulated financial use cases

## 12. Future Enhancements

### Architecture Improvements

- Split `main.py` into smaller modules
- Add service and repository layers
- Add a proper config class
- Add Docker support for reproducible deployment

### Product Improvements

- Add user authentication and session history
- Add admin panel to manage loan offers
- Add loan comparison view in the UI
- Add multilingual support for Indian languages
- Add follow-up question handling

### Retrieval Improvements

- Add structured-only fallback when embeddings are unavailable
- Add better ranking rules for tenure, amount, and CIBIL fit
- Add cache for repeated queries
- Add a data ingestion pipeline for bulk bank-offer upload

### Platform Improvements

- Add CI/CD pipeline
- Add environment-specific configs for dev, staging, and production
- Add centralized logging and monitoring
- Add API versioning
- Add background jobs for embedding generation

### Database Improvements

- Add audit columns such as `created_at` and `updated_at`
- Add soft-delete and record versioning
- Add separate tables for banks, offers, policies, and documents
- Add MySQL support only if there is a strong business requirement

## Final Notes for a Fresher Developer

- Start by reading `main.py`, `prompt.py`, and `tts.py`.
- Run `POST /api/text` first before testing audio flow.
- Make sure your PostgreSQL table exists before debugging the LLM.
- If the app returns fallback text, inspect `search.error`, `search.llm_error`, and the server logs.
- Treat the database as the source of truth and the LLM as the explanation layer.

This project already has a strong base for a practical RAG assistant. The next major improvement should be **modularizing the backend** and **adding a proper data-ingestion pipeline** so new developers can onboard faster.
