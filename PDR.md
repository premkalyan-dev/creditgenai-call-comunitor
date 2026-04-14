# Product Design Report

## 1. Project Overview

### Project name and repository name

Project name: `Credit AI Call Communicator`, as documented in `README.md`.

Frontend brand shown to users: `CreditGen AI`, as rendered in `templates/index.html`.

Repository name: `call-comunitor`.

### Problem statement

Loan information is often spread across database rows, policy text, and lender-specific eligibility rules. A borrower or operator may ask a natural language question such as low-interest options, bank-specific policy questions, or CIBIL-based eligibility, but raw database records are not suitable for direct user conversation. This system solves that gap by retrieving loan offers from PostgreSQL, reducing them to a small trusted context, and returning a short answer in both text and speech.

### Objective

The system accepts a voice query or a text query, normalizes the request, retrieves matching loan offers from PostgreSQL with hybrid vector filtering, sends only a compact record set to the language model, and returns a JSON payload containing the transcript, the answer, debug search metadata, synthesized audio, and timing information.

### Target users

- Loan seekers who want a quick spoken or textual answer about bank loan offers.
- Demo or support operators who need a voice-first interface for answering loan questions from a known database.
- QA engineers who need a predictable API contract with debug fields such as `search.error`, `search.debug.sql_query_used`, and `audio.error`.
- New developers joining the team who need a small Flask codebase with explicit retrieval and fallback behavior.

## 2. System Architecture

### High-level architecture

```text
+----------------------+
| User in browser      |
| templates/index.html |
+----------+-----------+
           |
           | GET /
           v
+----------------------+
| Flask app            |
| main.py -> create_app() |
+----------+-----------+
           |
           | POST /api/chat or POST /api/text
           v
+----------------------+
| app.routes.api       |
| chat() / text_chat() |
| process_query()      |
+----+---------+-------+
     |         |
     |         +------------------------------+
     |                                        |
     v                                        v
+----------------------+            +----------------------+
| STT layer            |            | Retrieval layer      |
| transcribe_audio_bytes() |        | search_db_context()  |
| browser SpeechRecognition |       | understand_query()   |
+-----------+----------+            | retrieve_hybrid_records() |
            |                       +-----------+----------+
            |                                   |
            |                                   v
            |                       +----------------------+
            |                       | PostgreSQL + pgvector|
            |                       | bank_offers table    |
            |                       +----------------------+
            |                                   |
            +--------------------+--------------+
                                 |
                                 v
                      +----------------------+
                      | LLM layer            |
                      | ask_llm()            |
                      | OpenAI chat API      |
                      +-----------+----------+
                                  |
                                  v
                      +----------------------+
                      | TTS layer            |
                      | build_audio_payload()|
                      | speak()              |
                      | OpenAI audio API     |
                      +-----------+----------+
                                  |
                                  v
                      +----------------------+
                      | JSON response        |
                      | reply + audio +      |
                      | search + timings     |
                      +----------------------+
```

### Frontend layer

The frontend is a single rendered template in `templates/index.html`. It uses browser APIs such as `MediaRecorder`, `SpeechRecognition`, `fetch()`, and `Audio` to support voice capture, live transcript preview, automatic silence-based submission, and reply playback. The template defines client-side functions such as `beginRecording()`, `stopRecording()`, `startRecognition()`, `startAudioMonitor()`, `sendAudio()`, `speakReply()`, and `handleVoiceButton()`, and it keeps an in-memory `conversationHistory` buffer capped to the latest ten messages.

### Backend layer

The backend is a Flask application created by `create_app()` in `app/__init__.py` and launched by `main.py`. Request handling lives in `app/routes/api.py`, where `chat()` handles multipart audio uploads plus optional `draft_transcript` and `conversation_history`, `text_chat()` handles JSON text requests with `query` and optional `conversation_history`, and `process_query()` orchestrates normalization, query classification, retrieval, fallback logic, LLM generation, TTS generation, and response assembly.

### LLM layer

The LLM layer is implemented in `app/services/llm.py`. `ask_llm()` builds a compact prompt with `build_llm_user_message()`, sends it to OpenAI through `ask_openai_chat_completion()`, strips code fences with `strip_code_fences()`, and logs suspected hallucinated bank names with `_log_hallucinated_banks()`. The current code ignores the `api_url` argument and always uses `OpenAI(api_key=...)` from `get_llm_client()`.

### Database layer

The database layer lives in `app/repositories/db.py` and `app/services/retrieval.py`. `initialize_db_connection_pool()` creates a shared `psycopg_pool.ConnectionPool`, `get_table_metadata()` introspects the configured table through `information_schema.columns`, and `retrieve_hybrid_records()` executes parameterized SQL against the configured schema and table. The retrieval path depends on a PostgreSQL table with an embedding column, currently defaulting to `avinash.bank_offers` and `embedding_bge_m3` from `.env.example`.

### TTS layer

The TTS layer is split across `tts.py`, `app/services/audio.py`, and `app/routes/api.py`. `speak()` calls the OpenAI audio speech API, `split_text_for_tts()` and `merge_wav_chunks()` handle long replies safely, `build_audio_payload()` base64-encodes the audio, and `generate_tts_audio()` runs inside a shared `ThreadPoolExecutor` so TTS work stays outside the request context.

### STT layer

The system has two STT paths in actual code. The browser uses `SpeechRecognition` for a live draft transcript in `templates/index.html`, and the backend uses `transcribe_audio_bytes()` in `app/services/audio.py` with the OpenAI Whisper transcription API (`whisper-1`) when the browser does not send a usable `draft_transcript`. In the response, `transcript_source` shows whether the final transcript came from `browser-live`, `whisper`, or `text`.

### How components interact

1. `main.py` imports `create_app()` and starts the Flask application.
2. `create_app()` loads environment variables with `load_env_file()`, validates the dedicated OpenAI keys for LLM, STT, and TTS, initializes the embedding model with `init_embedding_model()`, and optionally initializes the PostgreSQL pool with `initialize_db_connection_pool()`.
3. A browser loads `GET /`, which is served by `index()` in `app/routes/api.py`.
4. For voice usage, `templates/index.html` records microphone audio and posts it to `POST /api/chat` with optional `draft_transcript` and serialized `conversation_history`.
5. For text usage, a client posts JSON to `POST /api/text` with `query` and optional `conversation_history`.
6. `chat()` either trusts `draft_transcript` or calls `transcribe_audio_bytes()` to get the transcript.
7. `process_query()` normalizes the text with `normalize_space()` and `clean_query()`.
8. `detect_query_type()` decides whether the request is a greeting or a loan query.
9. Greeting requests skip retrieval and LLM work, build a fixed reply with `build_greeting_response()`, and immediately start TTS through `generate_tts_audio()`.
10. Loan queries call `search_db_context()`, which reads table metadata, calls `understand_query()`, and performs hybrid retrieval through `retrieve_hybrid_records()`.
11. If records exist, `process_query()` calls `ask_llm()` to format the answer from those records and forwards any provided `conversation_history`.
12. If retrieval fails, `get_database_unavailable_reply()` is used instead of calling the LLM.
13. If the LLM fails, `build_llm_fallback_reply()` formats a database-backed response instead of returning HTTP 500.
14. The final reply text is sent to TTS by `generate_tts_audio()`, wrapped by `_wait_for_tts_result()`, and returned as JSON with `reply`, `search`, `audio`, and `timings`.

## 3. End-to-End Workflow

### Text query flow

1. A client sends `POST /api/text` to `text_chat()` with JSON containing `query` and optional `conversation_history`.
2. `text_chat()` reads the payload with `request.get_json(silent=True)`, extracts `query`, and forwards `conversation_history` to `process_query()`.
3. `process_query()` builds `original_query` with `normalize_space()` and `cleaned_query` with `clean_query()`.
4. If `cleaned_query` is empty, `process_query()` returns `jsonify({"error": "No query text was provided."}), 400`.
5. `detect_query_type()` checks whether the request is a pure greeting or a loan query.
6. If the query is a greeting, `build_greeting_response()` returns the fixed greeting string and `generate_tts_audio()` starts TTS immediately.
7. If the query is not a greeting, `search_db_context()` is called with the cleaned query and `DB_RESULT_LIMIT`.
8. Inside `search_db_context()`, `get_db_connection_pool()` gets a PostgreSQL connection and `get_table_metadata()` discovers real column names for bank, loan type, description, interest rate, amount, policy, and embedding fields.
9. `understand_query()` derives `bank_names`, `loan_types`, `intent`, `include_policy_fields`, `user_cibil_score`, `requested_amount`, and `preferences`.
10. `retrieve_hybrid_records()` calls `get_query_embedding()` and builds SQL filters with `build_hybrid_filters()`.
11. The SQL query ranks rows by `cibil_score_distance`, `distance`, and optionally `interest_rate_min`, then converts rows to normalized records with `build_record()`. If the embedding similarity threshold removes every row, the function keeps the SQL candidates as a fallback instead of returning an empty set immediately.
12. `format_context_records()` converts the selected records into compact text context.
13. Back in `process_query()`, if records exist, `ask_llm()` formats the final answer and includes any provided `conversation_history` ahead of the new user message.
14. If `ask_llm()` raises an exception, `format_llm_error_for_logs()` logs it and `build_llm_fallback_reply()` returns a database-only answer.
15. If retrieval returns no records and no error, `NO_DB_FALLBACK_RESPONSE` from `prompt.py` is returned.
16. If retrieval returns an error, `get_database_unavailable_reply()` returns `DB_UNAVAILABLE_RESPONSE`.
17. `generate_tts_audio()` submits TTS work to the executor, `_wait_for_tts_result()` waits for up to eight seconds, and the final JSON response is returned.

### Audio query flow

1. The browser records audio in `templates/index.html` through `beginRecording()` and `MediaRecorder`.
2. `startRecognition()` optionally captures a live browser transcript with `SpeechRecognition`.
3. `noteSpeechActivity()`, `scheduleSilenceTimeout()`, and `startAudioMonitor()` work together to stop recording after `SILENCE_DURATION_MS = 3000`, and `startAudioMonitor()` also acts as the silence fallback when live browser transcription is unavailable.
4. `sendAudio()` posts multipart form data to `POST /api/chat` with `audio`, `draft_transcript`, and serialized `conversation_history`.
5. `chat()` reads `request.files["audio"]`, `request.form["draft_transcript"]`, and `request.form["conversation_history"]`.
6. If there is no `audio` part, `chat()` returns `jsonify({"error": "No audio file received."}), 400`.
7. If the uploaded file is empty, `chat()` returns `jsonify({"error": "The uploaded audio file is empty."}), 400`.
8. If `draft_transcript` is present, `chat()` uses it directly, sets `transcript_source` to `browser-live`, and sets `stt_ms` to `0`.
9. Otherwise, `chat()` calls `transcribe_audio_bytes()` to send the uploaded audio to OpenAI Whisper and sets `transcript_source` to `whisper`.
10. If the final transcript is empty, `chat()` returns `jsonify({"error": "No speech detected. Please try again."}), 400`.
11. `chat()` parses `conversation_history` as JSON and falls back to an empty list when the form value is invalid or not a list.
12. The remaining flow is identical to the text flow because `chat()` hands the transcript to `process_query()`.

### Fallback flow

1. If the database is not configured, `db_enabled()` returns `False`, `search_db_context()` returns no records with `strategy` set to `none`, and `process_query()` returns `NO_DB_FALLBACK_RESPONSE`.
2. If the database is configured but unavailable, `get_db_connection_pool()` or the surrounding `try` block inside `search_db_context()` returns `error`, and `process_query()` calls `get_database_unavailable_reply()`.
3. If the table is missing required columns such as a bank column, loan type column, or embedding column, `search_db_context()` returns an `error` string and `process_query()` again uses `get_database_unavailable_reply()`.
4. If `get_query_embedding()` fails because embeddings are disabled or the model failed to load, `retrieve_hybrid_records()` returns `retrieval_error`, and the API still returns HTTP 200 with a fallback reply and `search.error`.
5. If vector similarity filters out every hybrid row after SQL execution, `retrieve_hybrid_records()` falls back to the deduplicated SQL candidates instead of returning no records immediately.
6. If `ask_llm()` fails for rate limiting or other OpenAI errors, `process_query()` catches the exception and uses `build_llm_fallback_reply()`.
7. If `speak()` fails inside `build_audio_payload()`, the API still returns HTTP 200, but `audio.base64` becomes `null` and `audio.error` contains the failure detail.
8. If the executor future times out inside `_wait_for_tts_result()`, `_build_tts_error_result("TTS timeout")` is returned and the rest of the JSON payload stays intact.

## 4. Data Flow Diagram

### Level 0 DFD

```text
+------------------+      audio/text request      +---------------------------+
| End user/browser | ---------------------------> | Loan assistant system     |
+------------------+                              | Flask + retrieval + LLM   |
        ^                                        | + STT + TTS               |
        |                                        +------------+--------------+
        |                                                     |
        |                 spoken/text answer                  |
        + <---------------------------------------------------+
                                                              |
                                      loan search / metadata  |
                                                              v
                                                   +------------------+
                                                   | PostgreSQL       |
                                                   | bank_offers data |
                                                   +------------------+
                                                              ^
                                                              |
                                        prompt + TTS request  |
                                                              |
                                                   +------------------+
                                                   | OpenAI APIs      |
                                                   | chat and speech  |
                                                   +------------------+
```

At level 0, the system acts as one process that accepts user audio or text, reads structured offer data from PostgreSQL, calls OpenAI for response wording and speech synthesis, and returns a combined JSON result to the browser. This matches the actual orchestration inside `process_query()`.

### Level 1 DFD

```text
+------------------+
| End user/browser |
+--------+---------+
         |
         v
+---------------------------+
| P1 input capture          |
| chat() / text_chat()      |
+--------+------------------+
         |
         v
+---------------------------+
| P2 transcript processing  |
| transcribe_audio_bytes()  |
| normalize_space()         |
| clean_query()             |
+--------+------------------+
         |
         v
+---------------------------+      read schema/meta      +----------------------+
| P3 query understanding    | -------------------------> | D1 PostgreSQL table  |
| understand_query()        |                            | avinash.bank_offers  |
| retrieve_hybrid_records() | <------------------------- | loan offer rows      |
+--------+------------------+                            +----------------------+
         |
         v
+---------------------------+
| P4 response generation    |
| ask_llm()                 |
| build_llm_fallback_reply()|
| get_database_unavailable_reply() |
+--------+------------------+
         |
         v
+---------------------------+
| P5 audio synthesis        |
| build_audio_payload()     |
| speak()                   |
+--------+------------------+
         |
         v
+------------------+
| End user/browser |
+------------------+
```

At level 1, the internal pipeline becomes visible. `P1` accepts either multipart audio or JSON text, `P2` resolves the final transcript, `P3` converts the transcript into structured retrieval signals and queries PostgreSQL, `P4` builds the textual answer with the LLM or fallback helpers, and `P5` turns that answer into audio. The code also contains an in-memory metadata cache in `TABLE_METADATA_CACHE`, but the primary persistent data store is the PostgreSQL table configured by `DB_SCHEMA` and `DB_TABLE`.

## 5. Module Breakdown

### Input Processing Module

Purpose: receive user input, normalize it, and pass it into the query pipeline.

Current implementation file and function names: `app/routes/api.py` with `chat()`, `text_chat()`, and `process_query()`; `app/services/audio.py` with `transcribe_audio_bytes()`; `app/utils/text.py` with `normalize_space()` and `clean_query()`.

Responsibilities:

- Accept multipart audio requests in `chat()`.
- Accept JSON text requests in `text_chat()`.
- Convert uploaded bytes to transcript with `transcribe_audio_bytes()`.
- Normalize raw text with `normalize_space()` and `clean_query()`.
- Reject empty input before retrieval or LLM work starts.

Input and output description: input is either an uploaded audio file plus optional `draft_transcript` and optional `conversation_history`, or a JSON object with `query` and optional `conversation_history`. Output is a normalized transcript string passed to `process_query()`, or a `400` JSON error when the request is invalid.

### CIBIL Extraction Module

Purpose: detect the user's stated credit score so retrieval can rank offers by CIBIL proximity.

Current implementation file and function names: `app/services/intent.py` with `extract_cibil_score()`.

Responsibilities:

- Search for `cibil` and `credit score` patterns in the normalized query.
- Validate that the extracted number is between `300` and `900`.
- Return an integer or `None`.
- Print debug information for extracted values.

Input and output description: input is a user query string. Output is an `int` such as `720` or `None` when no valid score is present.

### Query Understanding Module

Purpose: convert free text into retrieval-ready signals such as loan type, bank name, policy intent, amount, and preferences.

Current implementation file and function names: `app/services/intent.py` with `detect_query_type()`, `detect_intent()`, `detect_loan_types()`, `detect_bank_mentions()`, `extract_requested_amount()`, `detect_offer_preferences()`, `detect_response_intent()`, `should_include_policy_fields()`, and `understand_query()`.

Responsibilities:

- Separate greetings from loan queries with `detect_query_type()`.
- Detect canonical loan categories with `detect_intent()` and `detect_loan_types()`.
- Resolve bank aliases against real database values with `detect_bank_mentions()`.
- Extract requested amount values such as `5 lakh` or `INR 250000` with `extract_requested_amount()`.
- Decide whether the user wants policy detail, comparison detail, or basic detail.

Input and output description: input is a normalized query plus live table metadata and a database connection. Output is a structured dictionary containing `bank_names`, `loan_types`, `intent`, `include_policy_fields`, `user_cibil_score`, `requested_amount`, and `preferences`.

### Retrieval Module

Purpose: fetch candidate loan offers from PostgreSQL, rank them, and build prompt-ready context.

Current implementation file and function names: `app/services/retrieval.py` with `search_db_context()`, `retrieve_hybrid_records()`, `build_hybrid_filters()`, `get_query_embedding()`, `format_context_records()`, `dedupe_records()`, `filter_records_by_intent()`, and `build_record()`.

Responsibilities:

- Read the configured table shape through `get_table_metadata()`.
- Generate a query embedding with `get_query_embedding()`.
- Build SQL filters for bank names, loan types, requested amount, and minimum eligible CIBIL with `build_hybrid_filters()`.
- Rank results by vector distance, CIBIL proximity among eligible rows, and optionally `interest_rate_min`.
- Keep SQL candidate rows as a fallback when the similarity threshold removes every hybrid match.
- Build compact LLM context with `format_context_records()`.
- Return retrieval debug information in `debug`.

Input and output description: input is a cleaned query string, table metadata, database settings, and a live PostgreSQL connection. Output is a dictionary with `items`, `error`, `intent`, `bank_mentions`, `strategy`, `context`, and `debug`.

### Database Module

Purpose: manage connection pooling, table metadata discovery, and CSV-driven inserts.

Current implementation file and function names: `app/repositories/db.py` with `get_db_settings()`, `db_enabled()`, `build_db_conninfo()`, `initialize_db_connection_pool()`, `get_db_connection_pool()`, `get_table_columns()`, and `get_table_metadata()`; `seed.py` with `connect_db()`, `fetch_existing_keys()`, `reset_table()`, and `insert_records()`.

Responsibilities:

- Load database settings from `.env`.
- Create a singleton `ConnectionPool`.
- Cache table metadata in `TABLE_METADATA_CACHE`.
- Infer actual bank, loan, description, interest, policy, and embedding column names.
- Seed PostgreSQL rows and vector embeddings from CSV input.

Input and output description: input is environment configuration, CSV records, and database connections. Output is pooled connections, inferred metadata, and inserted or skipped database rows.

### Response Generator Module

Purpose: convert retrieved records into user-facing text while keeping the database as the source of truth.

Current implementation file and function names: `app/services/llm.py` with `ask_llm()`, `ask_openai_chat_completion()`, `build_llm_user_message()`, `build_greeting_response()`, `build_llm_fallback_reply()`, `get_database_unavailable_reply()`, `build_response_from_records()`, and `append_debug_reply()`.

Responsibilities:

- Build a compact prompt using only selected database fields.
- Call OpenAI chat completion through `ask_openai_chat_completion()`.
- Return a friendly greeting for greeting-only requests.
- Fall back to database-only text when the LLM fails.
- Inject extra debug text when `RAG_DEBUG` is enabled.
- Log likely hallucinated bank mentions with `_log_hallucinated_banks()`.

Input and output description: input is the user query plus compact database records or fallback context. Output is a short reply string suitable for both the UI and TTS.

### Text-to-Speech Module

Purpose: turn the reply text into base64-encoded WAV audio for playback in the browser.

Current implementation file and function names: `app/routes/api.py` with `generate_tts_audio()` and `_wait_for_tts_result()`; `app/services/audio.py` with `build_audio_payload()`; `tts.py` with `get_tts_settings()`, `split_text_for_tts()`, `merge_wav_chunks()`, and `speak()`.

Responsibilities:

- Load TTS settings from environment variables.
- Split long answers into sentence-safe chunks with `split_text_for_tts()`.
- Call the OpenAI speech API through `speak()`.
- Merge multiple WAV chunks with `merge_wav_chunks()`.
- Encode WAV bytes into the final `audio` JSON payload.
- Run TTS concurrently with response assembly through `_tts_executor`.

Input and output description: input is the final reply string. Output is an `audio` dictionary containing `base64`, `mime_type`, `error`, and `debug`.

### UI Module

Purpose: provide a voice-first chat interface that records audio, shows transcript feedback, and plays replies automatically.

Current implementation file and function names: `templates/index.html` with `beginRecording()`, `startRecognition()`, `startAudioMonitor()`, `sendAudio()`, `speakReply()`, `stopRecording()`, and `handleVoiceButton()`.

Responsibilities:

- Start and stop microphone recording with `MediaRecorder`.
- Capture optional live transcript text with `SpeechRecognition`.
- Auto-submit after `SILENCE_DURATION_MS = 3000`, with `startAudioMonitor()` providing a silence fallback when live browser transcription is unavailable.
- Maintain a rolling in-memory `conversationHistory` list and send it with each request.
- Render user and assistant messages.
- Decode and play returned base64 audio.

Input and output description: input is browser microphone data and JSON responses from the Flask API. Output is a rendered conversation and audible reply playback.

## 6. Tech Stack Details

| Technology | Current Use | Why It Is Used |
| --- | --- | --- |
| `Flask==3.1.0` | Used for `create_app()`, route registration, request parsing, JSON responses, and HTML rendering. | It keeps the service small, readable, and easy to run locally. |
| `numpy==2.2.4` | Not imported directly in the repository code, but pinned in `requirements.txt` as part of the runtime stack used by the ML dependencies. | It supports the numerical ecosystem behind the speech and embedding libraries. |
| `openai==1.75.0` | Used in `app/services/llm.py`, `app/services/audio.py`, and `tts.py` for chat completion, Whisper STT, and TTS. | It provides the LLM, STT, and speech synthesis clients while still allowing separate API keys per layer. |
| `psycopg[binary]==3.2.9` | Used in `app/repositories/db.py`, `app/services/retrieval.py`, and `seed.py` for PostgreSQL access. | It supports parameterized SQL, dynamic identifiers, and PostgreSQL connectivity without compiling a local driver. |
| `psycopg-pool==3.3.0` | Used in `initialize_db_connection_pool()` for pooled database connections. | It avoids reconnecting on every request and centralizes cleanup. |
| `pytest==8.3.5` | Used by `test_db.py`, `test_audio_pipeline.py`, `test_db_integration.py`, and `test_frontend_voice_flow.py`. | It provides repeatable regression coverage for backend, frontend, and audio flows. |
| `requests==2.32.3` | Used in `test_db.py` to simulate realistic HTTP-style LLM exceptions. | It helps test logging and fallback behavior around rate limits and response bodies. |
| `sentence-transformers==3.4.1` | Used in `app/services/retrieval.py` and `seed.py` for embedding creation. | It powers hybrid retrieval by generating dense vectors for both queries and seeded database rows. |

### Why PostgreSQL was chosen over alternatives

PostgreSQL is the natural fit for the current implementation because the code does not behave like a pure vector-store system or a pure document-store system. `retrieve_hybrid_records()` depends on pgvector distance ranking through `<=>`, `search_full_text_records()` depends on PostgreSQL full-text search, `build_hybrid_filters()` depends on structured SQL predicates over columns such as `bank_name`, `loan_type`, `min_amount`, and `max_amount`, and `get_table_metadata()` depends on `information_schema.columns`. A separate vector database would not replace the structured SQL needs, and a document database would not match the existing SQL-plus-vector query design without a substantial rewrite.

## 7. Project Folder Structure

### Actual folder and file tree

```text
call-comunitor/
|-- .env
|-- .env.example
|-- .gitignore
|-- llm_health_check.py
|-- main.py
|-- PDR.md
|-- project.zip
|-- prompt.py
|-- README.md
|-- requirements.txt
|-- sample.py
|-- seed.py
|-- server_stderr.log
|-- server_stdout.log
|-- test_audio_pipeline.py
|-- test_db.py
|-- test_db_integration.py
|-- test_frontend_voice_flow.py
|-- tts.py
|-- .pytest_cache/
|-- app/
|   |-- __init__.py
|   |-- config.py
|   |-- repositories/
|   |   |-- __init__.py
|   |   `-- db.py
|   |-- routes/
|   |   |-- __init__.py
|   |   `-- api.py
|   |-- services/
|   |   |-- __init__.py
|   |   |-- audio.py
|   |   |-- intent.py
|   |   |-- llm.py
|   |   `-- retrieval.py
|   `-- utils/
|       |-- __init__.py
|       `-- text.py
|-- data/
|   `-- sample_loan_offers.csv
|-- migrations/
|   |-- 001_add_interest_rate_min.sql
|   `-- 002_add_filter_indexes.sql
|-- templates/
|   `-- index.html
|-- venv/
`-- __pycache__/
```

### Purpose of every file and folder

- `.env`: local runtime configuration and secrets.
- `.env.example`: starter configuration template.
- `.gitignore`: repository ignore rules.
- `llm_health_check.py`: intended health-check CLI for the LLM path, but currently out of sync with `main.py`.
- `main.py`: runtime entry point that creates the Flask app.
- `PDR.md`: product design report.
- `project.zip`: archived project artifact.
- `prompt.py`: prompt text and fallback constants.
- `README.md`: existing manual documentation.
- `requirements.txt`: Python dependency manifest.
- `sample.py`: ad hoc database connection test script with hardcoded credentials.
- `seed.py`: CSV ingestion and embedding-generation script.
- `server_stderr.log`: local error log output.
- `server_stdout.log`: local standard output log.
- `test_audio_pipeline.py`: tests for TTS, STT, and `/api/chat`.
- `test_db.py`: core unit tests for intent, retrieval, and fallback logic.
- `test_db_integration.py`: live database smoke tests.
- `test_frontend_voice_flow.py`: tests for the voice-only frontend behavior.
- `tts.py`: OpenAI TTS client plus WAV chunking and merging helpers.
- `.pytest_cache/`: generated pytest cache folder.
- `app/`: main application package.
- `app/__init__.py`: app factory and startup orchestration.
- `app/config.py`: constants, patterns, and env helpers.
- `app/repositories/`: database access package.
- `app/repositories/db.py`: connection pool and metadata discovery logic.
- `app/routes/`: Flask route package.
- `app/routes/api.py`: HTML and API route handlers plus the main pipeline.
- `app/services/`: service layer package.
- `app/services/audio.py`: STT wrapper and final audio payload creation.
- `app/services/intent.py`: query understanding and extraction logic.
- `app/services/llm.py`: prompt construction, OpenAI calls, and text fallbacks.
- `app/services/retrieval.py`: retrieval, ranking, filtering, and context formatting.
- `app/utils/`: utility package.
- `app/utils/text.py`: normalization helpers for text and column names.
- `data/`: static sample data folder.
- `data/sample_loan_offers.csv`: example loan-offer CSV used for seeding.
- `migrations/`: raw SQL migration folder.
- `migrations/001_add_interest_rate_min.sql`: legacy migration for `loan_policies`.
- `migrations/002_add_filter_indexes.sql`: index creation script for `avinash.bank_offers`.
- `templates/`: Flask template folder.
- `templates/index.html`: the browser UI.
- `venv/`: local virtual environment directory.
- `__pycache__/`: generated Python bytecode cache directory.

### Entry points, utilities, and configs

- Entry points: `main.py`, `app/__init__.py`, `app/routes/api.py`, `seed.py`, and `llm_health_check.py`.
- Utilities: `app/utils/text.py`, `app/services/audio.py`, and `tts.py`.
- Configs: `.env.example`, `.env`, `requirements.txt`, `app/config.py`, and `prompt.py`.

### Current design observations and future structure improvements

- The main request orchestration currently lives in `app/routes/api.py`; moving it into a dedicated application service would improve separation of concerns.
- The repository mixes multiple product names, which can confuse onboarding and QA.
- `llm_health_check.py` imports symbols that no longer exist in `main.py`, so it should be fixed or removed.
- `sample.py` should not remain in the repository with hardcoded secrets.
- The migration story is incomplete because there is no base schema creation migration for `avinash.bank_offers`.
- The codebase would be cleaner with a `scripts/` folder for utilities such as `seed.py` and any health checks.

## 8. API Documentation

### Route: `GET /`

- Purpose: render the browser UI through `index()`.
- Request headers:
- optional `Accept: text/html`
- Request body or form fields with types:
- none
- Sample curl command:

```bash
curl -X GET http://127.0.0.1:5000/
```

- Full success response example:

```html
<!DOCTYPE html>
<html lang="en">
  <head>
    <title>CreditGen AI</title>
  </head>
  <body>
    ...
  </body>
</html>
```

- All possible error responses with status codes:
- no custom error payload is defined in the route
- unexpected template failures would surface as a generic Flask `500`
- Important runtime behavior notes:
- `index()` injects `llm_model`, `whisper_model`, `whisper_language`, `beam_size`, `db_enabled`, and `db_table` into the template
- this route returns HTML, not JSON

### Route: `POST /api/chat`

- Purpose: accept audio, obtain a transcript, run retrieval plus response generation, and return text plus audio.
- Request headers:
- `Content-Type: multipart/form-data`
- Request body or form fields with types:
- `audio`: file, required
- `draft_transcript`: `string`, optional
- `conversation_history`: JSON-encoded `array`, optional
- Sample curl command:

```bash
curl -X POST http://127.0.0.1:5000/api/chat \
  -F "audio=@voice.webm" \
  -F "draft_transcript=need a low interest car loan"
```

- Full success response example as JSON:

```json
{
  "transcript": "need a low interest car loan",
  "normalized_query": "need a low interest car loan",
  "reply": "SBI offers a car loan with interest around 8.40% to 9.15% and a minimum CIBIL score of 700.",
  "audio": {
    "base64": "UklGRlIAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQAAAAA=",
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
  "transcript_source": "browser-live",
  "search": {
    "enabled": true,
    "table": "bank_offers",
    "matches": 1,
    "error": null,
    "llm_error": null,
    "strategy": "hybrid",
    "intent": {
      "cleaned_query": "need a low interest car loan",
      "bank_name": null,
      "bank_names": [],
      "loan_type": "Car Loan",
      "loan_types": ["Car Loan"],
      "intent": "basic",
      "include_policy_fields": false,
      "apply_interest_sort": true,
      "user_cibil_score": null,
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
      "filters_applied": ["loan_type"],
      "retrieval_type": "HYBRID"
    }
  },
  "timings": {
    "stt_ms": 0,
    "db_ms": 18,
    "llm_ms": 421,
    "tts_ms": 612,
    "tts_concurrent": true,
    "total_ms": 1043
  }
}
```

- All possible error responses with status codes:
- `400`: `{"error": "No audio file received."}`
- `400`: `{"error": "The uploaded audio file is empty."}`
- `400`: `{"error": "No speech detected. Please try again."}`
- `400`: `{"error": "No query text was provided."}` if the final transcript normalizes to empty text
- Important runtime behavior notes:
- if `draft_transcript` is present, `chat()` skips `transcribe_audio_bytes()` and sets `transcript_source` to `browser-live`
- otherwise `chat()` sends the uploaded bytes to OpenAI Whisper through `transcribe_audio_bytes()`
- invalid or non-list `conversation_history` form data is ignored and replaced with `[]`
- `process_query()` starts TTS concurrently after the reply text exists
- database, LLM, and TTS failures still return HTTP `200` unless the request itself is invalid

### Route: `POST /api/text`

- Purpose: accept text input and return the same reply structure as the audio route.
- Request headers:
- `Content-Type: application/json`
- Request body or form fields with types:
- `query`: `string`, required
- `conversation_history`: `array`, optional
- Sample curl command:

```bash
curl -X POST http://127.0.0.1:5000/api/text \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"lowest interest home loan\"}"
```

- Full success response example as JSON:

```json
{
  "transcript": "lowest interest home loan",
  "normalized_query": "lowest interest home loan",
  "reply": "HDFC offers a home loan with interest around 8.55% to 9.30% and a minimum CIBIL score of 720.",
  "audio": {
    "base64": "UklGRlIAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQAAAAA=",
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
    "matches": 1,
    "error": null,
    "llm_error": null,
    "strategy": "hybrid",
    "intent": {
      "cleaned_query": "lowest interest home loan",
      "bank_name": null,
      "bank_names": [],
      "loan_type": "Home Loan",
      "loan_types": ["Home Loan"],
      "intent": "basic",
      "include_policy_fields": false,
      "apply_interest_sort": true,
      "user_cibil_score": null,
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
      "filters_applied": ["loan_type"],
      "retrieval_type": "HYBRID"
    }
  },
  "timings": {
    "stt_ms": 0,
    "db_ms": 14,
    "llm_ms": 397,
    "tts_ms": 588,
    "tts_concurrent": true,
    "total_ms": 999
  }
}
```

- All possible error responses with status codes:
- `400`: `{"error": "No query text was provided."}`
- Important runtime behavior notes:
- `text_chat()` extracts `query`, forwards optional `conversation_history`, and delegates to `process_query()`
- greetings skip retrieval and return `search.strategy = "greeting"`
- if the database is unavailable, the route still returns HTTP `200` with a fallback reply and `search.error`

## 9. Setup Instructions

### Environment variables from `.env.example`

| Variable | Description | Example value |
| --- | --- | --- |
| `OPENAI_API_KEY_LLM` | OpenAI credential used by `get_llm_client()` and `ask_llm()`. | `your_openai_llm_key_here` |
| `OPENAI_API_KEY_STT` | OpenAI credential used by Whisper transcription in `transcribe_audio_bytes()`. | `your_openai_stt_key_here` |
| `OPENAI_API_KEY_TTS` | OpenAI credential used by `get_tts_client()` and `speak()`. | `your_openai_tts_key_here` |
| `OPENAI_LLM_MODEL` | chat model name used by `ask_llm()`. | `gpt-5-nano-2025-08-07` |
| `OPENAI_TTS_MODEL` | speech model name used by `speak()`. | `gpt-4o-mini-tts` |
| `OPENAI_TTS_VOICE` | voice name used by `speak()`. | `marin` |
| `RAG_DEBUG` | toggles debug text injection into replies. | `false` |
| `WHISPER_MODEL` | compatibility setting exposed in the UI; local Whisper loading is no longer used at startup. | `base` |
| `WHISPER_LANGUAGE` | optional forced Whisper language. | empty string for auto-detect |
| `WHISPER_BEAM_SIZE` | beam size used in transcription. | `1` |
| `DB_NAME` | PostgreSQL database name. | `your_database_name` |
| `DB_USER` | PostgreSQL username. | `postgres` |
| `DB_PASSWORD` | PostgreSQL password. | `your_password` |
| `DB_HOST` | PostgreSQL host. | `your_database_host` |
| `DB_PORT` | PostgreSQL port. | `5432` |
| `DB_SSLMODE` | PostgreSQL SSL mode. | `require` |
| `DB_SCHEMA` | schema name used by retrieval and seeding. | `avinash` |
| `DB_TABLE` | table name used by retrieval and seeding. | `bank_offers` |
| `DB_RESULT_LIMIT` | retrieval limit passed into `search_db_context()`. | `5` |
| `ENABLE_EMBEDDINGS` | enables query and seed embedding generation. | `true` |
| `EMBEDDING_MODEL` | sentence-transformer model name. | `BAAI/bge-m3` |
| `EMBEDDING_COLUMN` | pgvector column name. | `embedding_bge_m3` |
| `EMBEDDING_DOWNLOAD_TIMEOUT` | Hugging Face timeout value used during model loading. | `60` |
| `EMBEDDING_LOCAL_ONLY` | restricts embedding model loading to local files. | `false` |

Current code also reads optional environment variables that are not listed in `.env.example`: `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`, and `OPENROUTER_MODEL`.

### Database preparation

The repository does not include a base schema creation migration for the active `avinash.bank_offers` path, so the SQL below is derived from `seed.py`, `get_table_metadata()`, and `retrieve_hybrid_records()`. The `VECTOR(1024)` dimension is an inference for `BAAI/bge-m3` and should be adjusted if your embedding model dimension differs.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS avinash;

CREATE TABLE IF NOT EXISTS avinash.bank_offers (
    id BIGSERIAL PRIMARY KEY,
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
    status TEXT,
    embedding_bge_m3 VECTOR(1024)
);
```

Repository gap to note honestly: `migrations/001_add_interest_rate_min.sql` targets `loan_policies`, while `.env.example`, `seed.py`, and `migrations/002_add_filter_indexes.sql` target `avinash.bank_offers`.

### Windows PowerShell

1. Prerequisites checklist
- Install Python `3.11` or later.
- Install PostgreSQL with pgvector support.
- Ensure an OpenAI account and API key are available.
- Ensure your browser can access the microphone if you will test `/api/chat`.
2. Clone the repo

```powershell
git clone <your-repo-url>
cd call-comunitor
```

3. Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

5. Configure `.env` from `.env.example`

```powershell
Copy-Item .env.example .env
```

Fill in all variables using the table above.

6. Apply schema and migrations

```powershell
psql -h <db-host> -U <db-user> -d <db-name> -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -h <db-host> -U <db-user> -d <db-name> -f migrations\002_add_filter_indexes.sql
```

Apply `migrations\001_add_interest_rate_min.sql` only if you are intentionally maintaining the legacy `loan_policies` table.

7. Load loan data

The default CSV path in `seed.py` is `data/loan_offers.csv`, but the repository currently ships `data/sample_loan_offers.csv`. Use the explicit path below unless you create the missing default file.

```powershell
python seed.py --csv data\sample_loan_offers.csv --dry-run
python seed.py --csv data\sample_loan_offers.csv --reset
```

8. Run the application with all CLI flag options

The application entry point `main.py` does not expose its own CLI flags.

```powershell
python main.py
```

Alternative Flask command:

```powershell
flask --app main run --debug
```

Repository CLI scripts and flags:

```powershell
python seed.py --csv data\sample_loan_offers.csv
python seed.py --csv data\sample_loan_offers.csv --dry-run
python seed.py --csv data\sample_loan_offers.csv --reset
python llm_health_check.py --env .env --model gpt-5-nano-2025-08-07 --query "Need a low interest personal loan"
```

Honest gap: `llm_health_check.py` currently imports `DEFAULT_LLM_MODEL`, `ask_llm()`, `format_llm_error_for_logs()`, and `load_env_file()` from `main.py`, but `main.py` no longer exposes them, so the script needs refactoring before it can be used reliably.

9. Validate with test commands

```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m pytest -q test_db.py
.\venv\Scripts\python.exe -m pytest -q test_audio_pipeline.py
.\venv\Scripts\python.exe -m pytest -q test_frontend_voice_flow.py
.\venv\Scripts\python.exe -m pytest -q test_db_integration.py
```

Current review note: the test suite mostly passes, but `test_db.py::test_build_llm_user_message_contains_only_cleaned_records` currently fails because `build_llm_user_message()` now prefixes the prompt with `Available loan offers from database:` and formats the interest range differently from the assertion.

10. Beginner quick start summary block

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python seed.py --csv data\sample_loan_offers.csv --reset
python main.py
```

### macOS / Linux

1. Prerequisites checklist
- Install Python `3.11` or later.
- Install PostgreSQL with pgvector support.
- Ensure an OpenAI account and API key are available.
- Ensure your browser can access the microphone for voice testing.
2. Clone the repo

```bash
git clone <your-repo-url>
cd call-comunitor
```

3. Create and activate virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

5. Configure `.env` from `.env.example`

```bash
cp .env.example .env
```

Fill in all variables using the table above.

6. Apply schema and migrations

```bash
psql -h <db-host> -U <db-user> -d <db-name> -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -h <db-host> -U <db-user> -d <db-name> -f migrations/002_add_filter_indexes.sql
```

Apply `migrations/001_add_interest_rate_min.sql` only if you are intentionally maintaining the legacy `loan_policies` table.

7. Load loan data

```bash
python seed.py --csv data/sample_loan_offers.csv --dry-run
python seed.py --csv data/sample_loan_offers.csv --reset
```

8. Run the application with all CLI flag options

The application entry point `main.py` does not expose its own CLI flags.

```bash
python main.py
```

Alternative Flask command:

```bash
flask --app main run --debug
```

Repository CLI scripts and flags:

```bash
python seed.py --csv data/sample_loan_offers.csv
python seed.py --csv data/sample_loan_offers.csv --dry-run
python seed.py --csv data/sample_loan_offers.csv --reset
python llm_health_check.py --env .env --model gpt-5-nano-2025-08-07 --query "Need a low interest personal loan"
```

9. Validate with test commands

```bash
venv/bin/python -m pytest -q
venv/bin/python -m pytest -q test_db.py
venv/bin/python -m pytest -q test_audio_pipeline.py
venv/bin/python -m pytest -q test_frontend_voice_flow.py
venv/bin/python -m pytest -q test_db_integration.py
```

10. Beginner quick start summary block

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python seed.py --csv data/sample_loan_offers.csv --reset
python main.py
```

## 10. Error Handling and Edge Cases

### Request validation errors

- `text_chat()` returns `400` when `query` is missing or blank after trimming.
- `chat()` returns `400` when `audio` is missing.
- `chat()` returns `400` when the uploaded file is empty.
- `chat()` returns `400` when transcription produces no usable speech text.
- There is no explicit request-size protection for uploaded audio, so very large uploads remain a risk.

### Retrieval edge cases

- `search_db_context()` returns `strategy = "none"` when the database is disabled.
- Missing required columns such as `bank_name`, `loan_type`, or the embedding column cause `search_db_context()` to return an `error` string.
- `retrieve_hybrid_records()` falls back to SQL candidates even when similarity falls below `MIN_EMBEDDING_SIMILARITY`.
- `build_hybrid_filters()` applies a hard CIBIL eligibility filter when `user_cibil_score` is present, and skips that filter entirely when the score is missing.

### Query understanding edge cases

- `detect_query_type()` treats almost every non-empty input as `loan_query` unless it matches a strict greeting pattern.
- `extract_cibil_score()` ignores values outside `300` to `900`.
- `extract_requested_amount()` only supports the formats coded in its regex patterns.
- `detect_bank_mentions()` depends on real bank names being present in the configured database table.

### Model and audio edge cases

- `ask_openai_chat_completion()` raises a runtime error if OpenAI returns no message content.
- `build_llm_fallback_reply()` provides a DB-backed answer when the LLM fails after retrieval succeeds.
- `build_audio_payload()` returns `audio.error` instead of crashing the request when TTS fails.
- `_wait_for_tts_result()` returns `audio.error = "TTS timeout"` after eight seconds.
- `split_text_for_tts()` protects TTS from overlong inputs by chunking on sentence boundaries.

### Recommended fallback scenarios for each failure type

- Validation failures should remain short `400` responses with clear messages.
- Database failures should continue returning `DB_UNAVAILABLE_RESPONSE`, but startup-time health checks should be added to catch them earlier.
- LLM failures should keep using `build_llm_fallback_reply()` because it still returns useful data-backed output.
- TTS failures should keep returning text with `audio.base64 = null` so the UI can still display the answer.
- STT failures should keep allowing `draft_transcript` as the fast fallback when browser speech recognition works.

## 11. Security Considerations

### Secrets management

- `.env` must stay local and out of version control.
- `sample.py` contains hardcoded credentials and should be removed immediately.
- `get_llm_client()` and `get_tts_client()` correctly stop execution when `OPENAI_API_KEY_LLM` or `OPENAI_API_KEY_TTS` is missing.

### Input safety

- SQL values are parameterized through `psycopg`, which is good protection against injection.
- Uploaded audio is read into memory in one step in `chat()`, so file-size controls are still needed.
- There is no authentication, rate limiting, or abuse throttling on the API endpoints.

### Database safety

- `psycopg.sql.Identifier` is used for dynamic identifiers, which is safer than raw string concatenation.
- There is no automatic startup migration runner, so schema drift can surface only at runtime.
- The mixed use of `loan_policies` and `bank_offers` should be resolved to reduce accidental operator mistakes.

### API safety

- The app assumes a trusted or internal usage model.
- There is no auth layer, no role model, and no CSRF or API token system.
- Expensive LLM and TTS calls can be triggered freely by any caller who can reach the server.

### Privacy

- Browser live transcript stays on-device in `SpeechRecognition`, but fallback STT is sent to OpenAI Whisper when the browser draft transcript is unavailable.
- User transcripts and selected database context are sent to OpenAI for chat completion.
- Final reply text is sent to OpenAI again for speech synthesis.
- Debug prints and server logs may contain operational details that should not be exposed in production.

### Model safety

- `SYSTEM_PROMPT` explicitly tells the model to use only `CLEANED_RECORDS`.
- `_log_hallucinated_banks()` provides a warning mechanism for unsupported bank names in LLM output.
- There is no hard validator that blocks unsupported generated claims before TTS playback.
- `RAG_DEBUG` should stay off in production because it injects retrieval internals into the reply text.

## 12. Future Enhancements

### Architecture improvements

- Move `process_query()` into a dedicated orchestration service.
- Add startup validation for env vars, database connectivity, and table metadata.
- Replace raw SQL files with a real migration framework.

### Product improvements

- Add a true text input UI fallback for browsers without voice features.
- Normalize the product name across the UI, README, and code comments.
- Surface whether a response came from LLM output, greeting logic, or DB fallback.

### Retrieval improvements

- Add explicit pgvector index creation guidance and validation.
- Add configurable similarity thresholds and ranking strategies per loan type.
- Add optional hard eligibility filters when the product requires strict qualification rules.

### Platform improvements

- Add authentication and rate limiting.
- Add CI for automated test runs.
- Add monitoring around `search.error`, `search.llm_error`, `audio.error`, and latency fields in `timings`.

### Database improvements

- Create a canonical base schema migration for `avinash.bank_offers`.
- Resolve the `loan_policies` versus `bank_offers` split across migrations and tests.
- Consider uniqueness constraints and explicit indexing strategy for the active schema.

## Final Notes for a Fresher Developer

### What files to read first

- Read `app/routes/api.py` first to understand the full request lifecycle.
- Read `app/services/retrieval.py` next to understand how the query becomes SQL and vector search.
- Read `app/services/intent.py` to understand query understanding and CIBIL extraction.
- Read `app/services/llm.py` to understand prompt construction and fallback text behavior.
- Read `templates/index.html` last to understand the browser recording and playback loop.

### What to test first

- Test `POST /api/text` with a greeting to confirm the greeting fast path.
- Test `POST /api/text` with a real loan query to inspect `search.debug` and `timings`.
- Test `POST /api/chat` with `draft_transcript` to validate the voice route without depending entirely on Whisper.
- Run `test_db.py` and `test_audio_pipeline.py` first because they cover the most central backend behaviors.

### Common debugging tips referencing actual response fields

- Check `search.error` first to see whether the failure is database-related.
- Check `search.llm_error` to confirm whether the LLM failed but the request still fell back successfully.
- Check `search.debug.sql_query_used` and `search.debug.filters_applied` to understand the retrieval path.
- Check `search.strategy` to confirm whether the query used `greeting`, `hybrid`, or `none`.
- Check `audio.error` when text is present but voice playback fails.
- Check `timings.stt_ms`, `timings.db_ms`, `timings.llm_ms`, and `timings.tts_ms` to identify the slowest step.
- Check `transcript_source` to confirm whether `/api/chat` used `whisper` or `browser-live`.

### One paragraph summarising the philosophy of the system

The core philosophy of the system is that the database remains the source of truth and the language model is used mainly as a formatter, not as a fact source. The pipeline first normalizes and understands the query, then retrieves a compact and relevant record set from PostgreSQL, then asks the LLM to phrase those retrieved facts naturally, and finally converts the answer into audio for a voice-first user experience. Even when one component fails, the system tries to return something useful through explicit fallback logic and debug-friendly response fields instead of failing silently.

### Retrieval Module

Purpose: fetch the best database-backed loan records for the structured query.

Current implementation file and function names: `app/services/retrieval.py` with `search_db_context()`, `build_hybrid_filters()`, `retrieve_hybrid_records()`, `format_context_records()`, `build_record()`, and `dedupe_records()`.

Responsibilities:

- Clamp result count with `clamp_result_limit()`.
- Initialize the embedding model with `init_embedding_model()`.
- Generate query embeddings with `get_query_embedding()`.
- Build SQL filters for bank, loan type, amount, and optional CIBIL eligibility with `build_hybrid_filters()`.
- Rank results by vector distance, optional CIBIL distance among eligible rows, and optional interest sorting in `retrieve_hybrid_records()`.
- Preserve deduplicated SQL candidates when the vector similarity threshold removes all rows.
- Convert matched rows into compact context through `format_context_records()`.

Input and output description: input is a normalized query string and a limit. Output is a dictionary with `items`, `error`, `intent`, `bank_mentions`, `strategy`, `context`, and `debug`.

Design note: the file also contains `search_structured_records()`, `search_full_text_records()`, `search_like_records()`, `fetch_exact_match()`, `fetch_embedding_match()`, and `search_embedding_records()`, but the active production path from `search_db_context()` currently calls only `retrieve_hybrid_records()`.

### Database Module

Purpose: manage configuration, connection pooling, and schema introspection for the PostgreSQL backend.

Current implementation file and function names: `app/repositories/db.py` with `get_db_settings()`, `db_enabled()`, `build_db_conninfo()`, `initialize_db_connection_pool()`, `get_db_connection_pool()`, `get_table_columns()`, `find_preferred_column()`, and `get_table_metadata()`.

Responsibilities:

- Read database settings from environment variables.
- Decide whether DB retrieval is enabled.
- Create and reuse a shared `ConnectionPool`.
- Query `information_schema.columns` for real table metadata.
- Resolve preferred bank, loan, description, interest, amount, policy, and embedding columns.
- Cache metadata in `TABLE_METADATA_CACHE`.

Input and output description: input is environment configuration and an active PostgreSQL connection. Output is either a pool object, a metadata dictionary, or an exception string handled upstream by `search_db_context()`.

### Response Generator Module

Purpose: build the user-facing answer from database records and model output.

Current implementation file and function names: `app/services/llm.py` with `build_llm_user_message()`, `ask_openai_chat_completion()`, `ask_llm()`, `build_llm_fallback_reply()`, `get_database_unavailable_reply()`, `render_database_reply()`, and `append_debug_reply()`; `app/routes/api.py` with `process_query()`.

Responsibilities:

- Format compact database context for the LLM.
- Call the OpenAI chat completion API.
- Strip accidental code fences from model output.
- Fall back to deterministic database formatting when the model fails.
- Append retrieval diagnostics when `RAG_DEBUG` is enabled.
- Log suspected hallucinated bank names that are not present in the selected records.

Input and output description: input is the original query and a small list of database records. Output is a reply string that either comes from the LLM or from deterministic fallback helpers.

### Text-to-Speech Module

Purpose: convert the final reply text into playable audio and package it for the frontend.

Current implementation file and function names: `tts.py` with `get_tts_client()`, `get_tts_settings()`, `split_text_for_tts()`, `merge_wav_chunks()`, and `speak()`; `app/services/audio.py` with `build_audio_payload()`; `app/routes/api.py` with `generate_tts_audio()`, `_build_tts_error_result()`, and `_wait_for_tts_result()`.

Responsibilities:

- Read TTS configuration and validate `OPENAI_API_KEY_TTS`.
- Chunk long replies into sentence-safe pieces.
- Call OpenAI speech generation for each chunk.
- Merge WAV chunks into one response.
- Base64-encode audio for transport in JSON.
- Return structured TTS errors instead of failing the whole request.

Input and output description: input is a final reply string. Output is an `audio` object with `base64`, `mime_type`, `error`, and `debug`.

### UI Module

Purpose: provide a voice-first browser experience for recording, displaying transcript progress, and playing replies.

Current implementation file and function names: `templates/index.html` with `beginRecording()`, `stopRecording()`, `startRecognition()`, `startAudioMonitor()`, `sendAudio()`, `speakReply()`, `setState()`, `noteSpeechActivity()`, and the `ui` helper object methods.

Responsibilities:

- Render the voice-only interface and conversation history.
- Manage microphone recording and silence detection.
- Show a persistent live transcript panel while the user speaks, with browser-side draft updates and fallback status text.
- Submit audio plus serialized `conversation_history` to `/api/chat`.
- Play returned audio automatically.
- Surface frontend notices such as microphone or transcript errors.

Input and output description: input is user microphone audio and server JSON responses. Output is DOM updates, automatic audio playback, and multipart requests to the backend.

## 6. Tech Stack Details

| Technology | Current use | Why It Is Used |
| --- | --- | --- |
| `Flask==3.1.0` | HTTP server, routing, JSON responses, and template rendering | The app is a small synchronous web service with a single blueprint and a single HTML template. |
| `numpy==2.2.4` | No direct imports in repository code | It is a numeric dependency used by the ML stack behind embeddings and speech tooling. |
| `openai==1.75.0` | Chat completions in `ask_openai_chat_completion()`, Whisper transcription in `transcribe_audio_bytes()`, and speech synthesis in `speak()` | One client library serves the LLM, STT, and TTS layers while still allowing separate API keys per layer. |
| `psycopg[binary]==3.2.9` | PostgreSQL connections, SQL composition, and parameterized queries | The code relies on PostgreSQL-specific SQL and safe server-side query execution. |
| `psycopg-pool==3.3.0` | Shared connection pooling in `initialize_db_connection_pool()` | Pooling avoids reconnect cost on every request and fits the Flask deployment model. |
| `pytest==8.3.5` | Unit and integration tests in `test_db.py`, `test_audio_pipeline.py`, `test_db_integration.py`, and `test_frontend_voice_flow.py` | It validates request handling, retrieval behavior, TTS behavior, and template constraints. |
| `requests==2.32.3` | Test-only error object construction in `test_db.py` | It is used to build realistic HTTP error objects for LLM failure tests. |
| `sentence-transformers==3.4.1` | Embedding model loading in `init_embedding_model()` and query embedding in `get_query_embedding()` | It powers the pgvector search path used by `retrieve_hybrid_records()`. |
| PostgreSQL | Primary application data store | The system stores structured loan offers in relational rows and introspects the schema dynamically. |
| `pgvector` | Vector similarity operator `<=>` in `retrieve_hybrid_records()` | The active retrieval path performs embedding distance ranking directly in SQL. |
| Browser APIs | Frontend voice workflow in `templates/index.html` | `MediaRecorder`, `SpeechRecognition`, `fetch()`, and `Audio` enable a voice-first UI without a frontend framework. |
| In-memory usage tracker | Runtime usage accounting in `app/services/usage_tracker.py` and `GET /api/usage` | It records per-model calls, tokens, audio-seconds estimates, and errors for LLM, STT, and TTS. |

### Why PostgreSQL was chosen over alternatives

PostgreSQL is not just a generic persistence choice in this codebase. The retrieval code depends on PostgreSQL-specific features in multiple places:

- `retrieve_hybrid_records()` uses the pgvector distance operator `<=>`.
- `search_full_text_records()` uses `to_tsvector()`, `websearch_to_tsquery()`, and `ts_rank_cd()`.
- `get_table_columns()` reads `information_schema.columns` for runtime metadata discovery.
- Query building relies on `ILIKE`, typed casting such as `%s::vector`, and schema-qualified identifiers.
- Connection pooling is handled through `psycopg_pool`, which matches the current PostgreSQL client stack.

Because those features are already coded into the active retrieval path, moving to SQLite, MySQL, or a document store would require more than a connection-string change. It would require redesigning the vector search, metadata discovery, and text search logic.

## 7. Project Folder Structure

### Actual tree

```text
call-comunitor/
|-- .env
|-- .env.example
|-- .gitignore
|-- README.md
|-- PDR.md
|-- main.py
|-- prompt.py
|-- tts.py
|-- llm_health_check.py
|-- seed.py
|-- sample.py
|-- requirements.txt
|-- test_audio_pipeline.py
|-- test_db.py
|-- test_db_integration.py
|-- test_frontend_voice_flow.py
|-- server_stdout.log
|-- server_stderr.log
|-- project.zip
|-- app/
|   |-- __init__.py
|   |-- config.py
|   |-- repositories/
|   |   |-- __init__.py
|   |   `-- db.py
|   |-- routes/
|   |   |-- __init__.py
|   |   `-- api.py
|   |-- services/
|   |   |-- __init__.py
|   |   |-- audio.py
|   |   |-- intent.py
|   |   |-- llm.py
|   |   |-- retrieval.py
|   |   `-- usage_tracker.py
|   `-- utils/
|       |-- __init__.py
|       `-- text.py
|-- data/
|   `-- sample_loan_offers.csv
|-- migrations/
|   |-- 001_add_interest_rate_min.sql
|   `-- 002_add_filter_indexes.sql
|-- templates/
|   `-- index.html
|-- .pytest_cache/
|-- __pycache__/
`-- venv/
```

Generated directories such as `.pytest_cache/`, `__pycache__/`, and `venv/` are present in the repository root but are runtime or local-development artifacts rather than source modules.

### Purpose of every file and folder

- `app/`: main application package.
- `app/__init__.py`: application factory that loads config, Whisper, embeddings, the DB pool, and the API blueprint.
- `app/config.py`: constants, query patterns, and environment loading helpers.
- `app/repositories/`: data-access package.
- `app/repositories/__init__.py`: re-exports DB helpers.
- `app/repositories/db.py`: DB configuration, pooling, and table metadata discovery.
- `app/routes/`: HTTP route package.
- `app/routes/__init__.py`: re-exports `api_bp` and `process_query()`.
- `app/routes/api.py`: route handlers and request orchestration.
- `app/services/`: domain-service package.
- `app/services/__init__.py`: re-exports service helpers used in tests and other modules.
- `app/services/audio.py`: backend STT wrapper and TTS payload builder.
- `app/services/intent.py`: query classification, CIBIL extraction, amount extraction, and bank detection.
- `app/services/llm.py`: prompt construction, LLM calls, fallback replies, and reply filtering helpers.
- `app/services/retrieval.py`: hybrid retrieval logic, SQL builders, record formatting, and embedding helpers.
- `app/utils/`: small shared utility package.
- `app/utils/__init__.py`: re-exports text helpers.
- `app/utils/text.py`: normalization helpers for queries and column names.
- `data/`: sample input data folder.
- `data/sample_loan_offers.csv`: sample loan-offer CSV used by `seed.py`.
- `migrations/`: manual SQL migration folder.
- `migrations/001_add_interest_rate_min.sql`: legacy migration for `loan_policies`, not aligned with the default current table name.
- `migrations/002_add_filter_indexes.sql`: index creation script for `avinash.bank_offers`.
- `templates/`: server-rendered frontend template folder.
- `templates/index.html`: voice-only UI, CSS, and browser-side JavaScript.
- `.env`: local runtime secrets and environment overrides.
- `.env.example`: documented example environment file.
- `.gitignore`: ignore rules for secrets, logs, caches, archives, and virtual environments.
- `README.md`: repo overview and high-level workflow notes.
- `PDR.md`: this product design report.
- `main.py`: application entry point used to start Flask.
- `prompt.py`: shared prompt text and fallback messages.
- `tts.py`: standalone OpenAI TTS client and audio-chunk utilities.
- `llm_health_check.py`: intended LLM health-check script, but currently stale because it imports symbols from `main.py` that are not defined there.
- `seed.py`: CSV validation, embedding generation, and database seeding utility.
- `sample.py`: ad hoc PostgreSQL connection script with hardcoded credentials; it is not wired into the application and is a security risk in its current form.
- `requirements.txt`: Python dependency manifest.
- `test_audio_pipeline.py`: tests for TTS chunking, STT behavior, and `/api/chat` pipeline wiring.
- `test_db.py`: main unit test suite for normalization, retrieval, fallbacks, and LLM helpers.
- `test_db_integration.py`: live database integration tests that skip when the configured DB is unavailable.
- `test_frontend_voice_flow.py`: template assertions for voice-only behavior and silence timeout logic.
- `server_stdout.log`: captured server standard-output log file.
- `server_stderr.log`: captured server error log file.
- `project.zip`: archive artifact present in the root and not referenced by runtime code.
- `.pytest_cache/`: local pytest cache directory.
- `__pycache__/`: Python bytecode cache directory.
- `venv/`: local virtual environment directory.

### Entry points, utilities, and configs

- Entry point: `main.py`.
- Utility scripts: `seed.py`, `llm_health_check.py`, and `sample.py`.
- Main configuration files: `.env.example`, `.env`, `requirements.txt`, and `.gitignore`.
- Main runtime template: `templates/index.html`.

### Current design observations and what should be improved in future

- The repository root is still flat. Runtime code, tests, logs, docs, and scripts sit side by side.
- `migrations/` is incomplete because it does not include a base schema creation script and one migration targets `loan_policies` while the app defaults to `avinash.bank_offers`.
- `llm_health_check.py` and `sample.py` behave like utilities but currently live in the root beside the production entry point.
- The template is voice-only, but the backend still exposes `/api/text`; that split is useful for testing, but it is not surfaced in the UI.
- A cleaner next layout would move documentation into `docs/`, helper scripts into `scripts/`, tests into `tests/`, and runtime logs out of the repository tree.

## 8. API Documentation

### `GET /`

Purpose: serve the voice-first web interface from `templates/index.html`.

Request headers:

- `Accept: text/html` is typical in a browser.

Request body or form fields with types:

- None.

Sample curl command:

```bash
curl http://127.0.0.1:5000/
```

Success response example as JSON:

```json
{
  "note": "This route returns rendered HTML from templates/index.html, not a JSON payload.",
  "status_code": 200,
  "template": "index.html"
}
```

All possible error responses with status codes:

- `500`: no custom error contract exists for unexpected template or server failures.

Important runtime behavior notes:

- `index()` passes `llm_model`, `whisper_model`, `whisper_language`, `beam_size`, `db_enabled`, and `db_table` into the template renderer.
- The current `templates/index.html` file does not contain Jinja placeholders, so those values are not actually shown in the rendered page.

### `POST /api/chat`

Purpose: accept recorded audio, optionally reuse a live browser transcript, then return a loan answer in both text and synthesized audio.

Request headers:

- `Content-Type: multipart/form-data`

Request body or form fields with types:

- `audio`: uploaded audio file, required.
- `draft_transcript`: `string`, optional.
- `conversation_history`: JSON-encoded `array`, optional.

Sample curl command:

```bash
curl -X POST http://127.0.0.1:5000/api/chat \
  -F "audio=@voice.webm;type=audio/webm" \
  -F "draft_transcript=lowest interest car loan"
```

Full success response example as JSON:

```json
{
  "transcript": "Car loan",
  "normalized_query": "car loan",
  "reply": "Approved car loan response",
  "transcript_source": "whisper",
  "search": {
    "enabled": true,
    "table": "bank_offers",
    "matches": 1,
    "error": null,
    "llm_error": null,
    "strategy": "hybrid",
    "intent": {
      "cleaned_query": "car loan",
      "loan_types": [
        "Car Loan"
      ]
    },
    "bank_mentions": [],
    "using_db_data": true,
    "query_type": "loan_query",
    "debug": {
      "vector_used": "YES",
      "query_embedding_generated": "YES",
      "sql_query_used": "SELECT ... ORDER BY distance ASC LIMIT %s",
      "filters_applied": [
        "loan_type"
      ],
      "retrieval_type": "HYBRID"
    }
  },
  "audio": {
    "base64": "cmVwbHktYXVkaW8=",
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
  "timings": {
    "stt_ms": 187,
    "db_ms": 31,
    "llm_ms": 642,
    "tts_ms": 418,
    "tts_concurrent": true,
    "total_ms": 1278
  }
}
```

All possible error responses with status codes:

- `400`

```json
{
  "error": "No audio file received."
}
```

- `400`

```json
{
  "error": "The uploaded audio file is empty."
}
```

- `400`

```json
{
  "error": "No speech detected. Please try again."
}
```

- `400`

```json
{
  "error": "No query text was provided."
}
```

- `500`: no explicit JSON handler exists for unexpected uncaught exceptions.

Important runtime behavior notes:

- If `draft_transcript` is present, `chat()` skips `transcribe_audio_bytes()` and sets `transcript_source` to `browser-live`.
- If `conversation_history` is present, `chat()` parses it as JSON and ignores it when it is invalid or not a list.
- Database, LLM, and TTS failures are usually returned as HTTP `200` with fallback information in `search.error`, `search.llm_error`, or `audio.error`.
- Greeting queries skip retrieval and LLM work and return `search.strategy` as `greeting`.
- `timings.tts_concurrent` is always returned as `true` because TTS work runs through a background executor.

### `POST /api/text`

Purpose: accept a direct text query and return the same response contract used by the audio endpoint.

Request headers:

- `Content-Type: application/json`

Request body or form fields with types:

- `query`: `string`, required in practice.
- `conversation_history`: `array`, optional.

Sample curl command:

```bash
curl -X POST http://127.0.0.1:5000/api/text \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"lowest interest car loan\"}"
```

Full success response example as JSON:

```json
{
  "transcript": "lowest interest car loan",
  "normalized_query": "lowest interest car loan",
  "reply": "The language model is temporarily unavailable, so here is the database-backed result instead.\n\nBank: SBI\nLoan: Car Loan\nInterest: 8.40% - 9.15%",
  "transcript_source": "text",
  "search": {
    "enabled": true,
    "table": "bank_offers",
    "matches": 1,
    "error": null,
    "llm_error": "429 Client Error: Too Many Requests",
    "strategy": "hybrid",
    "intent": {
      "cleaned_query": "lowest interest car loan",
      "loan_types": [
        "Car Loan"
      ]
    },
    "bank_mentions": [],
    "using_db_data": true,
    "query_type": "loan_query",
    "debug": {
      "vector_used": "YES",
      "query_embedding_generated": "YES",
      "sql_query_used": "SELECT ... ORDER BY cibil_score_distance ASC NULLS LAST, distance ASC LIMIT %s",
      "filters_applied": [
        "loan_type"
      ],
      "retrieval_type": "HYBRID"
    }
  },
  "audio": {
    "base64": null,
    "mime_type": "audio/wav",
    "error": "OPENAI_API_KEY_TTS is not set. Add it to your environment or .env file.",
    "debug": {
      "provider": "openai",
      "model": "gpt-4o-mini-tts",
      "voice": "marin",
      "response_format": "wav",
      "has_api_key": false
    }
  },
  "timings": {
    "stt_ms": 0,
    "db_ms": 24,
    "llm_ms": 811,
    "tts_ms": 5,
    "tts_concurrent": true,
    "total_ms": 840
  }
}
```

All possible error responses with status codes:

- `400`

```json
{
  "error": "No query text was provided."
}
```

- `500`: no explicit JSON handler exists for unexpected uncaught exceptions.

Important runtime behavior notes:

- `text_chat()` accepts invalid or empty JSON silently and falls back to an empty dictionary before validation.
- `text_chat()` forwards optional `conversation_history` directly into `process_query()`.
- The frontend template does not currently expose text input, so `/api/text` is mainly useful for testing, automation, or external clients.
- Like `/api/chat`, most DB, LLM, and TTS failures still return HTTP `200` with inline fallback fields.

## 9. Setup Instructions

### Environment variables from `.env.example`

| Variable | Description | Example value |
| --- | --- | --- |
| `OPENAI_API_KEY_LLM` | API key used by `ask_llm()` and `get_llm_client()` | `your_openai_llm_key_here` |
| `OPENAI_API_KEY_STT` | API key used by `transcribe_audio_bytes()` for Whisper transcription | `your_openai_stt_key_here` |
| `OPENAI_API_KEY_TTS` | API key used by `speak()` and `get_tts_client()` | `your_openai_tts_key_here` |
| `OPENAI_LLM_MODEL` | Model name used for chat completions | `gpt-5-nano-2025-08-07` |
| `OPENAI_TTS_MODEL` | Model name used for speech synthesis | `gpt-4o-mini-tts` |
| `OPENAI_TTS_VOICE` | Voice name for TTS output | `marin` |
| `RAG_DEBUG` | Enables `append_debug_reply()` output in the user reply text | `false` |
| `WHISPER_MODEL` | Whisper checkpoint name loaded in `create_app()` | `base` |
| `WHISPER_LANGUAGE` | Optional Whisper language override; blank means auto | `` |
| `WHISPER_BEAM_SIZE` | Beam size passed to Whisper transcription | `1` |
| `DB_NAME` | PostgreSQL database name | `your_database_name` |
| `DB_USER` | PostgreSQL user name | `postgres` |
| `DB_PASSWORD` | PostgreSQL password | `your_password` |
| `DB_HOST` | PostgreSQL host name | `your_database_host` |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_SSLMODE` | PostgreSQL SSL mode | `require` |
| `DB_SCHEMA` | PostgreSQL schema that contains the offer table | `avinash` |
| `DB_TABLE` | PostgreSQL loan-offer table name | `bank_offers` |
| `DB_RESULT_LIMIT` | Max result count requested from retrieval | `5` |
| `ENABLE_EMBEDDINGS` | Enables embedding model loading and vector retrieval | `true` |
| `EMBEDDING_MODEL` | Sentence transformer model name | `BAAI/bge-m3` |
| `EMBEDDING_COLUMN` | Vector column name in PostgreSQL | `embedding_bge_m3` |
| `EMBEDDING_DOWNLOAD_TIMEOUT` | Timeout used for Hugging Face downloads | `60` |
| `EMBEDDING_LOCAL_ONLY` | Forces local-only model loading when `true` | `false` |

Additional runtime settings exist in code but are not listed in `.env.example`: `WHISPER_DEVICE` defaults to `cpu` and `WHISPER_COMPUTE_TYPE` defaults to `int8`.

### Database preparation SQL

The repository does not ship a complete base schema migration for the current default table. The following SQL block is a manual schema setup derived from `seed.py`, `retrieve_hybrid_records()`, and `.env.example`.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS avinash;

CREATE TABLE IF NOT EXISTS avinash.bank_offers (
    id BIGSERIAL PRIMARY KEY,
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
    embedding_bge_m3 VECTOR
);

CREATE INDEX IF NOT EXISTS idx_bank_offers_loan_type
    ON avinash.bank_offers (loan_type);

CREATE INDEX IF NOT EXISTS idx_bank_offers_bank_name
    ON avinash.bank_offers (bank_name);

CREATE INDEX IF NOT EXISTS idx_bank_offers_min_cibil_score
    ON avinash.bank_offers (min_cibil_score);

CREATE INDEX IF NOT EXISTS idx_bank_offers_interest_rate_min
    ON avinash.bank_offers (interest_rate_min);
```

Current code can also read optional fields such as `processing_fee`, `min_tenure`, `max_tenure`, `contact_person`, `contact_phone`, and `contact_email`, but no migration in this repository creates them.

### Windows PowerShell

1. Prerequisites checklist

- Install Python `3.11` or newer.
- Install PostgreSQL with the `pgvector` extension available.
- Make sure `psql` is available in `PATH`.
- Make sure network access to the configured database host is allowed.
- Make sure an OpenAI API key is available for the LLM and TTS paths.

2. Clone the repo

```powershell
git clone <your-repo-url>
cd call-comunitor
```

3. Create and activate a virtual environment

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
```

4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Configure `.env` from `.env.example`

```powershell
Copy-Item .env.example .env
```

Fill the values using the environment table above. At minimum, set `OPENAI_API_KEY_LLM`, `OPENAI_API_KEY_STT`, `OPENAI_API_KEY_TTS`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_SCHEMA`, `DB_TABLE`, and `EMBEDDING_COLUMN`.

6. Database preparation

Apply the manual schema SQL above, then run migrations selectively:

```powershell
psql -h $env:DB_HOST -p $env:DB_PORT -U $env:DB_USER -d $env:DB_NAME -f migrations\002_add_filter_indexes.sql
```

`migrations\001_add_interest_rate_min.sql` currently targets `loan_policies`, not `avinash.bank_offers`. Edit it first if you want to use it in the current schema:

```powershell
psql -h $env:DB_HOST -p $env:DB_PORT -U $env:DB_USER -d $env:DB_NAME -f migrations\001_add_interest_rate_min.sql
```

7. Load loan data

`seed.py` exists, but its default CSV path is `data/loan_offers.csv`, which is not present in this repository. Use the bundled sample explicitly:

```powershell
python seed.py --csv data\sample_loan_offers.csv --dry-run
python seed.py --csv data\sample_loan_offers.csv
```

If you need a clean reload:

```powershell
python seed.py --csv data\sample_loan_offers.csv --reset
```

8. Run the application with all CLI flag options

The application entry point `main.py` currently exposes no custom CLI flags. Run it as:

```powershell
python main.py
```

Current utility scripts with CLI flags are:

```powershell
python seed.py --csv data\sample_loan_offers.csv --dry-run
python seed.py --csv data\sample_loan_offers.csv --reset
python llm_health_check.py --env .env --model gpt-5-nano-2025-08-07 --query "Need a low interest personal loan"
```

Important note: `llm_health_check.py` is currently out of sync with the package layout and will need a code fix before it can run successfully.

9. Validate with test commands

```powershell
pytest test_db.py test_audio_pipeline.py test_frontend_voice_flow.py -q
pytest test_db_integration.py -q
```

The live integration test skips automatically if the configured database is unavailable.

10. Beginner quick start summary block

```powershell
# 1. create env and install deps
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. create .env and fill DB + OpenAI values
Copy-Item .env.example .env

# 3. create the DB table and indexes
# 4. seed sample data
python seed.py --csv data\sample_loan_offers.csv

# 5. run the app
python main.py

# 6. open the app
start http://127.0.0.1:5000/
```

### macOS / Linux

1. Prerequisites checklist

- Install Python `3.11` or newer.
- Install PostgreSQL with `pgvector`.
- Make sure `psql` is installed.
- Make sure the configured database host is reachable.
- Make sure an OpenAI API key is available.

2. Clone the repo

```bash
git clone <your-repo-url>
cd call-comunitor
```

3. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Configure `.env` from `.env.example`

```bash
cp .env.example .env
```

Use the same variable table shown above and fill in the real values.

6. Database preparation

Apply the manual schema SQL above, then run the aligned migration:

```bash
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -f migrations/002_add_filter_indexes.sql
```

Run `migrations/001_add_interest_rate_min.sql` only after adapting its table name if you are using the current default schema:

```bash
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -f migrations/001_add_interest_rate_min.sql
```

7. Load loan data

```bash
python seed.py --csv data/sample_loan_offers.csv --dry-run
python seed.py --csv data/sample_loan_offers.csv
python seed.py --csv data/sample_loan_offers.csv --reset
```

8. Run the application with all CLI flag options

The application still starts without custom CLI flags:

```bash
python main.py
```

Utility script flags currently available in the repo:

```bash
python seed.py --csv data/sample_loan_offers.csv --dry-run
python seed.py --csv data/sample_loan_offers.csv --reset
python llm_health_check.py --env .env --model gpt-5-nano-2025-08-07 --query "Need a low interest personal loan"
```

Again, `llm_health_check.py` currently needs a fix before it can be trusted.

9. Validate with test commands

```bash
pytest test_db.py test_audio_pipeline.py test_frontend_voice_flow.py -q
pytest test_db_integration.py -q
```

10. Beginner quick start summary block

```bash
# 1. create env and install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. create .env and fill DB + OpenAI values
cp .env.example .env

# 3. create the DB table and indexes
# 4. seed sample data
python seed.py --csv data/sample_loan_offers.csv

# 5. run the app
python main.py

# 6. open the app
xdg-open http://127.0.0.1:5000/ 2>/dev/null || open http://127.0.0.1:5000/
```

## 10. Error Handling and Edge Cases

### Request validation errors

- `chat()` returns `400` when `audio` is missing.
- `chat()` returns `400` when the uploaded file has zero bytes.
- `chat()` returns `400` when no transcript is produced after upload.
- `process_query()` returns `400` when the normalized query is empty.
- `text_chat()` does not validate JSON shape beyond reading `query`, so blank JSON bodies eventually fail inside `process_query()`.

### Retrieval edge cases

- If `db_enabled()` is `False`, the system behaves as a no-database deployment and returns `NO_DB_FALLBACK_RESPONSE`.
- If the DB pool cannot be created, `search_db_context()` returns `error` text instead of raising through the route handler.
- If the configured table lacks a bank column, loan type column, or embedding column, `search_db_context()` returns a structured error.
- `build_hybrid_filters()` applies bank, loan-type, amount, and optional hard CIBIL eligibility filters. Ranking still uses CIBIL proximity, but only within rows that already satisfy the user's score.
- If similarity filtering removes every row, `retrieve_hybrid_records()` keeps SQL candidates as a debugging fallback instead of returning nothing immediately.

### Query understanding edge cases

- `detect_query_type()` only classifies pure greetings as `greeting`; mixed greeting-plus-loan messages are treated as loan queries.
- `detect_bank_mentions()` depends on bank names present in the database, so bank recognition quality changes with actual table contents.
- `extract_requested_amount()` understands Indian amount units such as `lakh`, `lac`, `cr`, and `million`, but amounts not matching those patterns remain `None`.
- `extract_cibil_score()` only accepts three-digit scores in the `300` to `900` range.
- Multi-bank comparison phrasing is recognized through `detect_response_intent()`, but the response generator still depends on whatever the retrieval result set contains.

### Model and audio edge cases

- `get_llm_client()` fails fast if `OPENAI_API_KEY_LLM` is absent.
- `ask_openai_chat_completion()` raises when OpenAI returns an empty response.
- `process_query()` catches LLM exceptions and converts them into database-backed replies with `build_llm_fallback_reply()`.
- `speak()` raises on blank text, missing API key, or incompatible WAV chunk merges.
- `_wait_for_tts_result()` converts executor failures and timeouts into `audio.error` instead of aborting the whole request.
- Browser-side `SpeechRecognition` may fail while backend Whisper still succeeds, so live transcript failure does not always block the request.
- `initialize_db_connection_pool()` now warns when duplicate rows share the same embedding vector, but it does not block startup.

### Recommended fallback scenarios for each failure type

- For request validation failures, keep returning explicit `400` JSON errors because the client can recover immediately.
- For DB connectivity or schema failures, keep returning a stable fallback string through `get_database_unavailable_reply()` and surface `search.error` for QA.
- For LLM failures, keep the current database-backed fallback behavior and add structured server logging around model status and latency.
- For TTS failures, keep returning text replies with `audio.error`, and let the frontend show the textual answer without blocking the conversation.
- For embedding model failures, either disable embeddings explicitly with `ENABLE_EMBEDDINGS=false` and provide a deterministic non-vector retrieval mode, or make startup fail loudly instead of entering a partially degraded state.

## 11. Security Considerations

### Secrets management

- Secrets are currently loaded from `.env` by `load_env_file()` and `load_tts_env_file()`.
- `.env` is correctly ignored by `.gitignore`.
- `sample.py` contains hardcoded database credentials in plain text, which is a serious secret-management risk and should be removed or rewritten immediately.

### Input safety

- SQL values are parameterized through `psycopg`, which reduces direct SQL injection risk.
- Uploaded audio content is read entirely into memory, and there is no explicit file-size limit in the Flask route.
- Text is normalized with `clean_query()`, but there is no request rate limiting or abuse protection.

### Database safety

- Table and column identifiers are built with `psycopg.sql.Identifier`, which is safer than string concatenation.
- The app introspects schema metadata at runtime, which is convenient, but it also means a misconfigured table can change behavior at runtime.
- The current code performs read queries only during request flow, but `seed.py` can delete table contents when run with `--reset`.

### API safety

- The API has no authentication, authorization, or session boundary.
- There is no CSRF protection, rate limiting, or request signing.
- Unexpected uncaught exceptions do not use a custom JSON error envelope.

### Privacy

- User audio and user text may contain personal financial details.
- The final compact record set and the user query are sent to OpenAI through `ask_llm()` and `speak()`.
- Logs printed by retrieval and LLM helpers may expose sensitive values such as user query text, CIBIL score, and SQL filter details if deployed without log controls.

### Model safety

- `SYSTEM_PROMPT` explicitly instructs the model to use only `CLEANED_RECORDS`.
- `build_llm_user_message()` deliberately strips most raw database fields before the LLM call.
- `_log_hallucinated_banks()` attempts to detect bank names in the model reply that are not present in the selected DB records.
- Despite those controls, the model still has no formal output schema validation before the reply is returned to the user.

## 12. Future Enhancements

### Architecture improvements

- Split route orchestration in `process_query()` into smaller service-level use cases to reduce the current all-in-one request function.
- Add a proper migration framework and a base schema migration so database setup stops depending on manual SQL.
- Replace manual `.env` parsing with a typed settings layer and startup validation.
- Fix `llm_health_check.py` so it imports from `app.services.llm` and `app.config` instead of `main.py`.

### Product improvements

- Add a text entry box to the UI because `/api/text` already exists and is useful for QA and debugging.
- Surface `search.error`, `audio.error`, and timing details in an optional developer panel inside the frontend.
- Expose model, DB, and microphone status visibly instead of passing unused template variables into `index()`.

### Retrieval improvements

- Provide a non-vector fallback retrieval path using existing helpers such as `search_full_text_records()` and `search_like_records()` when embeddings are unavailable.
- Add configurable top-k thresholds and confidence rules rather than relying on the fixed `MIN_EMBEDDING_SIMILARITY`.
- Expand structured amount, policy, and comparison handling so policy queries can prioritize policy-rich records explicitly.
- Decide whether unused helpers like `fetch_exact_match()` and `fetch_embedding_match()` should be activated or removed.

### Platform improvements

- Add authentication, rate limiting, and structured error middleware.
- Add CI to run `pytest` automatically.
- Move utility scripts, logs, and docs out of the repository root.
- Add containerized local development for repeatable PostgreSQL and app startup.

### Database improvements

- Normalize the migration naming and table naming mismatch between `loan_policies` and `avinash.bank_offers`.
- Add explicit schema support for optional fields already read by the app, such as `processing_fee`, tenure fields, and contact fields.
- Add constraints or validation rules for numeric ranges such as CIBIL score, amount ranges, and interest bounds.
- Add an index or materialized search strategy for full-text fallback if hybrid retrieval becomes optional.

## Final Notes for a Fresher Developer

### What files to read first

- Start with `main.py` and `app/__init__.py` to see how the application boots.
- Then read `app/routes/api.py` because `process_query()` shows the real request lifecycle.
- Next read `app/services/intent.py`, `app/services/retrieval.py`, and `app/services/llm.py` in that order.
- Read `tts.py` and `app/services/audio.py` after that to understand the voice path.
- Use `test_db.py` and `test_audio_pipeline.py` as executable examples of expected behavior.

### What to test first

- Test `POST /api/text` first because it removes microphone and Whisper variables from the debugging loop.
- Then test `POST /api/chat` with a short spoken query and a manual `draft_transcript`.
- Run `pytest test_db.py test_audio_pipeline.py test_frontend_voice_flow.py -q` before touching retrieval logic.
- Use `seed.py --dry-run` before inserting sample data into a real database.

### Common debugging tips referencing actual response fields

- Check `transcript_source` to confirm whether the reply used `text`, `browser-live`, or `whisper`.
- Check `normalized_query` to see exactly what `clean_query()` produced.
- Check `search.error` for database or retrieval problems.
- Check `search.llm_error` when the API returned a database-backed fallback reply.
- Check `search.debug.filters_applied` and `search.debug.sql_query_used` when retrieval seems wrong.
- Check `search.matches` and `search.using_db_data` to confirm whether the reply actually came from DB-backed context.
- Check `audio.error` and `audio.debug.has_api_key` when text works but speech playback fails.
- Check `timings.stt_ms`, `timings.db_ms`, `timings.llm_ms`, and `timings.tts_ms` to identify the slow stage.

The philosophy of this system is simple and worth preserving: the database stays the source of truth, the language model is used only to phrase a small trusted result set, and every major dependency has a fallback path so the user still gets an answer even when one layer fails. That makes the system easier to reason about, easier to test, and safer than a design where the model invents answers from scratch.
