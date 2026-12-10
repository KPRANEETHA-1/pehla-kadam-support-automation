# Pehla Kadam – Support Inbox Automation

A Python CLI system that classifies 200 WhatsApp-style student support messages into eight intents and generates draft replies for 10 representative messages using Gemini 3.5 Flash-Lite.

## Objective

Pehla Kadam needs consistent support triage and policy-based draft replies. This project demonstrates structured LLM classification, deterministic Python validation, checkpoint recovery, reply validation and Google Sheets-compatible export.

## Main features

- Loads 200 messages from `data/support_messages_200.csv`.
- Assigns exactly one permitted intent per message.
- Uses structured Gemini JSON responses plus independent Python validation.
- Processes batches of 10 with bounded retries and resumable checkpoints.
- Generates 10 policy-compliant draft replies only.
- Exports `submission/final_output.csv` with exactly `message_id`, `intent`, and `draft_reply`.
- Records API usage and estimates paid-tier processing cost.

## Architecture

```mermaid
flowchart LR
    A[Input CSV + Reply Policy] --> B[Python Data Loader]
    B --> C[Batch Creator]
    C --> D[Gemini 3.5 Flash-Lite]
    D --> E[Structured JSON]
    E --> F[Python Validation]
    F --> G[Checkpoint and Retry Handling]
    G --> H[Reply Generator]
    H --> I[Reply Policy Validator]
    I --> J[CSV Export and Cost Report]
```

## Technology stack

- Python
- Google Gen AI Python SDK (`google-genai`)
- Pydantic structured schemas
- `python-dotenv`
- `pytest`

## Classification workflow

The classifier reads the original CSV, excludes already checkpointed pilot IDs during full runs, creates 10-message batches and sends the messages with the runtime classification prompt. Python validates batch IDs, exact ID coverage, duplicate/missing IDs, allowed intents and JSON structure. Valid batches are checkpointed before final CSV construction.

## Reply-generation workflow

Reply generation receives the 10 selected message IDs, their original text and existing intents. It uses the separate reply prompt and policy text, then validates word count, language, STOP formatting, prohibited promises, refund conditions, certificate timing, price restrictions, emojis and spreadsheet formula prefixes.

## Intent categories

- `payment_failed`
- `refund_request`
- `certificate_not_received`
- `login_issue`
- `course_access`
- `price_question`
- `job_guarantee_question`
- `stop_messages`

## Project structure

```text
data/                 Original CSV and reply policy
prompts/              Two runtime Gemini prompts
src/                  CLI, classification, reply, validation and cost modules
tests/                Offline unit and integration tests
outputs/candidate/    Preserved candidate/provenance artifacts
submission/           Canonical final CSV and cost report
docs/                 Engineering and acceptance documentation
```

## Setup on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `.env` values locally:

```text
GEMINI_API_KEY=your_new_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`. The previously exposed key must be revoked and replaced.

## Working commands

Run all offline tests:

```powershell
python -m pytest -q
```

Run a pilot batch:

```powershell
python src/main.py --pilot
```

Run resumable full classification:

```powershell
python src/main.py --full --batch-id full-batch
```

Generate the 10 selected reply drafts:

```powershell
python src/reply_generator.py
```

Build the final submission offline:

```powershell
python src/finalize_submission.py --output-csv submission/final_output.csv --cost-report submission/cost_report.json
```

Finalization does not call Gemini or reprocess messages.

## Runtime prompts

- `prompts/classification_prompt.txt`: classification rules and structured JSON instructions.
- `prompts/reply_generation_prompt.txt`: policy and reply-format instructions.

## Final output

`submission/final_output.csv` contains exactly:

```csv
message_id,intent,draft_reply
M001,price_question,Polite draft reply or blank
```

The submission has 200 rows, 200 unique IDs, 10 populated drafts and 190 blank draft cells.

## Google Sheets

The Google Sheet is available here:

https://docs.google.com/spreadsheets/d/1KB9RW4Dv5hX73_BI5vgbw-i_j7kp1Xx2E5dx2966vIg/edit

A manual alternative is **Google Sheets > File > Import > Upload** using `submission/final_output.csv`.

## Cost methodology

The candidate cost report extrapolates the recorded successful full-run classification usage and assumes 50 reply generations per 1,000 messages. Gemini 3.5 Flash-Lite published Standard rates are $0.30 input and $2.50 output per 1M tokens. The estimate is approximately $0.106749347826 per 1,000 messages.

This is a paid-tier estimate, not an exact historical bill. Free-tier calls may have incurred no paid charge, and incomplete partial-run usage is not invented.

## Limitations

- Classification accuracy has no human-reviewed ground-truth comparison.
- Automated reply validation does not replace final human tone review.
- Live reply rehearsal exhausted validation retries in some attempts; the final submission reused previously validated candidate drafts.
- This is a Python CLI application, not a deployed service or n8n workflow.

## AI assistance disclosure

The project used VS Code, GitHub Copilot and Antigravity assistance. Gemini is the runtime LLM for classification and reply generation.
