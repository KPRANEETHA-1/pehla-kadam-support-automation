# Pehla Kadam Support Inbox Automation

This project classifies 200 WhatsApp-style student support messages and drafts replies for 10 representative messages. It uses Python for data loading, batching, validation, retries, checkpoints and exports, and Gemini for language understanding and structured generation.

## Architecture

```text
support_messages_200.csv + reply_policy.txt
                    |
                    v
               Data Loader
                    |
                    v
            Python Orchestrator
                    |
                    v
             Gemini API
                    |
                    v
        Structured JSON + Validation
                    |
                    v
         Checkpoint / Retry Handling
                    |
                    v
       10 Policy-Based Draft Replies
                    |
                    v
      CSV Export + Cost Report
```

## Technology

- Python
- Official `google-genai` SDK
- Pydantic structured output schemas
- `python-dotenv`
- `pytest`

## Setup

Create an isolated environment and install dependencies:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set:

```text
GEMINI_API_KEY=your_new_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`. The previously exposed key must be revoked and replaced before use.

## Commands

Run classification offline tests:

```text
python -m pytest tests/test_validator.py tests/test_reply_validator.py -q
```

Run the complete offline suite:

```text
python -m pytest -q
```

Classification workflow:

```text
python src/main.py --full --batch-id full-batch
```

Generate 10 replies:

```text
python src/reply_generator.py
```

Create the final submission offline:

```text
python src/finalize_submission.py --output-csv submission/final_output.csv --cost-report submission/cost_report.json
```

The finalization command does not call Gemini or reprocess messages.

## Runtime prompts

- `prompts/classification_prompt.txt`: classification labels, primary-problem rules and JSON instructions.
- `prompts/reply_generation_prompt.txt`: reply policy, language, word-count and JSON instructions.

## Outputs

- `submission/final_output.csv`: canonical 200-row Google Sheets-compatible CSV with exactly `message_id`, `intent`, `draft_reply`.
- `submission/cost_report.json`: token usage, pricing assumptions and per-1,000-message estimate.
- `outputs/`: preserved historical/intermediate artifacts, excluded from Git by default.
- `logs/`: local runtime logs, excluded from Git.

## Google Sheets

Import `submission/final_output.csv` using Google Sheets **File > Import > Upload**. The sheet is not created automatically by this repository. Use Viewer sharing unless edit access is explicitly authorised.

## Cost methodology

The estimate extrapolates 14,090 input and 5,227 output tokens from a successful 184-record full run. Reply usage is scaled from 10 replies to 50 replies per 1,000 messages. At published Gemini 3.5 Flash-Lite Standard rates of $0.30 input and $2.50 output per 1M tokens, the estimate is approximately $0.106749347826 per 1,000 messages. This is not an exact historical bill; free-tier usage and unrecorded partial-run usage are separate limitations.

## Known limitations

- No human-reviewed ground-truth set exists, so accuracy is not claimed.
- Ambiguous payment/access cases use documented engineering precedence, not a policy rule.
- The historical partial run has unrecorded successful-batch token usage.
- Automated reply validation does not replace human review of tone or nuanced facts.

## AI assistance disclosure

The project was developed with VS Code, GitHub Copilot and Antigravity assistance. Gemini is the runtime LLM used for classification and draft reply generation.
