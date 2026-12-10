# Final Acceptance Report

## Status

The classification rehearsal passed. The live reply-generation rehearsal did not complete successfully: it exhausted validation retries for language and refund/course-switch requirements. The final submission reused the previously validated candidate replies; it did not use unvalidated live replies.

## Offline verification

- Complete offline suite: 57 tests passed.
- Candidate and canonical CSV: 200 rows, 200 unique IDs, 10 populated replies, 190 blank replies.
- Maximum reply length: 44 words.
- No formula-injection violations.
- No invalid intents.

## Classification acceptance

- Gemini 3.5 Flash-Lite classified all 200 messages in 19 successful batches.
- 19/19 batches succeeded on the first attempt during the isolated rehearsal.
- Rehearsal usage: 14,118 prompt tokens, 5,906 output tokens, 20,024 total tokens.
- Rehearsal result matched the approved classification output with zero differing IDs.
- Checkpoint recovery reused all 200 preexisting records and made zero additional API calls.

## Reply-generation acceptance

- The 10 candidate replies in `outputs/candidate/draft_replies.csv` passed the current local validator.
- The live reply rehearsal exhausted validation retries on multiple attempts. It failed on language matching and refund/course-switch policy wording.
- No live-generated reply batch was accepted into the final CSV.
- The final output reused only candidate replies already validated against the source message and policy.

## Files

- Canonical submission: `submission/final_output.csv`
- Cost report: `submission/cost_report.json`
- Candidate provenance: `outputs/candidate/`
- Runtime prompts: `prompts/classification_prompt.txt` and `prompts/reply_generation_prompt.txt`
- Engineering history: `docs/engineering_notes.md`

## Cost methodology

The paid-tier equivalent is estimated from successful recorded classification usage and a 50-reply-per-1,000-message assumption. It is not an exact historical bill. Free-tier actual expenditure is not claimed beyond the report's $0.00 billed-cost field.

## Google Sheets

Google Sheets import remains available using `submission/final_output.csv`. No spreadsheet was created or published by this repository audit.

## Remaining limitations

- Fresh live reply generation did not pass acceptance retries.
- No human-reviewed ground-truth accuracy set exists.
- Historical incomplete-run token usage is not fully recorded.
- The Google Sheets file should be imported manually or by an authorised integration.
