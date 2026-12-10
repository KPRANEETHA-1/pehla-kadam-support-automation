# Engineering Notes

## Project summary

Pehla Kadam is a Python and Gemini workflow that classifies 200 support messages into eight intents, generates 10 policy-based draft replies, and exports a two-stage result plus a final Google Sheets-compatible CSV.

## Significant engineering history

| Stage                    | Problem encountered                                                           | Root cause                                                                                     | Fix implemented                                                                                                                                                  | Verification                                                                                             |
| ------------------------ | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Environment              | Python imports appeared unresolved in Pylance                                 | Pylance used a different interpreter from the terminal                                         | Selected and configured the installed Python/Anaconda interpreter and aligned dependencies                                                                       | Pylance resolved `google`, `pydantic`, `dotenv`, and `pytest` with no unresolved-import diagnostics      |
| Initial implementation   | Valid CSV headers were reported as mismatched                                 | Header validation compared a tuple to a list                                                   | Normalized the comparison to tuple-to-tuple                                                                                                                      | Data-loader tests passed                                                                                 |
| Full classification      | A 15-RPM Free Tier limit caused 429 responses                                 | Batch requests exceeded the minute quota                                                       | Added server-delay-aware retries, backoff, and request pacing; checkpoints preserve completed batches                                                            | Successful rerun completed all remaining batches, with only the final 4-message batch as the final batch |
| Duplicate processing     | A rerun could repeat successful batches                                       | The first implementation had no persistent checkpoint state                                    | Added resumable checkpoint handling and pilot-ID reuse in the hardened workflow                                                                                  | Offline workflow tests verify that completed IDs are not resent                                          |
| API usage                | Historical partial-run token usage was incomplete                             | Successful batch metadata was not persisted consistently by the first implementation           | Added append-only API usage logging and a report audit; partial historical usage remains explicitly unknown                                                      | Usage report distinguishes recorded successful usage, failed attempts, and unrecorded usage              |
| Model availability       | The configured 2.5 Flash model returned 404 for the account                   | Model availability differs between accounts and regions                                        | Made the model configurable and switched runtime use to `gemini-3.5-flash-lite`                                                                                  | API pilot and full run completed on the supported model                                                  |
| Payment/access ambiguity | M010, M137, and M152-type messages could be classified inconsistently         | Deduction and course-access symptoms overlapped                                                | Added an engineering precedence: explicit failure/pending → `payment_failed`; unavailable purchased content → `course_access` unless failure/pending is explicit | M010, M061, and M137 preserved corrections and full CSV validation passed                                |
| Reply policy             | Debited-payment replies could assume automatic reversal incorrectly           | The validator and prompt did not consistently distinguish pending from failed/debited payments | Added conditional reversal wording and intent/source-specific policy checks                                                                                      | Manual reply checks and automated tests passed                                                           |
| Reply wording            | M061 reply was initially Hinglish although the source was English             | Language matching was not explicitly checked against source language                           | Manually corrected M061 to English and added language-oriented tests                                                                                             | Final reply validation passed                                                                            |
| Security                 | A real API key was present in a local `.env` file                             | The key was exposed during local setup                                                         | Removed local `.env`; updated `.env.example` to placeholders; `.gitignore` excludes `.env`                                                                       | Repository secret scan excludes credentials and no key values are printed                                |
| Repository cleanup       | Intermediate prompts, logs, cache files, and repeated docs could be submitted | Development stages accumulated unnecessary artifacts                                           | Kept only classification/reply runtime prompts, two main docs, source, tests, inputs, and submission artifacts                                                   | Git inventory and offline tests verify the cleaned repository                                            |

## Important decisions

- Python is the rerunnable workflow; Gemini is used only for classification and reply understanding.
- Classification output is constrained by Pydantic schema and independently validated in Python.
- IDs are validated exactly: no missing, duplicate, unknown, or extra result IDs.
- Original CSV order is preserved in Python rather than trusting model order.
- Retries are bounded and distinct permanent, transient, rate-limit, empty-response, and validation failures are handled separately.
- Pilot classifications are reused for full runs when present and not silently overwritten.
- Reply generation is limited to 10 selected messages and does not modify classifications.
- Manual refinements are recorded separately from LLM-generated text.

## Current limitations

- Classification accuracy is not measured against a human-reviewed ground-truth dataset.
- The historical partial full attempt has unknown successful-batch token usage.
- Free-tier versus paid-tier billing is documented separately; no exact historical bill is claimed.
- Ambiguous text can require policy-aligned judgment and future human review.
- `submission/final_output.csv` is ready for Google Sheets import; direct spreadsheet creation requires authenticated access.

## Reproduction

Set a valid API key in a local `.env` file, install dependencies, run pilot/full workflows or only offline tests, then finalize submission without API calls.

## Acceptance rehearsal

- The 200-message classification rehearsal succeeded across 19 batches and matched the approved classification output with zero differences.
- Checkpoint recovery reused all 200 records and made zero additional classification API calls.
- Live reply rehearsal exhausted validation retries on language and refund/course-switch requirements.
- The final submission reused the 10 candidate replies that passed local policy and language validation; no failed live reply output was included.
