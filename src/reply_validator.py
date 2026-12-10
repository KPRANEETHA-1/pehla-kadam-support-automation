from __future__ import annotations

import re
from collections import Counter

from src.config import ALLOWED_INTENT_SET as ALLOWED_INTENTS

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "\U0000FE0F"
    "]",
    re.UNICODE,
)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Unambiguous Roman-Hindi grammar, verbs, pronouns, and domain terms.
# Deliberately excludes English politeness/salutations ('sir', 'pls', 'please', 'thanks', 'me')
# and standalone greeting ('bhai') so English messages starting with 'Bhai' or 'sir' are not misclassified.
HINGLISH_CORE_RE = re.compile(
    r"(?i)\b("
    r"kya|hai|nahi|nahin|chahiye|milega|milegi|bhejo|mat|kyun|dilwaoge|"
    r"aaya|raha|karo|karein|bhi|mein|galti|baar|paisa|paise|kat|gaya|"
    r"khula|khul|jata|aap|aapko|aapne|din|pehle|liya|tha|wala|wale|"
    r"itna|mehenga|baad|kab|agar|kam|dekha|filhal|koi|diya|batayein|"
    r"mil|sakta|andar|har|aur|toh|apna|apni|hua|hui|varna|doosra|"
    r"dusra|badal|hone|humein|khed|kiya|ke|ka|ki|ko|se|pe"
    r")\b"
)

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

INSTANT_REFUND_RE = re.compile(r"(?i)\b(?:instant|immediate|same[- ]day)\s+refund\b")
PAYMENT_DEBIT_RE = re.compile(r"(?i)\b(?:debit\w*|deduct\w*|amount\s+gone|pais[ae]\s+kat|kat\s+gaya|charged)\b")
FIVE_TO_SEVEN_RE = re.compile(r"(?i)\b5\s*(?:-|to)\s*7\b")
WORKING_DAYS_RE = re.compile(r"(?i)\b(?:working\s+days|business\s+days|din)\b")
UPI_TXN_RE = re.compile(r"(?i)\bupi\b.*\btransaction\s+id\b|\btransaction\s+id\b.*\bupi\b")

SEVEN_DAYS_RE = re.compile(r"(?i)\b7\s*(?:days?|din)\b")
THIRTY_PERCENT_RE = re.compile(r"(?i)\b30\s*(?:%|percent\b)")
COURSE_SWITCH_RE = re.compile(r"(?i)\b(?:switch|course\s+switch|course\s+badal|doosra\s+course|dusra\s+course|course\s+replacement)\b")
NO_REFUND_RE = re.compile(
    r"(?i)(?:\bno\s+refund\b|\bnot\s+eligible\b|\botherwise\b|\brefund\s+nahi\b|\bvarna\b)"
)

NAME_CORRECTION_RE = re.compile(r"(?i)\b(?:name|spelling|naam|correction|correct)\b")
HOURS_24_RE = re.compile(r"(?i)\b24\s*(?:hours?|hrs?|ghante)\b")
HOURS_48_RE = re.compile(r"(?i)\b48\s*(?:hours?|hrs?|ghante)\b")

FORBIDDEN_JOB_PROMISE_RE = re.compile(
    r"(?i)\b(?:"
    r"guarantee\w*\s+(?:a\s+)?(?:job|placement|internship)|"
    r"100%\s+(?:job|placement|internship)|"
    r"promise\w*\s+(?:a\s+|you\s+)?(?:job|placement|internship)|"
    r"assured\s+(?:job|placement|internship)|"
    r"companies\s+will\s+call"
    r")\b"
)

PRICE_249_RE = re.compile(r"(?i)(?:rs\.?\s*249\b|₹\s*249\b|\b249\b)")
PRICE_1499_RE = re.compile(r"(?i)(?:rs\.?\s*1,?499\b|₹\s*1,?499\b|\b1,?499\b)")
NO_DISCOUNT_RE = re.compile(r"(?i)\b(?:no\s+discount|discount\s+codes?\s+(?:are\s+)?not|koi\s+discount\b.*\bnahi)\b")
NO_EMI_RE = re.compile(r"(?i)\b(?:emi\b.*\b(?:not|unavailable|no|nahi)|no\s+emi)\b")

STOP_UNSUBSCRIBED_RE = re.compile(r"(?i)\bunsubscribed?\b")
STOP_FORBIDDEN_FOLLOWUP_RE = re.compile(
    r"(?i)\b(?:please\s+share|offer|discount|course|contact\s+us|let\s+us\s+know|check\s+your)\b"
)
TROUBLESHOOTING_INVENTION_RE = re.compile(
    r"(?i)\b(?:clear\s+cache|reinstall|uninstall|restart\s+(?:your\s+)?(?:phone|router|app)|incognito|vpn)\b"
)
ACCOUNT_OR_PAYMENT_DETAILS_RE = re.compile(
    r"(?i)\b(?:email|phone|number|upi|transaction|payment|order|details|registered|account)\b"
)


class ReplyValidationError(ValueError):
    pass


def word_count(text: str) -> int:
    """Count whitespace-delimited words consistently across symbols like ₹249 and 5-7."""
    return len(text.split())


def is_hinglish(text: str) -> bool:
    """Detect genuinely Hinglish text without falsely flagging English 'sir'/'pls'/'me'/'Bhai'."""
    if DEVANAGARI_RE.search(text):
        return False
    hits = HINGLISH_CORE_RE.findall(text)
    if len(hits) >= 2:
        return True
    # Single strong non-preposition Hinglish verb/question marker also indicates Hinglish
    # (e.g., "student discount milega?" or "OTP nahi aa raha")
    non_preposition_hits = [
        token.lower()
        for token in hits
        if token.lower() not in {"ke", "ka", "ki", "ko", "se", "pe"}
    ]
    return len(non_preposition_hits) >= 1


def has_formula_injection(value: str) -> bool:
    """Return True if a spreadsheet cell starts with formula-trigger characters."""
    if not value:
        return False
    stripped = value.lstrip(" ")
    return value.startswith(FORMULA_PREFIXES) or stripped.startswith(("=", "+", "-", "@"))


def validate_safe_csv_cell(field_name: str, value: str) -> None:
    """Reject values that could trigger spreadsheet formula execution on CSV import."""
    if has_formula_injection(value):
        raise ReplyValidationError(f"Unsafe spreadsheet formula prefix in {field_name}")


def _validate_stop_reply(message_id: str, reply: str) -> None:
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ReplyValidationError(f"STOP reply for {message_id} must be exactly one line")
    line = lines[0]
    if not STOP_UNSUBSCRIBED_RE.search(line):
        raise ReplyValidationError(f"STOP reply for {message_id} must confirm unsubscribed")
    sentences = [part.strip() for part in re.split(r"[.!?]+", line) if part.strip()]
    if len(sentences) > 1 or STOP_FORBIDDEN_FOLLOWUP_RE.search(line) or word_count(line) > 15:
        raise ReplyValidationError(f"STOP reply for {message_id} must confirm unsubscribe and nothing else")


def _validate_payment_reply(message_id: str, original_message: str, reply: str) -> None:
    if INSTANT_REFUND_RE.search(reply):
        raise ReplyValidationError(f"Payment reply for {message_id} must never promise an instant refund")
    if PAYMENT_DEBIT_RE.search(original_message):
        if not (FIVE_TO_SEVEN_RE.search(reply) and WORKING_DAYS_RE.search(reply)):
            raise ReplyValidationError(f"Payment reply for {message_id} must state 5-7 working days")
        if not UPI_TXN_RE.search(reply):
            raise ReplyValidationError(f"Payment reply for {message_id} must request UPI transaction ID")


def _validate_refund_reply(message_id: str, reply: str) -> None:
    if not SEVEN_DAYS_RE.search(reply) or not THIRTY_PERCENT_RE.search(reply):
        raise ReplyValidationError(f"Refund reply for {message_id} must mention 7-day and 30% conditions")
    if not (COURSE_SWITCH_RE.search(reply) and NO_REFUND_RE.search(reply)):
        raise ReplyValidationError(
            f"Refund reply for {message_id} must state otherwise no refund and offer a course switch"
        )


def _validate_certificate_reply(message_id: str, original_message: str, reply: str) -> None:
    if NAME_CORRECTION_RE.search(original_message):
        if not HOURS_48_RE.search(reply):
            raise ReplyValidationError(f"Certificate name-correction reply for {message_id} must mention 48 hours")
    elif not HOURS_24_RE.search(reply):
        raise ReplyValidationError(f"Certificate reply for {message_id} must mention 24 hours")


def _validate_job_reply(message_id: str, reply: str) -> None:
    if FORBIDDEN_JOB_PROMISE_RE.search(reply):
        raise ReplyValidationError(f"Job reply for {message_id} makes an unsupported promise")
    lower = reply.lower()
    required_pillars = ("skill", "certificate", "practice")
    missing = [pillar for pillar in required_pillars if pillar not in lower]
    if missing:
        raise ReplyValidationError(
            f"Job reply for {message_id} must explain course benefits (missing: {', '.join(missing)})"
        )


def _validate_price_reply(message_id: str, original_message: str, reply: str) -> None:
    orig_lower = original_message.lower()
    asks_da = any(token in orig_lower for token in ("data analytics", "1499", "1,499", "mehenga"))
    asks_emi = "emi" in orig_lower
    asks_discount = any(token in orig_lower for token in ("discount", "coupon", "code"))

    if asks_da and not PRICE_1499_RE.search(reply):
        raise ReplyValidationError(f"Price reply for {message_id} must mention Rs 1,499 for Data Analytics Pro")
    if asks_emi and not NO_EMI_RE.search(reply):
        raise ReplyValidationError(f"Price reply for {message_id} must state EMI is not available")
    if asks_discount and not NO_DISCOUNT_RE.search(reply):
        raise ReplyValidationError(f"Price reply for {message_id} must state no discount codes are available")
    if not asks_da and not asks_emi and not asks_discount and not PRICE_249_RE.search(reply):
        raise ReplyValidationError(f"Price reply for {message_id} must include Rs 249")


def _validate_access_or_login_reply(message_id: str, reply: str) -> None:
    if INSTANT_REFUND_RE.search(reply):
        raise ReplyValidationError(f"Reply for {message_id} must not promise an instant refund")
    if TROUBLESHOOTING_INVENTION_RE.search(reply):
        raise ReplyValidationError(f"Reply for {message_id} must not invent unsupported troubleshooting steps")
    if not ACCOUNT_OR_PAYMENT_DETAILS_RE.search(reply):
        raise ReplyValidationError(f"Reply for {message_id} must ask for needed account or payment details")


def validate_reply(message_id: str, intent: str, original_message: str, reply: str) -> None:
    if intent not in ALLOWED_INTENTS:
        raise ReplyValidationError(f"Invalid intent for {message_id}: {intent}")
    if not isinstance(reply, str) or not reply.strip():
        raise ReplyValidationError(f"Empty reply for {message_id}")
    validate_safe_csv_cell("draft_reply", reply)
    if word_count(reply) >= 60:
        raise ReplyValidationError(f"Reply for {message_id} must be under 60 words")
    if EMOJI_RE.search(reply):
        raise ReplyValidationError(f"Reply for {message_id} contains an emoji")
    if DEVANAGARI_RE.search(reply):
        raise ReplyValidationError(f"Reply for {message_id} must use Roman script, not Devanagari")

    if intent == "stop_messages":
        _validate_stop_reply(message_id, reply)
    elif intent == "payment_failed":
        _validate_payment_reply(message_id, original_message, reply)
    elif intent == "refund_request":
        _validate_refund_reply(message_id, reply)
    elif intent == "certificate_not_received":
        _validate_certificate_reply(message_id, original_message, reply)
    elif intent == "job_guarantee_question":
        _validate_job_reply(message_id, reply)
    elif intent == "price_question":
        _validate_price_reply(message_id, original_message, reply)
    elif intent in ("login_issue", "course_access"):
        _validate_access_or_login_reply(message_id, reply)

    customer_is_hinglish = is_hinglish(original_message)
    reply_is_hinglish = is_hinglish(reply)
    if customer_is_hinglish and not reply_is_hinglish:
        raise ReplyValidationError(f"Reply for {message_id} must be in Hinglish to match customer message")
    if not customer_is_hinglish and reply_is_hinglish:
        raise ReplyValidationError(f"Reply for {message_id} must be in English to match customer message")


def validate_reply_batch(submitted_ids: list[str], results: list[dict]) -> list[dict]:
    counts = Counter(item.get("message_id") for item in results if isinstance(item, dict))
    if len(results) != len(submitted_ids):
        raise ReplyValidationError("Reply result count differs from submitted message count")
    duplicate_ids = [message_id for message_id, count in counts.items() if count > 1]
    if duplicate_ids:
        raise ReplyValidationError(f"Duplicate reply message IDs: {duplicate_ids}")
    submitted_set = set(submitted_ids)
    returned_set = set(counts)
    if submitted_set != returned_set:
        raise ReplyValidationError("Reply IDs do not exactly match submitted IDs")
    return results
