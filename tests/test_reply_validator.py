import pytest

from src.reply_validator import (
    ReplyValidationError,
    is_hinglish,
    validate_reply,
    validate_reply_batch,
    validate_safe_csv_cell,
    word_count,
)


def test_word_count_handles_symbols_and_hyphens():
    assert word_count("Polite short reply") == 3
    assert word_count("Course price is ₹249 for 5-7 days.") == 7


def test_hinglish_detection_avoids_english_false_positives():
    assert not is_hinglish("my certificate pdf never came after the final test pls")
    assert not is_hinglish("sir cannot login, says user not found")
    assert not is_hinglish("Hello sir, module 3 locked even after payment? thanks")
    assert not is_hinglish("Please help. unsubscribe me pls")
    assert not is_hinglish("Bhai I paid 249 but it shows payment pending !!")

    assert is_hinglish("Pls reply price kya hai spoken english ka")
    assert is_hinglish("Urgent!! student discount milega?")
    assert is_hinglish("Hi, UPI se pay kiya, amount deducted, access nahi mila !!")


def test_stop_reply_validation():
    validate_reply("M004", "stop_messages", "Please stop sending messages", "You are unsubscribed.")


def test_stop_reply_rejects_extra_line_and_extra_sentence():
    with pytest.raises(ReplyValidationError, match="exactly one line"):
        validate_reply("M004", "stop_messages", "Please stop", "You are unsubscribed.\nThank you.")
    with pytest.raises(ReplyValidationError, match="nothing else"):
        validate_reply("M004", "stop_messages", "STOP", "You are unsubscribed. Check our discount offer!")


def test_payment_reply_policy():
    validate_reply(
        "M018",
        "payment_failed",
        "payment failed but money debited",
        "The payment debit should auto-reverse in 5-7 working days. Please share the UPI transaction ID.",
    )


def test_payment_reply_requires_policy_terms_and_forbids_instant_refund():
    with pytest.raises(ReplyValidationError, match="5-7 working days"):
        validate_reply("M018", "payment_failed", "money debited", "Please wait for the debit to reverse.")
    with pytest.raises(ReplyValidationError, match="instant refund"):
        validate_reply(
            "M018",
            "payment_failed",
            "money debited",
            "We will give an instant refund in 5-7 working days; share your UPI transaction ID.",
        )


def test_refund_reply_policy_requires_switch_and_exact_numbers():
    validate_reply(
        "M012",
        "refund_request",
        "refund process",
        "A full refund is available within 7 days if under 30% of the course is watched; otherwise no refund, and we offer a course switch. Please share your watched percentage.",
    )
    with pytest.raises(ReplyValidationError, match="7-day and 30%"):
        validate_reply(
            "M012",
            "refund_request",
            "refund process",
            "No refund after 70 days or 300 views; we offer a course switch.",
        )
    with pytest.raises(ReplyValidationError, match="course switch"):
        validate_reply(
            "M012",
            "refund_request",
            "Bhai refund process kya hai?",
            "Aapko purchase ke 7 din ke andar full refund mil sakta hai, agar aapne course 30% se kam dekha ho.",
        )


def test_certificate_reply_policy_and_name_correction_48h():
    validate_reply(
        "M013",
        "certificate_not_received",
        "certificate not received",
        "Certificates are issued within 24 hours after passing the final test. Please confirm whether 24 hours have passed.",
    )
    with pytest.raises(ReplyValidationError, match="24 hours"):
        validate_reply(
            "M013",
            "certificate_not_received",
            "certificate not received",
            "Course fee is Rs 249 and we are checking your certificate.",
        )
    validate_reply(
        "M999",
        "certificate_not_received",
        "Please fix spelling mistake in my certificate name",
        "Certificate name corrections take 48 hours. Please share your registered email ID and correct name.",
    )
    with pytest.raises(ReplyValidationError, match="48 hours"):
        validate_reply(
            "M999",
            "certificate_not_received",
            "certificate name correction needed",
            "Certificates are issued within 24 hours.",
        )


def test_price_reply_contextual_checks():
    validate_reply(
        "M021",
        "price_question",
        "sir Data Analytics course itna mehenga kyun hai?",
        "Data Analytics Pro ka price Rs 1,499 hai (baaki courses Rs 249 ke hain). Filhal koi discount codes ya EMI available nahi hai.",
    )
    validate_reply(
        "M021",
        "price_question",
        "Why is the Data Analytics course priced like this?",
        "Data Analytics Pro costs Rs 1,499 (other courses are Rs 249). No discount codes or EMI are available right now.",
    )
    with pytest.raises(ReplyValidationError, match="1,499"):
        validate_reply(
            "M021",
            "price_question",
            "Data Analytics course price?",
            "Courses start at Rs 249.",
        )
    with pytest.raises(ReplyValidationError, match="EMI"):
        validate_reply(
            "M024",
            "price_question",
            "EMI option available on 1499 course?",
            "Data Analytics Pro costs Rs 1,499.",
        )
    with pytest.raises(ReplyValidationError, match="discount"):
        validate_reply(
            "M020",
            "price_question",
            "is there any discount code",
            "Each course is Rs 249.",
        )


def test_emoji_and_formula_injection_are_rejected():
    for bad_emoji in ("🙂", "🙏", "✅"):
        with pytest.raises(ReplyValidationError, match="emoji"):
            validate_reply("M001", "price_question", "price kya hai", f"Har course ka price Rs 249 hai {bad_emoji}")

    for dangerous in ("=CMD()", "+SUM(A1:A2)", "-1+1", "@IMPORT"):
        with pytest.raises(ReplyValidationError, match="formula"):
            validate_safe_csv_cell("draft_reply", dangerous)
        with pytest.raises(ReplyValidationError, match="formula"):
            validate_reply("M004", "stop_messages", "STOP", f"{dangerous} unsubscribed.")


def test_reply_batch_exact_ids():
    results = [
        {"message_id": "M001", "draft_reply": "The course is Rs 249 per course."},
        {"message_id": "M002", "draft_reply": "The course teaches skills, provides a certificate, and offers practice."},
    ]
    assert validate_reply_batch(["M001", "M002"], results) == results


def test_reply_batch_missing_id():
    with pytest.raises(ReplyValidationError, match="result count"):
        validate_reply_batch(["M001", "M002"], [{"message_id": "M001", "draft_reply": "Test"}])


def test_manual_m002_includes_skills_practice_certificate_without_promise():
    reply = "We do not promise employment, jobs, placements, or internships. Our courses help you build practical skills, provide practice opportunities, and award a certificate upon completion."
    validate_reply("M002", "job_guarantee_question", "Please help. do you give placement guarantee asap", reply)
    assert all(phrase in reply for phrase in ("practical skills", "practice", "certificate"))

    with pytest.raises(ReplyValidationError, match="unsupported promise"):
        validate_reply(
            "M002",
            "job_guarantee_question",
            "do you give placement guarantee",
            "We promise a job along with skills, practice, and a certificate.",
        )


def test_manual_m061_remains_english_and_rejects_hinglish_reply():
    reply = "We are sorry the module is locked after payment. Please share your registered email ID and payment details so we can check the course-access issue."
    validate_reply("M061", "course_access", "Hello sir, module 3 locked even after payment? thanks", reply)
    with pytest.raises(ReplyValidationError, match="English"):
        validate_reply(
            "M061",
            "course_access",
            "Hello sir, module 3 locked even after payment? thanks",
            "Humein khed hai ki module lock hai, apna email share karein.",
        )


def test_manual_m085_pending_is_conditional():
    reply = "Please share your UPI transaction ID. An automatic reversal may occur within 5-7 working days only if the transaction failed and money was debited. Pending status alone does not confirm failure."
    validate_reply("M085", "payment_failed", "Bhai I paid 249 but it shows payment pending !!", reply)
    assert "Pending status alone does not confirm failure" in reply


def test_m137_requires_hinglish_and_acknowledges_access_and_conditional_reversal():
    english_reply = "We understand you do not have course access after the amount was deducted. Please share your UPI transaction ID and registered email ID. If the transaction failed and money was debited, an automatic reversal may occur within 5-7 working days."
    with pytest.raises(ReplyValidationError, match="Hinglish"):
        validate_reply("M137", "course_access", "Hi, UPI se pay kiya, amount deducted, access nahi mila !!", english_reply)

    hinglish_reply = (
        "Humein khed hai ki amount deduct hone ke baad bhi aapko course access nahi mila. "
        "Please apna UPI transaction ID aur registered email ID share karein. "
        "Agar transaction fail hua aur paisa debit hua hai, toh 5-7 working days mein auto-reversal ho sakta hai."
    )
    validate_reply("M137", "course_access", "Hi, UPI se pay kiya, amount deducted, access nahi mila !!", hinglish_reply)
    assert word_count(hinglish_reply) < 60


def test_acceptance_refund_fallback_is_explicit():
    reply = "Purchase ke 7 din ke andar aur 30% se kam course dekhne par full refund mil sakta hai; varna refund nahi hoga aur hum course switch offer kar sakte hain."
    validate_reply("M012", "refund_request", "Bhai refund process kya hai? 3 din pehle liya tha", reply)


def test_manual_m018_remains_english_when_debited():
    reply = "If your payment failed but money was debited, it will be automatically reversed within 5-7 working days. Please share your UPI transaction ID."
    validate_reply("M018", "payment_failed", "payment failed but money debited from my account", reply)
