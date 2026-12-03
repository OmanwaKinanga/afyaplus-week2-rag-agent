"""PII masking for Kenyan patient messages.

Masks phone numbers and emails with placeholder tokens before text
ever reaches the model, and puts the real values back afterwards.
"""

import re

# Kenyan formats: +2547XXXXXXXX, 2547XXXXXXXX, 07XXXXXXXX, +2541XXXXXXXX, 01XXXXXXXX
PHONE_PATTERN = re.compile(r"(?:\+?254|0)[17]\d{8}")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


class PIIMasker:
    def __init__(self):
        self._mapping = {}

    def mask(self, text: str) -> str:
        self._mapping = {}
        counters = {"phone": 0, "email": 0}

        def mask_phone(match):
            counters["phone"] += 1
            token = f"[PHONE_{counters['phone']}]"
            self._mapping[token] = match.group(0)
            return token

        def mask_email(match):
            counters["email"] += 1
            token = f"[EMAIL_{counters['email']}]"
            self._mapping[token] = match.group(0)
            return token

        text = PHONE_PATTERN.sub(mask_phone, text)
        text = EMAIL_PATTERN.sub(mask_email, text)
        return text

    def unmask(self, text: str) -> str:
        for token, original in self._mapping.items():
            text = text.replace(token, original)
        return text
