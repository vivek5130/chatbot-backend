"""Small JSON log formatter with request-safe structured context."""

import json
import logging
from datetime import datetime, timezone

_STANDARD_FIELDS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Serialize standard log data and explicitly supplied safe fields as JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Build a compact JSON line without including message content implicitly."""
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(
            {
                key: value
                for key, value in record.__dict__.items()
                if key not in _STANDARD_FIELDS and not key.startswith("_")
            }
        )
        return json.dumps(payload, default=str, separators=(",", ":"))
