"""The transient model HTTP failure a single-attempt model request reports, and its saved record."""


class TransientInferenceError(RuntimeError):
    def __init__(self, http_status, *, usage=None):
        if type(http_status) is not int or not (http_status in (408, 429) or 500 <= http_status <= 599):
            raise ValueError("Only a transient model HTTP status can be retried")
        self.http_status = http_status
        self.usage = usage
        super().__init__(f"Transient model HTTP {http_status}")

    def record(self):
        return {
            "kind": "transient_model_http",
            "http_status": self.http_status,
            **({"usage": self.usage} if self.usage else {}),
        }

    @classmethod
    def from_record(cls, record):
        if (
            not isinstance(record, dict)
            or set(record) - {"kind", "http_status", "usage"}
            or not {"kind", "http_status"} <= set(record)
            or record["kind"] != "transient_model_http"
        ):
            raise ValueError("Invalid model transport failure record")
        usage = record.get("usage")
        if usage is not None:
            if not isinstance(usage, dict) or set(usage) - {"turn_id", "token_usage", "token_accounting"}:
                raise ValueError("Invalid model usage record")
            raw = usage.get("token_usage")
            if raw is not None and (
                not isinstance(raw, dict) or any(type(v) is not int or v < 0 for v in raw.values())
            ):
                raise ValueError("Invalid model token counters")
            if usage.get("token_accounting") is not None:
                from embodied_studio.models.token_accounting import validate_document

                validate_document(usage["token_accounting"])
        return cls(record["http_status"], usage=usage)
