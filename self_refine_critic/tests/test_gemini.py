import pytest

import src.utils.gemini as gemini


class FakeModel:
    """Raises the queued errors in order, then returns a response."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def generate_content(self, prompt):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return type("Response", (), {"text": "  answer  "})()


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)

    def install(*errors):
        model = FakeModel(*errors)
        monkeypatch.setattr(gemini, "get_gemini_model", lambda: model)
        return model
    return install


def test_retries_rate_limits_then_succeeds(fake_model):
    model = fake_model(Exception("429 Resource exhausted"), Exception("429 Resource exhausted"))
    assert gemini.call_gemini("q") == "answer"
    assert model.calls == 3


def test_daily_quota_stops_immediately(fake_model):
    model = fake_model(Exception("429 quota exceeded: GenerateRequestsPerDayPerProjectPerModel"))
    with pytest.raises(gemini.QuotaExhaustedError):
        gemini.call_gemini("q")
    assert model.calls == 1


def test_long_server_retry_delay_stops_immediately(fake_model):
    model = fake_model(Exception("429 limit\nretry_delay {\n  seconds: 31000\n}"))
    with pytest.raises(gemini.QuotaExhaustedError):
        gemini.call_gemini("q")
    assert model.calls == 1


def test_depleted_prepaid_credits_are_not_retried(fake_model):
    # Regression: this billing error used to be retried 8 times as if it were a rate limit
    model = fake_model(Exception("429 Your prepayment credits are depleted. Please go to AI Studio"))
    with pytest.raises(gemini.QuotaExhaustedError):
        gemini.call_gemini("q")
    assert model.calls == 1


def test_non_rate_limit_errors_are_raised_not_recorded(fake_model):
    model = fake_model(ValueError("400 invalid argument"))
    with pytest.raises(ValueError):
        gemini.call_gemini("q")
    assert model.calls == 1


def test_gives_up_after_max_retries(fake_model):
    model = fake_model(*[Exception("429 Resource exhausted")] * 3)
    with pytest.raises(Exception, match="429"):
        gemini.call_gemini("q", max_retries=3)
    assert model.calls == 3
