"""Tests for the data tools: analyze_csv and extract_keywords.

Runs two ways:
    python test_tools.py      # plain assert runner, no dependencies
    pytest test_tools.py      # the same functions are pytest tests
"""

import tempfile
import time
from pathlib import Path
from unittest import mock

import requests

import tools

SAMPLE_CSV = Path(__file__).parent / "samples" / "sample_sales.csv"

KEYWORD_PARAGRAPH = (
    "Automation is changing office work. Teams use automation to process "
    "invoices, and automation tools now handle scheduling and reporting. "
    "With automation, a small team can automate routine approvals and "
    "focus on customers. Modern automation platforms log every step, so "
    "managers trust automation results."
)


def _columns_by_name(analysis: dict) -> dict:
    return {c["name"]: c for c in analysis["columns"]}


def test_analyze_csv_shape_and_types():
    analysis = tools.analyze_csv(str(SAMPLE_CSV))
    assert analysis["row_count"] == 30
    assert analysis["column_count"] == 10
    columns = _columns_by_name(analysis)
    assert columns["order_id"]["type"] == "integer"
    assert columns["units"]["type"] == "integer"
    assert columns["revenue"]["type"] == "number"
    assert columns["product"]["type"] == "string"


def test_analyze_csv_known_stats():
    analysis = tools.analyze_csv(str(SAMPLE_CSV))
    columns = _columns_by_name(analysis)
    # units are 1..12 by design, mean exactly 4.4 over the 30 sample orders
    assert columns["units"]["min"] == 1.0
    assert columns["units"]["max"] == 12.0
    assert columns["units"]["mean"] == 4.4
    # revenue = units * unit_price, verified mean
    assert abs(columns["revenue"]["mean"] - 262.6683) < 0.001
    # exactly three orders in the sample have no customer_rating
    assert columns["customer_rating"]["missing"] == 3
    assert columns["customer_rating"]["mean"] == 4.4593


def test_analyze_csv_preview():
    analysis = tools.analyze_csv(str(SAMPLE_CSV))
    assert len(analysis["preview"]) == 5
    first = analysis["preview"][0]
    assert first["order_id"] == "1001"
    assert first["product"] == "Wireless Mouse"


def test_extract_keywords_top_term():
    keywords = tools.extract_keywords(KEYWORD_PARAGRAPH, top_n=10)
    assert keywords, "expected at least one keyword"
    term, count = keywords[0]
    assert term == "automation"
    assert count == 6
    terms = [t for t, _ in keywords]
    assert "the" not in terms  # stopwords are filtered out


def test_extract_keywords_includes_bigrams():
    text = (
        "Machine learning powers the report. Machine learning models rank "
        "the rows, and machine learning improves every quarter."
    )
    keywords = dict(tools.extract_keywords(text, top_n=10))
    assert keywords.get("machine learning", 0) >= 3


def test_text_stats_known_text():
    stats = tools.text_stats("One two three. Four five!\n\nSix seven eight nine ten?")
    assert stats["word_count"] == 10
    assert stats["sentence_count"] == 3
    assert stats["paragraph_count"] == 2
    assert stats["avg_words_per_sentence"] == 3.33
    assert stats["longest_sentence_words"] == 5
    assert stats["char_count_no_spaces"] == stats["char_count"] - 10


def test_text_stats_empty_text():
    stats = tools.text_stats("")
    assert stats["word_count"] == 0
    assert stats["sentence_count"] == 0
    assert stats["paragraph_count"] == 0
    assert stats["avg_words_per_sentence"] == 0.0
    assert stats["reading_time_minutes"] == 0.0


STRUCTURED_TEXT = (
    "Hi, I'm Alice Zhang. You can reach me at alice.zhang@example.com "
    "or visit my portfolio at https://alice.dev. My verdict on the product "
    "is positive. Price: $1,299.50 for the full report."
)

STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "email": {"type": "string", "format": "email"},
        "website": {"type": "string", "format": "uri"},
        "price": {"type": "number"},
        "verdict": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "company": {"type": "string"},
    },
    "required": ["name", "email"],
}


def test_csv_to_markdown_sample_overview_and_preview():
    markdown = tools.csv_to_markdown(str(SAMPLE_CSV), preview_rows=5)
    assert markdown.startswith("# CSV Report")
    assert "- **Rows:** 30" in markdown
    assert "- **Columns:** 10" in markdown
    assert "| Column | Type | Missing | Min | Max | Mean |" in markdown
    # units are 1..12, mean 4.4; revenue mean is a non-integral float
    assert "| units | integer | 0 | 1 | 12 | 4.4 |" in markdown
    assert "| customer_rating | number | 3 |" in markdown
    assert "## Preview (first 5 rows)" in markdown
    assert "| 1001 |" in markdown
    assert "Wireless Mouse" in markdown
    assert "Showing the first 5 of 30 rows." in markdown


def test_csv_to_markdown_preview_rows_limit_and_zero():
    two = tools.csv_to_markdown(str(SAMPLE_CSV), preview_rows=2)
    assert "## Preview (first 2 rows)" in two
    assert "| 1002 |" in two
    assert "| 1003 |" not in two
    none = tools.csv_to_markdown(str(SAMPLE_CSV), preview_rows=0)
    assert "## Preview" not in none
    assert "- **Rows:** 30" in none


def test_csv_to_markdown_escapes_pipes_and_handles_empty():
    with tempfile.TemporaryDirectory() as tmp:
        pipe_csv = Path(tmp) / "pipes.csv"
        pipe_csv.write_text(
            'id,note\n1,"a | b"\n2,plain\n', encoding="utf-8"
        )
        markdown = tools.csv_to_markdown(str(pipe_csv))
        assert "a \\| b" in markdown
        assert "| id | integer | 0 | 1 | 2 | 1.5 |" in markdown
        empty_csv = Path(tmp) / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        empty = tools.csv_to_markdown(str(empty_csv))
        assert "- **Rows:** 0" in empty
        assert "No data found in this CSV file." in empty


def test_csv_to_markdown_rejects_negative_preview_rows():
    try:
        tools.csv_to_markdown(str(SAMPLE_CSV), preview_rows=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for preview_rows=-1")


def test_extract_structured_offline_formats_enum_number():
    result = tools.extract_structured(STRUCTURED_TEXT, STRUCTURED_SCHEMA)
    assert result["email"] == "alice.zhang@example.com"
    assert result["website"] == "https://alice.dev"
    assert result["price"] == 1299.50
    assert result["verdict"] == "positive"
    assert result["company"] is None  # not mentioned in the text


def test_extract_structured_offline_labeled_strings():
    result = tools.extract_structured(
        "Report title: Q3 LLM Benchmarks\nAuthor: Team Delta",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "author": {"type": "string"},
            },
        },
    )
    assert result["title"] == "Q3 LLM Benchmarks"
    assert result["author"] == "Team Delta"


def test_extract_structured_offline_pattern_and_integer():
    schema = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "pattern": r"ORD-(\d{6})"},
            "quantity": {"type": "integer"},
        },
    }
    result = tools.extract_structured(
        "Your order ORD-482913 shipped. Quantity: 3 units.", schema
    )
    assert result["order_id"] == "482913"
    assert result["quantity"] == 3


class _FakeLLM:
    """Pretends to be llm.LLMClient with a canned completion."""

    available = True

    def __init__(self, reply: str):
        self._reply = reply

    def complete(self, prompt, system=""):
        assert "Schema" in prompt  # the schema is actually sent
        return self._reply


class _BrokenLLM:
    available = True

    def complete(self, prompt, system=""):
        raise RuntimeError("boom")


def test_extract_structured_llm_mode_parses_and_coerces():
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "temp_c": {"type": "number"},
            "days": {"type": "integer"},
            "extra_ignored": {"type": "string"},
        },
    }
    reply = (
        "Here is the extraction:\n```json\n"
        '{"city": "Berlin", "temp_c": "21.5", "days": 3}\n```'
    )
    result = tools.extract_structured(
        "Berlin is 21.5C today.", schema, llm=_FakeLLM(reply)
    )
    assert result == {
        "city": "Berlin",
        "temp_c": 21.5,
        "days": 3,
        "extra_ignored": None,
    }


def test_extract_structured_llm_failure_falls_back_offline():
    schema = {
        "type": "object",
        "properties": {"email": {"type": "string", "format": "email"}},
    }
    result = tools.extract_structured(
        "contact bob@example.org for details", schema, llm=_BrokenLLM()
    )
    assert result["email"] == "bob@example.org"


# --------------------------------------------------------------------------
# classify_text
# --------------------------------------------------------------------------


class _CannedLLM:
    """Pretends to be llm.LLMClient with a canned completion."""

    available = True

    def __init__(self, reply: str):
        self._reply = reply

    def complete(self, prompt, system=""):
        return self._reply


def test_classify_text_offline_picks_keyword_category():
    result = tools.classify_text(
        "My invoice is wrong and I need a refund for the double charge.",
        ["billing", "shipping", "technical"],
        keywords={
            "billing": ["invoice", "refund", "charge", "payment"],
            "shipping": ["delivery", "tracking", "package"],
            "technical": ["crash", "error", "bug"],
        },
    )
    assert result["label"] == "billing"
    assert result["scores"] == {"billing": 3, "shipping": 0, "technical": 0}
    assert result["confidence"] == 1.0
    assert result["method"] == "offline"


def test_classify_text_offline_derives_keywords_from_category_names():
    result = tools.classify_text(
        "The shipping was slow and the tracking page never updated.",
        ["billing", "shipping"],
    )
    assert result["label"] == "shipping"
    assert result["scores"] == {"billing": 0, "shipping": 1}
    assert result["confidence"] == 1.0


def test_classify_text_offline_confidence_is_share_of_hits():
    result = tools.classify_text(
        "Refund please, and also the delivery was late twice.",
        ["billing", "shipping"],
        keywords={
            "billing": ["refund", "invoice"],
            "shipping": ["delivery"],
        },
    )
    assert result["label"] == "billing"
    assert result["scores"] == {"billing": 1, "shipping": 1}
    assert result["confidence"] == 0.5  # tie broken by category order


def test_classify_text_offline_phrase_keywords_match():
    result = tools.classify_text(
        "I lost my credit card and need to update my payment method.",
        ["billing", "technical"],
        keywords={"billing": ["credit card", "payment"], "technical": ["crash"]},
    )
    assert result["label"] == "billing"
    assert result["scores"]["billing"] == 2


def test_classify_text_offline_matches_word_variants():
    result = tools.classify_text(
        "The app keeps crashing on startup.",
        ["billing", "technical"],
        keywords={"billing": ["invoice"], "technical": ["crash", "error"]},
    )
    assert result["label"] == "technical"
    assert result["scores"]["technical"] == 1  # "crashing" counts for "crash"


def test_classify_text_offline_no_match_returns_none():
    result = tools.classify_text(
        "Just saying hello, hope you are having a nice day.",
        ["billing", "shipping"],
        keywords={"billing": ["invoice"], "shipping": ["delivery"]},
    )
    assert result == {
        "label": None,
        "confidence": 0.0,
        "scores": {"billing": 0, "shipping": 0},
        "method": "offline",
    }


def test_classify_text_empty_text_skips_llm():
    llm = _CannedLLM('{"label": "billing", "confidence": 0.9}')
    result = tools.classify_text("", ["billing", "shipping"], llm=llm)
    assert result["label"] is None
    assert result["method"] == "offline"


def test_classify_text_rejects_bad_categories():
    for bad in ([], ["billing", "Billing"], ["billing", "  "], "billing"):
        try:
            tools.classify_text("some text", bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for categories={bad!r}")


def test_classify_text_rejects_keywords_for_unknown_category():
    try:
        tools.classify_text(
            "some text", ["billing"], keywords={"other": ["x"]}
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown keyword category")


def test_classify_text_llm_mode_parses_label_and_confidence():
    result = tools.classify_text(
        "The app crashes every time I open settings.",
        ["billing", "shipping", "technical"],
        llm=_CannedLLM(
            'Sure! ```json\n{"label": "Technical", "confidence": 0.92}\n```'
        ),
    )
    assert result["label"] == "technical"  # normalized to the canonical spelling
    assert result["confidence"] == 0.92
    assert result["method"] == "llm"


def test_classify_text_llm_unknown_label_falls_back_offline():
    result = tools.classify_text(
        "My invoice is wrong and I need a refund.",
        ["billing", "shipping"],
        keywords={"billing": ["invoice", "refund"], "shipping": ["delivery"]},
        llm=_CannedLLM('{"label": "other", "confidence": 0.9}'),
    )
    assert result["label"] == "billing"
    assert result["method"] == "offline"


def test_classify_text_llm_malformed_json_falls_back_offline():
    result = tools.classify_text(
        "The delivery was late.",
        ["billing", "shipping"],
        keywords={"billing": ["invoice"], "shipping": ["delivery"]},
        llm=_CannedLLM("I think this is about shipping, probably."),
    )
    assert result["label"] == "shipping"
    assert result["method"] == "offline"


def test_classify_text_llm_failure_falls_back_offline():
    result = tools.classify_text(
        "The delivery was late.",
        ["billing", "shipping"],
        keywords={"billing": ["invoice"], "shipping": ["delivery"]},
        llm=_BrokenLLM(),
    )
    assert result["label"] == "shipping"
    assert result["method"] == "offline"


# --------------------------------------------------------------------------
# sentiment_text
# --------------------------------------------------------------------------


def test_sentiment_text_offline_positive():
    result = tools.sentiment_text(
        "I love this product, it's absolutely amazing and wonderful!"
    )
    assert result == {
        "sentiment": "positive",
        "confidence": 1.0,
        "scores": {"positive": 3, "negative": 0},
        "method": "offline",
    }


def test_sentiment_text_offline_negative():
    result = tools.sentiment_text(
        "This is terrible, the worst experience, completely useless."
    )
    assert result["sentiment"] == "negative"
    assert result["scores"] == {"positive": 0, "negative": 3}
    assert result["confidence"] == 1.0
    assert result["method"] == "offline"


def test_sentiment_text_offline_neutral_no_hits():
    result = tools.sentiment_text("The package arrived on Tuesday.")
    assert result == {
        "sentiment": "neutral",
        "confidence": 0.0,
        "scores": {"positive": 0, "negative": 0},
        "method": "offline",
    }


def test_sentiment_text_offline_tie_is_neutral():
    result = tools.sentiment_text("Great price but terrible service.")
    assert result["sentiment"] == "neutral"
    assert result["scores"] == {"positive": 1, "negative": 1}
    assert result["confidence"] == 0.5


def test_sentiment_text_offline_negation_flips():
    assert tools.sentiment_text("The food was not good at all.")[
        "sentiment"
    ] == "negative"
    assert tools.sentiment_text("Not bad for the price, actually.")[
        "sentiment"
    ] == "positive"
    assert tools.sentiment_text("The movie wasn't good, I left early.")[
        "sentiment"
    ] == "negative"
    assert tools.sentiment_text("The service was not very slow.")[
        "sentiment"
    ] == "positive"


def test_sentiment_text_offline_matches_word_variants():
    result = tools.sentiment_text("I loved the new update, it works great.")
    assert result["sentiment"] == "positive"
    assert result["scores"] == {"positive": 2, "negative": 0}


def test_sentiment_text_empty_text_skips_llm():
    llm = _CannedLLM('{"sentiment": "positive", "confidence": 0.9}')
    result = tools.sentiment_text("", llm=llm)
    assert result["sentiment"] == "neutral"
    assert result["method"] == "offline"


def test_sentiment_text_llm_mode_parses_sentiment_and_confidence():
    result = tools.sentiment_text(
        "The support team was wonderful and fixed everything fast.",
        llm=_CannedLLM(
            'Sure! ```json\n{"sentiment": "Positive", "confidence": 0.95}\n```'
        ),
    )
    assert result["sentiment"] == "positive"  # normalized to lowercase
    assert result["confidence"] == 0.95
    assert result["method"] == "llm"


def test_sentiment_text_llm_invalid_label_falls_back_offline():
    result = tools.sentiment_text(
        "I love this product, it's amazing!",
        llm=_CannedLLM('{"sentiment": "mixed", "confidence": 0.9}'),
    )
    assert result["sentiment"] == "positive"
    assert result["method"] == "offline"


def test_sentiment_text_llm_malformed_json_falls_back_offline():
    result = tools.sentiment_text(
        "This is terrible and useless.",
        llm=_CannedLLM("Pretty negative overall, I would say."),
    )
    assert result["sentiment"] == "negative"
    assert result["method"] == "offline"


def test_sentiment_text_llm_failure_falls_back_offline():
    result = tools.sentiment_text(
        "This is terrible and useless.",
        llm=_BrokenLLM(),
    )
    assert result["sentiment"] == "negative"
    assert result["method"] == "offline"


# --------------------------------------------------------------------------
# fetch_url cache
# --------------------------------------------------------------------------


class _FakeResponse:
    """Minimal stand-in for requests.Response (text + raise_for_status)."""

    def __init__(self, text: str, status_code: int = 200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


def _fake_get_factory(pages: dict) -> mock.Mock:
    """Return a mock requests.get serving ``pages`` by URL."""

    def _get(url, **kwargs):
        if url not in pages:
            raise requests.HTTPError(f"404 Client Error for url: {url}")
        return _FakeResponse(pages[url])

    return mock.Mock(side_effect=_get)


def test_fetch_url_extracts_text_and_caches_repeat_calls():
    tools.clear_fetch_cache()
    get = _fake_get_factory(
        {"https://example.com/a": "<html><body><h1>Hello</h1><script>var x=1;</script><p>World</p></body></html>"}
    )
    with mock.patch.object(tools.requests, "get", get):
        first = tools.fetch_url("https://example.com/a")
        second = tools.fetch_url("https://example.com/a")
    assert first == "Hello\nWorld"
    assert second == first
    assert get.call_count == 1, "second fetch of the same URL must not hit the network"
    info = tools.fetch_cache_info()
    assert info == {
        "entries": 1,
        "hits": 1,
        "misses": 1,
        "max_entries": tools.FETCH_CACHE_MAX_ENTRIES,
        "default_ttl_seconds": tools.FETCH_CACHE_TTL_SECONDS,
    }


def test_fetch_url_different_urls_fetch_separately():
    tools.clear_fetch_cache()
    get = _fake_get_factory(
        {"https://example.com/a": "<p>Page A</p>", "https://example.com/b": "<p>Page B</p>"}
    )
    with mock.patch.object(tools.requests, "get", get):
        assert tools.fetch_url("https://example.com/a") == "Page A"
        assert tools.fetch_url("https://example.com/b") == "Page B"
        assert tools.fetch_url("https://example.com/a") == "Page A"
    assert get.call_count == 2


def test_fetch_url_cache_expires_after_ttl():
    tools.clear_fetch_cache()
    get = _fake_get_factory({"https://example.com/a": "<p>Fresh</p>"})
    with mock.patch.object(tools.requests, "get", get):
        assert tools.fetch_url("https://example.com/a", cache_ttl=0.1) == "Fresh"
        assert tools.fetch_url("https://example.com/a", cache_ttl=0.1) == "Fresh"
        assert get.call_count == 1
        time.sleep(0.15)
        assert tools.fetch_url("https://example.com/a", cache_ttl=0.1) == "Fresh"
    assert get.call_count == 2, "expired entry must be re-fetched"


def test_fetch_url_zero_ttl_never_serves_from_cache():
    tools.clear_fetch_cache()
    get = _fake_get_factory({"https://example.com/a": "<p>Fresh</p>"})
    with mock.patch.object(tools.requests, "get", get):
        tools.fetch_url("https://example.com/a", cache_ttl=0)
        tools.fetch_url("https://example.com/a", cache_ttl=0)
    assert get.call_count == 2


def test_fetch_url_use_cache_false_always_fetches():
    tools.clear_fetch_cache()
    get = _fake_get_factory({"https://example.com/a": "<p>Fresh</p>"})
    with mock.patch.object(tools.requests, "get", get):
        tools.fetch_url("https://example.com/a", use_cache=False)
        tools.fetch_url("https://example.com/a", use_cache=False)
    assert get.call_count == 2
    assert tools.fetch_cache_info()["entries"] == 0


def test_fetch_url_errors_are_not_cached():
    tools.clear_fetch_cache()
    get = mock.Mock(
        side_effect=requests.HTTPError("500 Server Error")
    )
    with mock.patch.object(tools.requests, "get", get):
        for _ in range(2):
            try:
                tools.fetch_url("https://example.com/broken")
            except requests.HTTPError:
                pass
            else:
                raise AssertionError("HTTP error must propagate")
    assert get.call_count == 2, "failed fetches must be retried, not served from cache"
    assert tools.fetch_cache_info()["entries"] == 0


def test_fetch_url_cache_evicts_oldest_when_full():
    tools.clear_fetch_cache()
    get = _fake_get_factory(
        {
            "https://example.com/1": "<p>One</p>",
            "https://example.com/2": "<p>Two</p>",
            "https://example.com/3": "<p>Three</p>",
        }
    )
    with mock.patch.object(tools, "FETCH_CACHE_MAX_ENTRIES", 2):
        with mock.patch.object(tools.requests, "get", get):
            tools.fetch_url("https://example.com/1")
            tools.fetch_url("https://example.com/2")
            tools.fetch_url("https://example.com/3")
            assert tools.fetch_cache_info()["entries"] == 2
            tools.fetch_url("https://example.com/1")
    assert get.call_count == 4, "evicted oldest entry must be re-fetched"


def test_clear_fetch_cache_resets_entries_and_counters():
    tools.clear_fetch_cache()
    get = _fake_get_factory({"https://example.com/a": "<p>Fresh</p>"})
    with mock.patch.object(tools.requests, "get", get):
        tools.fetch_url("https://example.com/a")
        tools.fetch_url("https://example.com/a")
    assert tools.fetch_cache_info()["hits"] == 1
    tools.clear_fetch_cache()
    assert tools.fetch_cache_info() == {
        "entries": 0,
        "hits": 0,
        "misses": 0,
        "max_entries": tools.FETCH_CACHE_MAX_ENTRIES,
        "default_ttl_seconds": tools.FETCH_CACHE_TTL_SECONDS,
    }


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
