"""Tool implementations for the AI Automation Agent.

Every tool is a plain Python function. The same functions are:

* exposed to the LLM through JSON schemas (see TOOL_SCHEMAS in agent.py), and
* called directly by the deterministic offline pipeline in demo mode.

Tools that conceptually need an LLM (summarize / key points / translate /
classify / sentiment / structured extraction) accept an optional ``llm`` argument. When no LLM is available they fall back
to deterministic offline implementations, so the full workflow always runs
end to end -- with or without an API key. The data tools (``analyze_csv``,
``extract_keywords``, ``text_stats``) are pure standard library and work
fully offline.
"""

import csv
import json
import re
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import requests

MAX_TEXT_CHARS = 12_000  # cap text sent to the LLM / kept in reports

# In-process cache for fetch_url: repeated reads of the same URL inside one
# run (the agent loop often re-fetches a source) reuse the downloaded text
# instead of hitting the network again. Entries expire after
# FETCH_CACHE_TTL_SECONDS and the cache holds at most
# FETCH_CACHE_MAX_ENTRIES entries (oldest evicted first). Only successful
# fetches are cached; HTTP errors are never stored.
FETCH_CACHE_TTL_SECONDS = 300
FETCH_CACHE_MAX_ENTRIES = 128

_fetch_cache: dict[str, tuple[float, str]] = {}  # url -> (stored_at, text)
_fetch_cache_hits = 0
_fetch_cache_misses = 0

# --------------------------------------------------------------------------
# Web fetching
# --------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    """Very small HTML -> text extractor (skips script/style/noscript)."""

    SKIP_TAGS = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            text = data.strip()
            if text:
                self.parts.append(text)


def fetch_url(
    url: str,
    timeout: int = 15,
    use_cache: bool = True,
    cache_ttl: float = FETCH_CACHE_TTL_SECONDS,
) -> str:
    """Download a web page and return its readable plain text.

    With ``use_cache`` (the default) the extracted text is kept in a
    process-local cache keyed by URL for ``cache_ttl`` seconds, so a
    second fetch of the same URL in the same run returns instantly
    without another HTTP request. Pass ``use_cache=False`` to always
    re-download (e.g. when the page is expected to change), and
    ``cache_ttl=0`` to expire entries immediately. Failed requests are
    never cached.
    """
    global _fetch_cache_hits, _fetch_cache_misses
    if use_cache:
        entry = _fetch_cache.get(url)
        if entry is not None:
            stored_at, text = entry
            if time.monotonic() - stored_at < cache_ttl:
                _fetch_cache_hits += 1
                return text
            del _fetch_cache[url]  # expired: drop it and fetch fresh
        _fetch_cache_misses += 1
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "ai-automation-agent/1.0 (+portfolio demo)"},
    )
    resp.raise_for_status()
    parser = _TextExtractor()
    parser.feed(resp.text)
    text = "\n".join(parser.parts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if use_cache:
        _fetch_cache[url] = (time.monotonic(), text)
        while len(_fetch_cache) > FETCH_CACHE_MAX_ENTRIES:
            _fetch_cache.pop(next(iter(_fetch_cache)))  # evict oldest
    return text


def clear_fetch_cache() -> None:
    """Drop all cached pages and reset the hit/miss counters."""
    global _fetch_cache_hits, _fetch_cache_misses
    _fetch_cache.clear()
    _fetch_cache_hits = 0
    _fetch_cache_misses = 0


def fetch_cache_info() -> dict:
    """Report the fetch cache state: entries, hits, misses, limits."""
    return {
        "entries": len(_fetch_cache),
        "hits": _fetch_cache_hits,
        "misses": _fetch_cache_misses,
        "max_entries": FETCH_CACHE_MAX_ENTRIES,
        "default_ttl_seconds": FETCH_CACHE_TTL_SECONDS,
    }


# --------------------------------------------------------------------------
# File I/O
# --------------------------------------------------------------------------


def read_file(path: str) -> str:
    """Read a UTF-8 text file and return its content."""
    return Path(path).read_text(encoding="utf-8")


def save_to_file(path: str, content: str) -> str:
    """Write content to a file (creating parent dirs). Returns a status line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Saved {len(content)} characters to {target}"


# --------------------------------------------------------------------------
# Offline (deterministic) text processing helpers
# --------------------------------------------------------------------------

_STOPWORDS = set(
    "the a an and or but if while of at by for with about to from in on is are "
    "was were be been being have has had do does did will would can could "
    "should may might must shall this that these those it its as not no yes "
    "than then so such into over under more most other some any only own same "
    "too very just also".split()
)


def _split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", flat)
    return [s.strip() for s in sentences if len(s.strip()) > 25]


def _score_sentences(sentences: list[str]) -> list[tuple[float, int, str]]:
    words = re.findall(r"[a-zA-Z']+", " ".join(sentences).lower())
    freq = Counter(w for w in words if w not in _STOPWORDS and len(w) > 2)
    scored = []
    for idx, sentence in enumerate(sentences):
        tokens = re.findall(r"[a-zA-Z']+", sentence.lower())
        if not tokens:
            continue
        score = sum(freq[t] for t in tokens) / len(tokens)
        scored.append((score, idx, sentence))
    return scored


def _extractive_summary(text: str, max_sentences: int = 5) -> str:
    """Frequency-based extractive summary (classic Luhn-style scoring)."""
    sentences = _split_sentences(text)
    if not sentences:
        return text.strip()[:500]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    scored = _score_sentences(sentences)
    top = sorted(scored, reverse=True)[:max_sentences]
    return " ".join(s for _, _, s in sorted(top, key=lambda item: item[1]))


def _extractive_key_points(text: str, max_points: int = 5) -> list[str]:
    sentences = _split_sentences(text)
    if not sentences:
        return []
    scored = _score_sentences(sentences)
    top = sorted(scored, reverse=True)[:max_points]
    return [s for _, _, s in sorted(top, key=lambda item: item[1])]


# --------------------------------------------------------------------------
# LLM-backed tools (with offline fallbacks)
# --------------------------------------------------------------------------


def summarize_text(text: str, llm=None) -> str:
    """Summarize text. Uses the LLM when available, else extractive summary."""
    text = text[:MAX_TEXT_CHARS]
    if llm is not None and llm.available:
        return llm.complete(
            "Summarize the following text in one concise paragraph "
            "(about 120-180 words). Keep the key facts and numbers.\n\n" + text,
            system="You are a precise summarization assistant.",
        )
    return _extractive_summary(text)


def extract_key_points(text: str, llm=None) -> list[str]:
    """Extract key points as a list. LLM when available, else top sentences."""
    text = text[:MAX_TEXT_CHARS]
    if llm is not None and llm.available:
        raw = llm.complete(
            "Extract the 5 most important key points from the following text. "
            "Return one point per line, each line starting with '- '.\n\n" + text,
            system="You are a precise information-extraction assistant.",
        )
        points = [line[2:].strip() for line in raw.splitlines() if line.strip().startswith("-")]
        if points:
            return points
    return _extractive_key_points(text)


def extract_keywords(text: str, top_n: int = 10, llm=None) -> list[tuple[str, int]]:
    """Extract the top keywords/phrases of a text as (term, count) pairs.

    Fully offline: unigrams and bigrams (consecutive content words) are
    counted with stopwords filtered out, then ranked by count with
    first-occurrence order as the tie-breaker. When an LLM is configured it
    may refine the selection, but it can only reorder/trim the frequency
    candidates -- the offline list is always the fallback.
    """
    sentences = re.split(r"[.!?\n]+", text.lower())
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    first_seen: dict[str, int] = {}
    position = 0

    def _note(term: str) -> None:
        nonlocal position
        if term not in first_seen:
            first_seen[term] = position
        position += 1

    for sentence in sentences:
        tokens = [
            w
            for w in re.findall(r"[a-zA-Z']+", sentence)
            if w not in _STOPWORDS and len(w) > 2
        ]
        for token in tokens:
            unigrams[token] += 1
            _note(token)
        for first, second in zip(tokens, tokens[1:]):
            phrase = f"{first} {second}"
            bigrams[phrase] += 1
            _note(phrase)

    counts = dict(unigrams)
    counts.update(bigrams)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
    result = ranked[:top_n]

    if llm is not None and llm.available and result:
        try:
            candidates = ", ".join(term for term, _ in ranked[: top_n * 2])
            raw = llm.complete(
                "From the candidate keywords below, pick the up to "
                f"{top_n} most meaningful ones for the text, most important "
                "first, and return them comma-separated, exactly as written "
                f"in the candidate list.\n\nCandidates: {candidates}\n\n"
                f"Text:\n{text[:4000]}",
                system="You are a precise keyword-extraction assistant.",
            )
            picked = [p.strip().lower() for p in raw.split(",")]
            refined = [(t, c) for t, c in ranked if t in set(picked)]
            refined.sort(key=lambda kv: picked.index(kv[0]))
            if len(refined) >= 3:
                return refined[:top_n]
        except Exception:
            pass  # any LLM failure falls back to the frequency ranking
    return result


# --------------------------------------------------------------------------
# CSV analysis (pure stdlib, works offline)
# --------------------------------------------------------------------------


def _infer_column(values: list[str]) -> tuple[str, list[float] | None]:
    """Infer a column type from its non-missing values.

    Returns (type, numeric_values) where type is "integer", "number",
    "string" or "empty"; numeric_values is set for the two numeric types.
    """
    if not values:
        return "empty", None
    numbers: list[float] = []
    all_int = True
    for value in values:
        try:
            numbers.append(int(value))
        except ValueError:
            all_int = False
            try:
                numbers.append(float(value))
            except ValueError:
                return "string", None
    return ("integer" if all_int else "number"), [float(n) for n in numbers]


def analyze_csv(path: str, preview_rows: int = 5) -> dict:
    """Analyze a CSV file: shape, column types, numeric stats, missing
    values and a preview of the first rows. Pure standard library."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.reader(handle) if any(c.strip() for c in row)]
    if not rows:
        return {
            "path": str(path),
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "preview": [],
        }

    header = [name.strip() or f"column_{i + 1}" for i, name in enumerate(rows[0])]
    data = rows[1:]
    width = len(header)

    columns = []
    for idx, name in enumerate(header):
        raw_values = [(row[idx] if idx < len(row) else "") for row in data]
        present = [v.strip() for v in raw_values if v.strip()]
        col_type, numbers = _infer_column(present)
        column: dict = {
            "name": name,
            "type": col_type,
            "missing": len(raw_values) - len(present),
        }
        if numbers:
            column["min"] = min(numbers)
            column["max"] = max(numbers)
            column["mean"] = round(sum(numbers) / len(numbers), 4)
        columns.append(column)

    preview = [
        {header[i]: (row[i] if i < len(row) else "") for i in range(width)}
        for row in data[:preview_rows]
    ]
    return {
        "path": str(path),
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "preview": preview,
    }


def _md_escape(value) -> str:
    """Escape a cell value so it cannot break a Markdown table row."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _fmt_number(value: float) -> str:
    """Render a stat without a trailing .0 for integral values."""
    return str(int(value)) if float(value).is_integer() else str(value)


def csv_to_markdown(path: str, preview_rows: int = 10) -> str:
    """Render a CSV file as a Markdown report, for report generation.

    Reuses :func:`analyze_csv` (shape, column types, numeric stats,
    missing-value counts, preview) and returns a Markdown document with
    a dataset overview table and a preview table. Cell values are escaped
    so embedded ``|`` characters cannot break the tables. A file with no
    rows still yields a short report instead of an error, so the agent
    can pass the result on to the model or to ``save_to_file`` unchanged;
    a missing file raises ``FileNotFoundError`` from the underlying open.
    """
    if preview_rows < 0:
        raise ValueError("preview_rows must be >= 0")
    analysis = analyze_csv(path, preview_rows=preview_rows)
    lines = [
        "# CSV Report",
        "",
        f"- **Source:** `{path}`",
        f"- **Rows:** {analysis['row_count']}",
        f"- **Columns:** {analysis['column_count']}",
        "",
    ]
    if not analysis["columns"]:
        lines.append("No data found in this CSV file.")
        lines.append("")
        return "\n".join(lines)

    lines += [
        "## Dataset Overview",
        "",
        "| Column | Type | Missing | Min | Max | Mean |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for column in analysis["columns"]:
        stats = [
            _fmt_number(column[key]) if key in column else "—"
            for key in ("min", "max", "mean")
        ]
        lines.append(
            f"| {_md_escape(column['name'])} | {column['type']} | "
            f"{column['missing']} | {stats[0]} | {stats[1]} | {stats[2]} |"
        )

    preview = analysis["preview"]
    if preview_rows > 0 and preview:
        names = [c["name"] for c in analysis["columns"]]
        lines += [
            "",
            f"## Preview (first {len(preview)} rows)",
            "",
            "| " + " | ".join(_md_escape(n) for n in names) + " |",
            "| " + " | ".join("---" for _ in names) + " |",
        ]
        for row in preview:
            lines.append(
                "| " + " | ".join(_md_escape(row.get(n, "")) for n in names) + " |"
            )
        if analysis["row_count"] > len(preview):
            lines += [
                "",
                f"Showing the first {len(preview)} of "
                f"{analysis['row_count']} rows.",
            ]
    lines.append("")
    return "\n".join(lines)


def text_stats(text: str) -> dict:
    """Compute basic statistics about a text. Pure standard library.

    Returns character/word/sentence/paragraph counts, the average sentence
    length, the longest sentence (in words) and an estimated reading time
    at 200 words per minute. Words are runs of word characters, so a run of
    CJK characters counts as one token -- the counts are meant as a quick
    profile, not a linguistic analysis.
    """
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    # Own sentence split: _split_sentences drops short sentences on purpose
    # (it feeds the summarizer), which would skew these counts.
    flat = re.sub(r"\s+", " ", text).strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()] if flat else []
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    sentence_word_counts = [
        len(re.findall(r"\w+", s, flags=re.UNICODE)) for s in sentences
    ]
    word_count = len(words)
    return {
        "char_count": len(text),
        "char_count_no_spaces": len(re.sub(r"\s", "", text)),
        "word_count": word_count,
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "avg_words_per_sentence": (
            round(word_count / len(sentences), 2) if sentences else 0.0
        ),
        "longest_sentence_words": max(sentence_word_counts, default=0),
        "reading_time_minutes": round(word_count / 200, 2),
    }


def translate_text(text: str, target_language: str = "Chinese", llm=None) -> str:
    """Translate text. Uses the LLM when available; offline returns a marked
    placeholder note (translation genuinely requires a model or MT service)."""
    text = text[:MAX_TEXT_CHARS]
    if llm is not None and llm.available:
        return llm.complete(
            f"Translate the following text into {target_language}. "
            "Output only the translation.\n\n" + text,
            system="You are a professional translator.",
        )
    return (
        f"[DEMO MODE - offline placeholder] Translation to {target_language} is "
        "not available without an LLM API key, so no machine translation was "
        "performed. Configure OPENAI_API_KEY in .env and re-run without "
        "--demo to get a real translation of the summary."
    )


# --------------------------------------------------------------------------
# Structured extraction (LLM mode + offline regex fallback)
# --------------------------------------------------------------------------

_FORMAT_PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "uri": r"https?://[^\s<>\"]+",
    "url": r"https?://[^\s<>\"]+",
    "date": r"\b\d{4}-\d{2}-\d{2}\b",
    "date-time": r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?\b",
}

_NUMBER_RE = r"-?\d+(?:\.\d+)?"


def _find_labeled(text: str, name: str) -> str | None:
    """Find a ``Name: value`` style labeled field anywhere in the text."""
    label = name.replace("_", " ")
    match = re.search(
        rf"\b{re.escape(label)}\b\s*[:：\-–]\s*([^\n\r;]+)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return None


def _coerce_to_type(raw, field_type):
    """Coerce an extracted raw value to the schema property's type."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if field_type == "integer":
            return int(raw)
        return raw
    raw = str(raw).strip().rstrip(".,;")
    if not raw:
        return None
    if field_type in ("integer", "number"):
        match = re.search(_NUMBER_RE, raw.replace(",", ""))
        if not match:
            return None
        try:
            return int(match.group(0)) if field_type == "integer" else float(
                match.group(0)
            )
        except ValueError:
            return None
    if field_type == "boolean":
        lowered = raw.lower()
        if lowered in ("true", "yes", "y", "1"):
            return True
        if lowered in ("false", "no", "n", "0"):
            return False
        return None
    return raw


def _offline_extract(text: str, schema: dict) -> dict:
    """Best-effort extraction with regexes, no LLM involved.

    Strategy per property (first hit wins):

      1. ``pattern`` in the schema is tried verbatim (capture group 1
         when the pattern has one);
      2. a matching ``format`` (email/uri/date/...) searches the whole text;
      3. an ``enum`` searches for one of its values in the text;
      4. otherwise a ``Name: value`` labeled lookup is attempted.

    The raw hit is coerced to the property's ``type``; anything not found
    becomes ``None``.
    """
    properties = (schema or {}).get("properties") or {}
    result: dict = {}
    for name, prop in properties.items():
        prop = prop or {}
        raw = None

        pattern = prop.get("pattern")
        if pattern:
            match = re.search(pattern, text)
            if match:
                raw = match.group(1) if match.groups() else match.group(0)

        fmt = prop.get("format")
        if raw is None and fmt in _FORMAT_PATTERNS:
            match = re.search(_FORMAT_PATTERNS[fmt], text)
            if match:
                raw = match.group(0)

        enum = prop.get("enum")
        if raw is None and isinstance(enum, list) and enum:
            lowered = text.lower()
            for choice in enum:
                if str(choice).lower() in lowered:
                    raw = choice
                    break

        if raw is None:
            raw = _find_labeled(text, name)

        result[name] = _coerce_to_type(raw, prop.get("type"))
    return result


def _extract_first_json(raw: str):
    """Pull the first complete JSON value out of (possibly chatty) output."""
    start = raw.find("{")
    if start == -1:
        start = raw.find("[")
    if start == -1:
        raise ValueError("no JSON found in model output")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(raw[start:])
    return obj


def _coerce_to_schema(obj: dict, schema: dict) -> dict:
    """Keep only schema-declared properties and coerce them to their types."""
    properties = (schema or {}).get("properties") or {}
    return {
        name: _coerce_to_type(obj.get(name), (prop or {}).get("type"))
        for name, prop in properties.items()
    }


def extract_structured(text: str, schema: dict, llm=None) -> dict:
    """Extract structured fields from text according to a JSON Schema.

    ``schema`` is a JSON-Schema-style object; only its top-level
    ``properties`` are read (each may carry ``type``, ``format``, ``enum``
    or ``pattern`` hints).

    With an LLM available, the model does the extraction and its JSON
    answer is parsed and type-coerced. Without one, a deterministic
    offline regex extractor runs instead, so agent workflows can call
    this tool in demo mode too. Anything not found becomes ``None``.
    """
    text = text[:MAX_TEXT_CHARS]
    if llm is not None and llm.available:
        try:
            raw = llm.complete(
                "Extract the requested fields from the text below and return ONLY "
                "a JSON object matching this JSON Schema. Use null for any field "
                "you cannot find; do not invent values.\n\n"
                f"Schema:\n{json.dumps(schema, indent=2, ensure_ascii=False)}\n\n"
                f"Text:\n{text}",
                system="You are a precise information-extraction assistant. "
                "Output only valid JSON, no commentary.",
            )
            parsed = _extract_first_json(raw)
            if isinstance(parsed, dict):
                return _coerce_to_schema(parsed, schema)
        except Exception:
            pass  # any LLM failure falls back to the offline extractor
    return _offline_extract(text, schema)


# --------------------------------------------------------------------------
# Text classification (LLM mode + offline keyword fallback)
# --------------------------------------------------------------------------


def _classify_keywords_for(category: str, keywords: dict | None) -> list[str]:
    """Keyword list for one category: explicit hints, else its own words.

    Explicit ``keywords`` win when given. Otherwise the category name is
    split into words (stopwords and 1-2 letter words dropped); a name with
    no usable word left (e.g. "IT") falls back to the raw name itself.
    """
    if keywords is not None and category in keywords:
        terms = [str(term).strip().lower() for term in keywords[category]]
        return [term for term in terms if term]
    words = [
        w
        for w in re.findall(r"[a-zA-Z']+", category.lower())
        if w not in _STOPWORDS and len(w) > 2
    ]
    return words or [category.lower()]


def _term_pattern(term: str) -> str:
    """Word-boundary regex for one keyword.

    Terms of 4+ letters also match morphological variants (``crash``
    matches ``crashing`` / ``crashed``); short terms stay exact so
    ``car`` never matches ``card``.
    """
    pattern = r"\b" + re.escape(term)
    if len(term) >= 4 and term[-1].isalnum():
        pattern += r"\w*"
    return pattern + r"\b"


def _offline_classify(text: str, categories: list[str], keywords: dict | None) -> dict:
    """Score every category by keyword hits; ties go to the first category.

    Returns ``label`` (best category, or ``None`` when nothing matched),
    ``confidence`` (the winner's share of all hits, 0.0 with no hits) and
    the raw per-category hit counts, so callers can see the margin.
    """
    lowered = text.lower()
    scores: dict[str, int] = {}
    for category in categories:
        hits = 0
        for term in _classify_keywords_for(category, keywords):
            hits += len(re.findall(_term_pattern(term), lowered))
        scores[category] = hits
    total = sum(scores.values())
    if total == 0:
        return {"label": None, "confidence": 0.0, "scores": scores, "method": "offline"}
    best = max(categories, key=lambda c: (scores[c], -categories.index(c)))
    return {
        "label": best,
        "confidence": round(scores[best] / total, 4),
        "scores": scores,
        "method": "offline",
    }


def classify_text(
    text: str,
    categories: list[str],
    keywords: dict | None = None,
    llm=None,
) -> dict:
    """Classify text into exactly one of the given categories.

    ``categories`` is a non-empty list of distinct labels (case-insensitive
    duplicates are rejected). ``keywords`` optionally maps a category to
    its hint words; without it, the category name's own words are used.

    With an LLM available, the model picks the label and a 0-1 confidence
    and returns them as JSON; an unparsable answer, a label outside the
    list, or any LLM error falls back to the deterministic offline
    keyword scorer, so the tool always returns a usable result. The
    returned dict is ``{"label", "confidence", "scores", "method"}``,
    where ``scores`` are the offline keyword hit counts per category
    (also in LLM mode, as a diagnostic) and ``method`` is ``"llm"`` or
    ``"offline"``. ``label`` is ``None`` with confidence 0.0 when the
    offline scorer finds no keyword hit at all.
    """
    if not categories or not isinstance(categories, list):
        raise ValueError("categories must be a non-empty list")
    cleaned = [str(c).strip() for c in categories]
    if any(not c for c in cleaned):
        raise ValueError("categories must not contain empty labels")
    if len({c.lower() for c in cleaned}) != len(cleaned):
        raise ValueError("categories must be distinct (case-insensitive)")
    if keywords is not None:
        unknown = sorted(set(keywords) - set(cleaned))
        if unknown:
            raise ValueError(f"keywords given for unknown categories: {unknown}")
    text = (text or "")[:MAX_TEXT_CHARS]

    offline = _offline_classify(text, cleaned, keywords)
    if not text.strip():
        return offline

    if llm is not None and llm.available:
        try:
            raw = llm.complete(
                "Classify the text below into exactly one of these "
                f"categories: {', '.join(cleaned)}. Return ONLY a JSON "
                'object like {"label": "<one of the categories>", '
                '"confidence": 0.0-1.0}. Do not add commentary or other '
                "keys.\n\n"
                f"Text:\n{text}",
                system="You are a precise text-classification assistant. "
                "Output only valid JSON, no commentary.",
            )
            parsed = _extract_first_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("model output is not a JSON object")
            label = parsed.get("label")
            match = next(
                (c for c in cleaned if str(label).strip().lower() == c.lower()),
                None,
            )
            confidence = float(parsed.get("confidence"))
            if match is None or not 0.0 <= confidence <= 1.0:
                raise ValueError("model returned an invalid label or confidence")
            return {
                "label": match,
                "confidence": round(confidence, 4),
                "scores": offline["scores"],
                "method": "llm",
            }
        except Exception:
            pass  # any LLM failure falls back to the offline scorer
    return offline


# --------------------------------------------------------------------------
# Sentiment analysis (LLM mode + offline lexicon fallback)
# --------------------------------------------------------------------------

SENTIMENTS = ("positive", "negative", "neutral")

# Small curated English lexicon for the offline scorer. It is a coarse
# signal on purpose: the LLM path handles nuance (sarcasm, mixed feelings,
# domain wording) and the offline path only has to stay deterministic and
# usable in demo mode. Word-boundary matching reuses _term_pattern, so
# "loved" counts for "love" and "bad" never matches "badge".
_POSITIVE_WORDS = [
    "love", "great", "excellent", "amazing", "wonderful", "fantastic",
    "awesome", "good", "happy", "pleased", "satisfied", "delightful",
    "brilliant", "perfect", "enjoy", "recommend", "impressive", "helpful",
    "friendly", "beautiful", "superb", "fast",
]
_NEGATIVE_WORDS = [
    "hate", "terrible", "awful", "horrible", "bad", "worst", "disappointed",
    "disappointing", "poor", "slow", "broken", "useless", "frustrating",
    "annoying", "angry", "unhappy", "dissatisfied", "waste", "rude",
    "overpriced", "buggy",
]

# A lexicon hit preceded (directly, or with one word in between) by a
# negation flips polarity: "not good" counts as negative, "not bad" as
# positive. The "n't" alternative has no leading \b on purpose: inside
# "wasn't" the n follows a word character, so \b never matches there.
_NEGATION_RE = r"(?:\bnot\b|\bnever\b|\bno\b|n't)\s+(?:\w+\s+)?"


def _lexicon_hits(text: str, terms: list[str]) -> tuple[int, int]:
    """Count (plain, negated) occurrences of ``terms`` in ``text``.

    ``plain`` counts every word-boundary hit; ``negated`` counts the
    subset preceded by a negation word. Each occurrence is counted at
    most once in either bucket.
    """
    lowered = text.lower()
    plain = 0
    negated = 0
    for term in terms:
        plain += len(re.findall(_term_pattern(term), lowered))
        negated += len(re.findall(_NEGATION_RE + _term_pattern(term), lowered))
    return plain, negated


def _offline_sentiment(text: str) -> dict:
    """Score positive vs negative lexicon hits; ties and empty texts are neutral.

    Returns ``{"sentiment", "confidence", "scores", "method"}`` where
    ``scores`` are the effective hit counts after negation flipping and
    ``confidence`` is the winner's share of all hits (0.5 on a tie,
    0.0 when nothing matched at all).
    """
    pos_plain, pos_negated = _lexicon_hits(text, _POSITIVE_WORDS)
    neg_plain, neg_negated = _lexicon_hits(text, _NEGATIVE_WORDS)
    positive = pos_plain - pos_negated + neg_negated
    negative = neg_plain - neg_negated + pos_negated
    scores = {"positive": positive, "negative": negative}
    total = positive + negative
    if total == 0:
        return {
            "sentiment": "neutral",
            "confidence": 0.0,
            "scores": scores,
            "method": "offline",
        }
    if positive == negative:
        return {
            "sentiment": "neutral",
            "confidence": 0.5,
            "scores": scores,
            "method": "offline",
        }
    sentiment = "positive" if positive > negative else "negative"
    return {
        "sentiment": sentiment,
        "confidence": round(max(positive, negative) / total, 4),
        "scores": scores,
        "method": "offline",
    }


def sentiment_text(text: str, llm=None) -> dict:
    """Classify the sentiment of a text as positive / negative / neutral.

    With an LLM available, the model picks the sentiment and a 0-1
    confidence and returns them as JSON; an unparsable answer, a label
    outside positive/negative/neutral, an out-of-range confidence, or
    any LLM error falls back to the deterministic offline lexicon
    scorer, so the tool always returns a usable result. The returned
    dict is ``{"sentiment", "confidence", "scores", "method"}``, where
    ``scores`` are the offline lexicon hit counts (also in LLM mode,
    as a diagnostic) and ``method`` is ``"llm"`` or ``"offline"``.
    Empty text never reaches the LLM: it is neutral with confidence 0.0.
    """
    text = (text or "")[:MAX_TEXT_CHARS]

    offline = _offline_sentiment(text)
    if not text.strip():
        return offline

    if llm is not None and llm.available:
        try:
            raw = llm.complete(
                "Classify the sentiment of the text below as exactly one "
                'of "positive", "negative" or "neutral". Return ONLY a '
                'JSON object like {"sentiment": "<one of the three>", '
                '"confidence": 0.0-1.0}. Do not add commentary or other '
                "keys.\n\n"
                f"Text:\n{text}",
                system="You are a precise sentiment-analysis assistant. "
                "Output only valid JSON, no commentary.",
            )
            parsed = _extract_first_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("model output is not a JSON object")
            sentiment = str(parsed.get("sentiment") or "").strip().lower()
            confidence = float(parsed.get("confidence"))
            if sentiment not in SENTIMENTS or not 0.0 <= confidence <= 1.0:
                raise ValueError("model returned an invalid sentiment or confidence")
            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 4),
                "scores": offline["scores"],
                "method": "llm",
            }
        except Exception:
            pass  # any LLM failure falls back to the offline scorer
    return offline
