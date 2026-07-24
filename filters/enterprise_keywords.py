"""
Enterprise-relevance scoring for toucan_1_5m trajectories.

Keeps tool-use examples relevant to enterprise use cases (database operations,
data analysis, AI/ML, financial services, time/calendar) and drops general
consumer tasks (weather, browser automation, gaming, social media, ...).

Scoring is transparent substring matching over a per-example "scoring text"
built by the caller (see scoring_text_from_record): the user question, the
assistant narration, the tool NAMES actually called, and their arguments.
We deliberately do NOT score over the full available-tool catalog (48 tools per
toucan example) since that reflects what *could* be used, not the task itself.

    score = (#distinct enterprise categories matched) * CATEGORY_BONUS
          + (#enterprise keyword hits)
          - (#general keyword hits) * GENERAL_PENALTY

Edit the keyword lists / weights below, then re-run 01_prepare_data.py --overwrite.
"""

import json
import re

# --- Enterprise categories to KEEP (edit freely) ----------------------------
ENTERPRISE_KEYWORDS = {
    "database": [
        "sql", "postgres", "postgresql", "mysql", "sqlite", "mariadb",
        "mongodb", "database", "db query", "schema", "table", "join",
        "index", "stored procedure", "snowflake", "bigquery", "redshift",
        "oracle", "nosql", "primary key", "foreign key", "select * from",
        "insert into", "update set", "delete from", "create table", "query",
    ],
    "data_analysis": [
        "pandas", "dataframe", "numpy", "csv", "excel", "spreadsheet",
        "aggregate", "groupby", "pivot", "statistics", "correlation",
        "regression", "analytics", "etl", "data pipeline", "data cleaning",
        "visualization", "matplotlib", "seaborn", "histogram", "quantile",
        "descriptive statistics", "outlier", "report",
    ],
    "ai_ml": [
        "machine learning", "deep learning", "scikit-learn", "sklearn",
        "tensorflow", "pytorch", "xgboost", "lightgbm", "train a model",
        "training set", "inference", "embedding", "classifier", "clustering",
        "hyperparameter", "feature engineering", "neural network",
        "prediction", "fine-tune", "llm", "vector search",
    ],
    "financial": [
        "invoice", "payment", "transaction", "ledger", "accounting",
        "balance sheet", "revenue", "stock price", "portfolio", "currency",
        "exchange rate", "tax", "budget", "forecast", "roi", "profit",
        "expense", "financial", "banking", "loan", "interest rate",
        "billing", "credit", "audit", "stock", "market",
    ],
    "time_calendar": [
        "calendar", "schedule", "appointment", "meeting", "datetime",
        "timezone", "timestamp", "cron", "reminder", "due date", "deadline",
        "recurring event", "availability", "book a slot", "ical", "rrule",
        "working hours", "business days",
    ],
}

# --- General-purpose categories to DOWN-WEIGHT (edit freely) -----------------
GENERAL_KEYWORDS = [
    # weather
    "weather", "temperature forecast", "humidity", "precipitation", "wind speed",
    # browser automation / web surfing
    "browser automation", "selenium", "playwright", "click the button",
    "navigate to url", "scroll down", "web browsing", "screenshot of page",
    # gaming
    "video game", "gaming", "steam", "minecraft", "playstation", "xbox",
    "leaderboard", "hero", "dota", "pokemon", "match history", "opendota",
    # social media
    "twitter", "tweet", "instagram", "tiktok", "facebook", "reddit",
    "social media", "hashtag", "follower count", "youtube video", "subreddit",
    # misc consumer
    "movie recommendation", "recipe", "horoscope", "song lyrics",
    "sports score", "celebrity", "restaurant booking", "anime",
]

CATEGORY_BONUS = 3       # reward per *distinct* enterprise category hit
GENERAL_PENALTY = 2      # penalty per general-purpose keyword hit


def _compile(words):
    return [re.compile(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])") for w in words]


_ENT = {cat: _compile(ws) for cat, ws in ENTERPRISE_KEYWORDS.items()}
_GEN = _compile(GENERAL_KEYWORDS)


def score_text(text: str):
    """Return (score, matched_categories) for a scoring string."""
    text = text.lower()
    matched = []
    ent_hits = 0
    for cat, patterns in _ENT.items():
        cat_hit = False
        for pat in patterns:
            if pat.search(text):
                ent_hits += 1
                cat_hit = True
        if cat_hit:
            matched.append(cat)
    gen_hits = sum(1 for pat in _GEN if pat.search(text))
    score = len(matched) * CATEGORY_BONUS + ent_hits - gen_hits * GENERAL_PENALTY
    return score, matched


def scoring_text_from_record(rec: dict) -> str:
    """Build the scoring string from a RAW ADP record (messages + tool_calls).

    Uses the user/assistant text, the names of tools actually called, and their
    arguments — not the full available-tool catalog.
    """
    parts = []
    for m in rec.get("messages", []):
        role = m.get("role")
        if role in ("user", "assistant"):
            if m.get("content"):
                parts.append(str(m["content"]))
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", tc)
            if fn.get("name"):
                parts.append(str(fn["name"]).replace("-", " ").replace("_", " "))
            args = fn.get("arguments")
            if args:
                parts.append(args if isinstance(args, str) else json.dumps(args))
    return "\n".join(parts)
