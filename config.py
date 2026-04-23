GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

MISSING_COLUMN_DROP_THRESHOLD = 80.0
NUMERIC_PARSE_THRESHOLD = 0.95
DATETIME_PARSE_THRESHOLD = 0.90
OUTLIER_IQR_MULTIPLIER = 1.5

NULL_TOKENS = {
    "",
    " ",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "nil",
    "-",
    "--",
    "?",
    "missing",
    "unknown",
}
