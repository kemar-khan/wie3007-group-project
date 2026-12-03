"""Member C: clean the raw churn dataset, then add LLM features from the feedback text.

Step 1  clean   raw -> data/processed/customers_clean.csv
  - check the expected columns, duplicate customer IDs and the target values
  - fill missing `age` / `data_usage_gb` with the median, store `age` as int
  - trim whitespace in text/category columns and check categories are valid
  - `churn` is only checked and passed through, never used to clean anything

Step 2  export  write the UNIQUE feedback messages (text only, no churn, no other
                columns) into ready-to-paste prompt files for a chat LLM:
                data/processed/llm/batch_<k>_prompt.txt
        (manual) paste each prompt file into the chat LLM and save its JSON reply as
                data/processed/llm/batch_<k>_labels.json
Step 3  merge   validate the replies, map labels back to all rows by message, and save
                data/processed/customers_features.csv

Usage (from the repo root, venv active):
    python src/extract_features.py clean
    python src/extract_features.py export
    python src/extract_features.py merge
The prompt is documented in docs/llm_feature_prompt.md.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

TARGET = "churn"
EXPECTED_COLS = [
    "customer_id", "age", "region", "contract_type", "plan_type", "tenure_months",
    "monthly_charge_rm", "data_usage_gb", "num_addon_services", "has_discount",
    "payment_method", "network_issues_6m", "num_support_calls_6m",
    "num_late_payments_6m", "churn", "feedback_text", "text_source",
]
VALID_CATEGORIES = {
    "region": {"Klang Valley", "Penang", "Johor", "Sabah/Sarawak", "East Coast", "Perak/Kedah"},
    "contract_type": {"Month-to-month", "12 months", "24 months"},
    "plan_type": {"Basic", "Standard", "Premium"},
    "payment_method": {"Auto-debit", "Credit card", "E-wallet", "Online banking", "Cash/Counter"},
}
MEDIAN_FILL_COLS = ["age", "data_usage_gb"]
TEXT_COLS = ["customer_id", "region", "contract_type", "plan_type", "payment_method",
             "feedback_text", "text_source"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw dataset. Raises ValueError on bad input."""
    df = df.copy()

    missing_cols = set(EXPECTED_COLS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {sorted(missing_cols)}")

    for col in TEXT_COLS:
        df[col] = df[col].astype("string").str.strip()

    dupes = df["customer_id"].duplicated().sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate customer_id values")

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(f"`{TARGET}` must be 0/1 with no missing values")

    for col, allowed in VALID_CATEGORIES.items():
        bad = set(df[col].dropna().unique()) - allowed
        if bad:
            raise ValueError(f"Unexpected values in {col}: {sorted(bad)}")

    if (df["feedback_text"].isna() | (df["feedback_text"] == "")).any():
        raise ValueError("Empty feedback_text found")

    # Median fill. Note for the report: the median is taken over the whole dataset
    # (as the spec asks), so test rows have a tiny influence on it. Models can still
    # impute again inside their own pipeline after the shared split.
    for col in MEDIAN_FILL_COLS:
        df[col] = df[col].fillna(df[col].median())
    df["age"] = df["age"].round().astype(int)

    remaining = df.drop(columns=[TARGET]).isna().sum()
    if remaining.any():
        raise ValueError(f"Still missing after cleaning:\n{remaining[remaining > 0]}")
    return df


RAW_PATH = "data/raw/customers_raw.csv"
CLEAN_PATH = "data/processed/customers_clean.csv"
FEATURES_PATH = "data/processed/customers_features.csv"
LLM_DIR = Path("data/processed/llm")
MESSAGES_PATH = LLM_DIR / "messages.csv"
BATCH_SIZE = 70  # small enough for one chat reply

SENTIMENT_LABELS = {"negative", "neutral", "positive"}
COMPLAINT_CATEGORIES = {"network", "billing", "service", "price", "none"}
RISK_LEVELS = {"low", "medium", "high"}
FEATURE_COLS = ["sentiment_score", "sentiment_label", "complaint_category", "risk_level"]

PROMPT = """You label customer feedback messages from subscribers of a Malaysian mobile/internet provider.
Judge each message ONLY from its own text. For every message return one JSON object:
{{"id": "<message id>",
  "sentiment_score": <number from -1.0 (very negative) to 1.0 (very positive)>,
  "sentiment_label": "negative" | "neutral" | "positive",
  "complaint_category": "network" | "billing" | "service" | "price" | "none",
  "risk_level": "low" | "medium" | "high"}}

Definitions:
- complaint_category: the main problem the customer complains about.
  network = coverage, signal, speed; billing = charges, bills, payments;
  service = customer support, staff, repairs; price = value for money, too expensive;
  none = no complaint (praise or neutral everyday usage).
- risk_level: how likely this customer is to leave the provider, judged ONLY from the text.
  high = clearly unhappy or mentions leaving/switching; medium = some dissatisfaction;
  low = satisfied or neutral.
- Use the same rules for every message. Keep sentiment_label consistent with sentiment_score.

Return ONLY a valid JSON list with exactly {n} objects, one per message, in the same order.
No explanation, no markdown.

Messages:
{messages}
"""


def cmd_clean(args):
    raw = pd.read_csv(args.raw)
    print(f"Loaded {len(raw)} rows from {args.raw}")
    print("Missing before:", raw.isna().sum()[raw.isna().sum() > 0].to_dict())
    print("Medians used:", {c: raw[c].median() for c in MEDIAN_FILL_COLS})

    df = clean(raw)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Missing after: {int(df.isna().sum().sum())}")
    print(f"Unique feedback messages: {df['feedback_text'].nunique()}")
    print(f"Churn rate (unchanged): {df[TARGET].mean():.1%}")
    print(f"Saved {len(df)} rows to {args.out}")


def cmd_export(args):
    """Write the unique messages (text only) into prompt files for a chat LLM."""
    df = pd.read_csv(args.clean)
    texts = sorted(df["feedback_text"].unique())  # sorted -> same ids every run
    msgs = pd.DataFrame({"id": [f"M{i:03d}" for i in range(1, len(texts) + 1)],
                         "feedback_text": texts})
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    msgs.to_csv(MESSAGES_PATH, index=False)

    n_batches = 0
    for k, start in enumerate(range(0, len(msgs), args.batch_size), start=1):
        chunk = msgs.iloc[start:start + args.batch_size]
        lines = "\n".join(f"{r.id}: {r.feedback_text}" for r in chunk.itertuples())
        prompt = PROMPT.format(n=len(chunk), messages=lines)
        (LLM_DIR / f"batch_{k}_prompt.txt").write_text(prompt, encoding="utf-8")
        n_batches = k
    print(f"{len(msgs)} unique messages -> {MESSAGES_PATH}")
    print(f"Wrote {n_batches} prompt files to {LLM_DIR}/batch_<k>_prompt.txt")
    print(f"Paste each one into the chat LLM and save its reply as {LLM_DIR}/batch_<k>_labels.json")


def parse_reply(path: Path) -> list:
    """Read one saved chat reply, tolerating ```json fences or text around the list."""
    raw = path.read_text(encoding="utf-8").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"{path.name}: no JSON list found")
    return json.loads(raw[start:end + 1])


def validate_labels(labels: pd.DataFrame, msgs: pd.DataFrame) -> list:
    """Return a list of problems (empty list = all good)."""
    problems = []
    expected, got = set(msgs["id"]), set(labels["id"])
    if expected - got:
        problems.append(f"missing ids: {sorted(expected - got)}")
    if got - expected:
        problems.append(f"unknown ids: {sorted(got - expected)}")
    dupes = labels["id"][labels["id"].duplicated()].tolist()
    if dupes:
        problems.append(f"duplicate ids: {dupes}")

    score = pd.to_numeric(labels["sentiment_score"], errors="coerce")
    bad = labels.loc[score.isna() | ~score.between(-1, 1), "id"].tolist()
    if bad:
        problems.append(f"sentiment_score not a number in [-1, 1]: {bad}")
    for col, allowed in [("sentiment_label", SENTIMENT_LABELS),
                         ("complaint_category", COMPLAINT_CATEGORIES),
                         ("risk_level", RISK_LEVELS)]:
        bad = labels.loc[~labels[col].isin(allowed), ["id", col]].values.tolist()
        if bad:
            problems.append(f"invalid {col}: {bad}")
    return problems


def cmd_merge(args):
    """Validate the chat replies, map them back to every row, save the features file."""
    msgs = pd.read_csv(MESSAGES_PATH)
    files = sorted(LLM_DIR.glob("batch_*_labels.json"),
                   key=lambda p: int(re.search(r"batch_(\d+)_", p.name).group(1)))
    if not files:
        raise SystemExit(f"No reply files found in {LLM_DIR} (batch_<k>_labels.json)")

    rows = []
    for f in files:
        items = parse_reply(f)
        print(f"{f.name}: {len(items)} labels")
        rows.extend(items)
    labels = pd.DataFrame(rows)
    missing_cols = set(["id"] + FEATURE_COLS) - set(labels.columns)
    if missing_cols:
        raise SystemExit(f"Replies are missing keys: {sorted(missing_cols)}")
    labels = labels[["id"] + FEATURE_COLS].copy()
    for col in ["id", "sentiment_label", "complaint_category", "risk_level"]:
        labels[col] = labels[col].astype(str).str.strip().str.lower()
    labels["id"] = labels["id"].str.upper()

    problems = validate_labels(labels, msgs)
    if problems:
        raise SystemExit("Fix these in the reply files (or ask the LLM again), then rerun:\n- "
                         + "\n- ".join(problems))
    labels["sentiment_score"] = labels["sentiment_score"].astype(float).round(2)

    # Soft check: label should agree with the sign of the score.
    clash = labels[((labels["sentiment_label"] == "positive") & (labels["sentiment_score"] < 0))
                   | ((labels["sentiment_label"] == "negative") & (labels["sentiment_score"] > 0))]
    if len(clash):
        print(f"WARNING: {len(clash)} messages where label and score disagree: {clash['id'].tolist()}")

    text_labels = msgs.merge(labels, on="id").drop(columns="id")
    df = pd.read_csv(args.clean)
    out = df.merge(text_labels, on="feedback_text", how="left", validate="many_to_one")
    if out[FEATURE_COLS].isna().any().any():
        raise SystemExit("Some rows got no labels; rerun export and redo the batches.")
    out.to_csv(args.out, index=False)

    print(f"\nSaved {len(out)} rows x {out.shape[1]} cols to {args.out}")
    for col in ["sentiment_label", "complaint_category", "risk_level"]:
        print(f"\n{col}:\n{out[col].value_counts().to_string()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("clean", help="clean the raw dataset")
    p.add_argument("--raw", default=RAW_PATH)
    p.add_argument("--out", default=CLEAN_PATH)
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("export", help="write chat-LLM prompt files for the unique messages")
    p.add_argument("--clean", default=CLEAN_PATH)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("merge", help="validate chat-LLM replies and save the features file")
    p.add_argument("--clean", default=CLEAN_PATH)
    p.add_argument("--out", default=FEATURES_PATH)
    p.set_defaults(func=cmd_merge)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
