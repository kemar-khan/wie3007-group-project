"""Customer churn dataset generator (Member B).

Two stages:
  1. Simulate customer numbers/categories in Python with an explicit churn rule
     (so the patterns are realistic and we control them).
  2. Generate a short customer feedback text per customer with GenAI (LLM), or with
     the built-in templates when no API key is available.

IMPORTANT (avoid data leakage): the feedback text is written from the customer's
situation (topic + satisfaction), NEVER from the churn label. Member C later extracts
sentiment/risk features from the text without seeing the label.

Usage (from the repo root, venv active):
    python src/generate_data.py                       # templates, no API needed
    python src/generate_data.py --bank data/text_bank.json   # messages written by a chat LLM
    python src/generate_data.py --llm                 # use Gemini (needs GEMINI_API_KEY)
    python src/generate_data.py --n 1500 --seed 42

Output: data/raw/customers_raw.csv
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_CHURN_RATE = 0.28
REGIONS = ["Klang Valley", "Penang", "Johor", "Sabah/Sarawak", "East Coast", "Perak/Kedah"]
REGION_P = [0.38, 0.14, 0.14, 0.12, 0.10, 0.12]
PLANS = {"Basic": (45, 8), "Standard": (80, 12), "Premium": (130, 18)}  # (mean RM, sd)
PAYMENTS = ["Auto-debit", "Credit card", "E-wallet", "Online banking", "Cash/Counter"]
PAY_P = [0.28, 0.22, 0.20, 0.20, 0.10]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_numeric(n, rng):
    df = pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(1, n + 1)]})
    df["age"] = np.clip(rng.normal(36, 12, n), 18, 80).round().astype(int)
    df["region"] = rng.choice(REGIONS, n, p=REGION_P)
    df["contract_type"] = rng.choice(["Month-to-month", "12 months", "24 months"], n, p=[0.50, 0.30, 0.20])
    df["plan_type"] = rng.choice(list(PLANS), n, p=[0.35, 0.45, 0.20])

    # Tenure: month-to-month customers tend to be newer.
    tenure = rng.gamma(2.2, 14, n)
    tenure = np.where(df["contract_type"] == "Month-to-month", tenure * 0.7, tenure * 1.2)
    df["tenure_months"] = np.clip(tenure.round(), 1, 72).astype(int)

    mean_sd = df["plan_type"].map(PLANS)
    df["monthly_charge_rm"] = np.clip(
        [rng.normal(m, s) for m, s in mean_sd], 20, 250).round(2)
    df["data_usage_gb"] = np.clip(
        rng.gamma(3, 1, n) * df["plan_type"].map({"Basic": 4, "Standard": 9, "Premium": 16}), 0.5, 250).round(1)
    df["num_addon_services"] = rng.poisson(1.2, n).clip(0, 5)
    df["has_discount"] = rng.binomial(1, 0.25, n)
    df["payment_method"] = rng.choice(PAYMENTS, n, p=PAY_P)

    # Service problems in the last 6 months (more likely for some regions / low tenure).
    rural = df["region"].isin(["Sabah/Sarawak", "East Coast"]).astype(int)
    df["network_issues_6m"] = rng.poisson(0.6 + 0.8 * rural, n).clip(0, 8)
    df["num_support_calls_6m"] = rng.poisson(0.8 + 0.5 * df["network_issues_6m"], n).clip(0, 12)
    late_rate = 0.3 + 0.5 * (df["payment_method"] == "Cash/Counter") - 0.2 * (df["payment_method"] == "Auto-debit")
    df["num_late_payments_6m"] = rng.poisson(late_rate.clip(0.05), n).clip(0, 6)
    return df


def add_latent_and_topic(df, rng):
    """Latent satisfaction (-1..1-ish) and the main thing customers talk about."""
    n = len(df)
    sat = (0.5
           - 0.12 * df["num_support_calls_6m"]
           - 0.15 * df["network_issues_6m"]
           - 0.004 * (df["monthly_charge_rm"] - df.groupby("plan_type")["monthly_charge_rm"].transform("mean"))
           + 0.15 * df["has_discount"]
           + rng.normal(0, 0.35, n))
    df["_satisfaction"] = sat.clip(-1.5, 1.5)

    def pick_topic(row):
        w = {"network": 1 + 2 * row["network_issues_6m"],
             "billing": 1 + 1.5 * row["num_late_payments_6m"] + (row["monthly_charge_rm"] > 110) * 2,
             "service": 1 + 1.5 * row["num_support_calls_6m"],
             "price": 1 + (row["monthly_charge_rm"] > 90) * 2 - row["has_discount"],
             "general": 3}
        keys = list(w)
        p = np.array([max(w[k], 0.1) for k in keys], dtype=float)
        return rng.choice(keys, p=p / p.sum())

    df["_topic"] = df.apply(pick_topic, axis=1)
    return df


def simulate_churn(df, rng, target=TARGET_CHURN_RATE):
    """Churn from a logistic rule + noise, with the intercept tuned to hit the target rate."""
    z = (1.1 * (df["contract_type"] == "Month-to-month")
         - 0.8 * (df["contract_type"] == "24 months")
         - 0.035 * df["tenure_months"]
         + 0.012 * (df["monthly_charge_rm"] - 80)
         + 0.22 * df["num_support_calls_6m"]
         + 0.30 * df["num_late_payments_6m"]
         + 0.18 * df["network_issues_6m"]
         - 0.45 * df["has_discount"]
         - 0.15 * df["num_addon_services"]
         - 0.35 * (df["payment_method"] == "Auto-debit")
         - 1.1 * df["_satisfaction"]
         + rng.normal(0, 0.6, len(df)))
    lo, hi = -10, 10
    for _ in range(60):  # bisection on the intercept
        mid = (lo + hi) / 2
        if sigmoid(z + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    p = sigmoid(z + (lo + hi) / 2)
    df["churn"] = rng.binomial(1, p)
    return df


# ---------- Text generation ----------
OPENERS = {
    "pos": ["Pretty happy overall.", "No major complaints so far.", "Service has been good.", "Quite satisfied with the plan."],
    "neu": ["It is okay, nothing special.", "Average experience so far.", "Mixed feelings about the service.", "Not bad but not great."],
    "neg": ["Really disappointed lately.", "I am getting frustrated.", "This has not been a good experience.", "Honestly thinking of leaving."],
}
BODY = {
    "network": {"pos": "Coverage at home is stable and speeds are fine.",
                "neu": "Signal drops once in a while but it recovers.",
                "neg": "The network keeps dropping and the speed is terrible in my area."},
    "billing": {"pos": "Bills are clear and I always know what I pay.",
                "neu": "The bill had a few charges I had to double check.",
                "neg": "I was charged wrongly again and nobody has fixed it."},
    "service": {"pos": "The support team helped me quickly last time.",
                "neu": "Support answered eventually, took a couple of tries.",
                "neg": "I called support several times and the problem is still not solved."},
    "price": {"pos": "Good value for what I get.",
              "neu": "The price is fair but I see cheaper plans around.",
              "neg": "The monthly price is too high compared to competitors."},
    "general": {"pos": "I use it daily and it does the job.",
                "neu": "I use it mostly for work and social media.",
                "neg": "I do not feel the plan is worth keeping."},
}


def template_feedback(df, rng, bank=None):
    """Feedback text per customer. With `bank` (JSON written by a chat LLM, see
    docs/DATASET_SPEC.md) messages are sampled from bank[topic][tone]; otherwise the
    built-in templates are used."""
    out = []
    for sat, topic in zip(df["_satisfaction"], df["_topic"]):
        s = sat + rng.normal(0, 0.3)
        tone = "pos" if s > 0.35 else ("neg" if s < -0.15 else "neu")
        options = bank.get(topic, {}).get(tone) if bank else None
        if options:
            out.append(str(rng.choice(options)))
        else:
            out.append(f"{rng.choice(OPENERS[tone])} {BODY[topic][tone]}")
    return out


def describe(row):
    tone = ("very unhappy" if row["_satisfaction"] < -0.6 else "unhappy" if row["_satisfaction"] < -0.1
            else "neutral" if row["_satisfaction"] < 0.4 else "happy")
    return (f"id={row['customer_id']}; mood={tone}; main_topic={row['_topic']}; "
            f"tenure={row['tenure_months']} months; plan={row['plan_type']}; "
            f"monthly_charge=RM{row['monthly_charge_rm']}; support_calls={row['num_support_calls_6m']}; "
            f"network_issues={row['network_issues_6m']}")


PROMPT = """You write short, realistic feedback messages from Malaysian mobile/internet subscribers.
For each customer below, write ONE message of 1-2 sentences in the customer's own voice, matching
their mood and main topic. Vary the wording and length, use everyday language (light Manglish is ok),
and do NOT mention cancelling, switching provider or the words 'churn' unless the mood is 'very unhappy'
and it fits naturally.
Return ONLY a JSON list of objects: [{{"id": "...", "text": "..."}}]

Customers:
{customers}
"""


def llm_feedback(df, batch_size=20, model=None):
    """Gemini via google-genai. UNTESTED in this repo: check the model name and install
    with `pip install google-genai`. Falls back to templates for any batch that fails."""
    from google import genai  # noqa: WPS433

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    texts = {}
    for i in range(0, len(df), batch_size):
        chunk = df.iloc[i:i + batch_size]
        prompt = PROMPT.format(customers="\n".join(describe(r) for _, r in chunk.iterrows()))
        try:
            resp = client.models.generate_content(model=model, contents=prompt)
            raw = re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.M).strip()
            for item in json.loads(raw):
                texts[item["id"]] = item["text"].strip()
        except Exception as exc:  # keep going, template fallback below
            print(f"batch {i} failed: {exc}")
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llm", action="store_true", help="generate feedback text with Gemini")
    ap.add_argument("--bank", help="JSON message bank written by a chat LLM (no API key needed)")
    ap.add_argument("--out", default="data/raw/customers_raw.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = simulate_numeric(args.n, rng)
    df = add_latent_and_topic(df, rng)
    df = simulate_churn(df, rng)

    bank = json.load(open(args.bank, encoding="utf-8")) if args.bank else None
    fallback = template_feedback(df, rng, bank)
    if args.llm:
        got = llm_feedback(df)
        df["feedback_text"] = [got.get(cid, fb) for cid, fb in zip(df["customer_id"], fallback)]
        df["text_source"] = ["llm" if cid in got else "template" for cid in df["customer_id"]]
    else:
        df["feedback_text"] = fallback
        df["text_source"] = "llm_bank" if bank else "template"

    # Add a little realistic mess so cleaning is a real step (about 3% missing in two columns).
    for col in ["data_usage_gb", "age"]:
        df.loc[rng.random(len(df)) < 0.03, col] = np.nan

    final = df.drop(columns=["_satisfaction", "_topic"])  # hidden helpers must not leak
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.out, index=False)

    print(f"Saved {len(final)} rows to {args.out}")
    print(f"Churn rate: {final['churn'].mean():.1%}")
    print(final.isna().sum()[final.isna().sum() > 0].to_string())
    print(final.groupby("contract_type")["churn"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
