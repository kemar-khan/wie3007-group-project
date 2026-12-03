# LLM Feature Extraction Prompt (Member C)

**Script:** `src/extract_features.py` | **Output:** `data/processed/customers_features.csv`
**Chat LLM used:** Claude | **Date:** 3/12/2026

## What the LLM sees (and does not see)
- Only the **unique `feedback_text` messages** (418 of them), each with a neutral id (`M001`...).
- **Never** `churn`, `customer_id` or any other column, so the features come from the text alone (no label leakage).
- Each message is labelled once; the label is copied to every customer with that same message, so identical text always gets identical features.

## Steps
1. `python src/extract_features.py clean` -> `data/processed/customers_clean.csv`
2. `python src/extract_features.py export` -> `data/processed/llm/batch_<k>_prompt.txt` (70 messages each)
3. Open a **new chat**, paste the whole of `batch_1_prompt.txt`, save the reply (the JSON list) as `data/processed/llm/batch_1_labels.json`. Repeat for every batch, same chat model, same prompt.
4. `python src/extract_features.py merge` -> validates every reply (all ids present, allowed values, score in [-1, 1]) and saves `customers_features.csv`. If it reports a problem, fix that entry or ask the LLM again for that batch.

## Output columns
| Column | Values |
|---|---|
| `sentiment_score` | -1.0 to 1.0 |
| `sentiment_label` | negative / neutral / positive |
| `complaint_category` | network / billing / service / price / none |
| `risk_level` | low / medium / high (likelihood to leave, judged from text only) |

## Prompt (exact text, `PROMPT` in `src/extract_features.py`)
```
You label customer feedback messages from subscribers of a Malaysian mobile/internet provider.
Judge each message ONLY from its own text. For every message return one JSON object:
{"id": "<message id>",
  "sentiment_score": <number from -1.0 (very negative) to 1.0 (very positive)>,
  "sentiment_label": "negative" | "neutral" | "positive",
  "complaint_category": "network" | "billing" | "service" | "price" | "none",
  "risk_level": "low" | "medium" | "high"}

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
```
`{n}` and `{messages}` are filled in by the script for each batch.
