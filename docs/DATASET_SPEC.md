# Dataset Spec: Customer Churn (Telco / Subscription)

**Owner:** Member B (generation, EDA) | **Feature extraction:** Member C
**Target:** `churn` (1 = customer left, 0 = stayed) | **Size:** 1,500 rows (minimum required: 1,000)
**Files:** raw -> `data/raw/customers_raw.csv`, processed -> `data/processed/customers_features.csv`

## How B creates the dataset (3 steps)

1. **Simulate the numbers and categories in Python** with `src/generate_data.py`. Churn comes from an explicit rule (a logistic formula with noise), so patterns are realistic and explainable in the report.
2. **Use GenAI to write the text.** For each customer an LLM writes a 1-2 sentence feedback message from the customer's situation (mood + main topic). Run with `--llm`, or without it to use the built-in templates (fallback / testing).
3. **Validate** (checklist below), push to your branch, open a PR into `main`.

Use GenAI for the design too: ask an LLM for realistic ranges and relationships for a Malaysian telco, adjust the constants in the script, and log it in `docs/ai_usage_log.md`.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `customer_id` | text | Unique ID (C00001...) |
| `age` | int | 18-80 (about 3% missing on purpose) |
| `region` | category | Klang Valley, Penang, Johor, Sabah/Sarawak, East Coast, Perak/Kedah |
| `contract_type` | category | Month-to-month, 12 months, 24 months |
| `plan_type` | category | Basic, Standard, Premium |
| `tenure_months` | int | 1-72 |
| `monthly_charge_rm` | float | Depends on plan |
| `data_usage_gb` | float | About 3% missing on purpose |
| `num_addon_services` | int | 0-5 |
| `has_discount` | 0/1 | |
| `payment_method` | category | Auto-debit, Credit card, E-wallet, Online banking, Cash/Counter |
| `network_issues_6m` | int | Reported network problems, last 6 months |
| `num_support_calls_6m` | int | |
| `num_late_payments_6m` | int | |
| `feedback_text` | text | LLM-written customer message |
| `text_source` | text | `llm` or `template` (for the AI disclosure) |
| `churn` | 0/1 | **Target** |

**Hidden helpers** (`_satisfaction`, `_topic`) steer the text and churn, then are dropped. They are never saved.

## Rules to avoid data leakage (important for marks)
- **Never give the LLM the churn label** when writing the text. The text is written from the customer's mood and topic, not from the outcome. Otherwise the text predicts churn perfectly and every model scores about 100%, which makes the comparison meaningless.
- **Member C also extracts features from the text only**, never with the label visible.
- Do not create features from `churn` or from anything computed after churn.

## Member C: features to extract from `feedback_text`
Use an LLM or SLM with a fixed prompt. Ask for strict JSON, save the prompts in `docs/`:

| New column | Values |
|---|---|
| `sentiment_score` | -1.0 to 1.0 |
| `sentiment_label` | negative / neutral / positive |
| `complaint_category` | network / billing / service / price / none |
| `risk_level` | low / medium / high (the customer's likelihood to leave, judged from text only) |

Then clean (fill the missing `age` and `data_usage_gb`, e.g. with the median), encode the categories, and save `data/processed/customers_features.csv`.

## Validation checklist (B, before the PR)
- [ ] At least 1,000 rows, no duplicate `customer_id`
- [ ] Churn rate about 25-30% (not 50/50, not under 10%)
- [ ] Sensible relationships: month-to-month churns more than 24-month; long tenure churns less
- [ ] Text-only model is not near-perfect (quick check: TF-IDF + Logistic Regression AUC should be well below 0.9)
- [ ] A few `feedback_text` samples read like real customers; wording varies
- [ ] `--llm` run: check how many rows have `text_source = llm` (any failed batches fall back to templates)
- [ ] AI usage logged in `docs/ai_usage_log.md` (tool, purpose, prompt)

## Handoff
1. **B pushes a first version quickly (within 1-2 days)**, even the template version, so C can start testing prompts. A better LLM version can replace it later with the same columns.
2. Do not rename columns after the first push without telling C and the leader.
3. Fix the random seed (`--seed 42`) so everyone gets the same file from the same script.

## Option without an API key: LLM message bank (chat only)
No API needed. Use any chat LLM (Gemini, ChatGPT, Claude) to write a **bank of messages**, then the script samples from it. This is GenAI-generated text, so log the prompt and the model in `docs/ai_usage_log.md`.

1. Paste this prompt into the chat LLM (repeat or ask "continue" until all 15 groups are filled):

```
You write short, realistic feedback messages from Malaysian mobile/internet subscribers.
Create a JSON object with this exact structure:
{"network": {"pos": [...], "neu": [...], "neg": [...]},
 "billing": {...}, "service": {...}, "price": {...}, "general": {...}}
- Topics: network (coverage/speed), billing (charges/bills), service (customer support),
  price (value for money), general (everyday usage).
- Tones: pos = happy, neu = mixed/average, neg = unhappy.
- Write 30 DIFFERENT messages for each topic and tone (450 in total).
- Each message is 1-2 sentences in the customer's own voice. Vary the length, wording and
  style; everyday language, light Manglish is ok.
- Do NOT mention "churn". Only 'neg' messages may hint at leaving or switching provider,
  and only in about 1 of 4 of them.
- Return ONLY valid JSON, no explanation.
```
2. Save the answer as `data/text_bank.json`. Check that it is valid JSON (open it in VS Code; red errors mean a problem) and that every topic has all three tones.
3. Generate:
```
python src/generate_data.py --bank data/text_bank.json
```
`text_source` will say `llm_bank`. 30 messages per group is a minimum; more messages per group means more varied text, and the same message may appear several times across 1,500 rows, which is fine for this project.
