# Prompt list (prompts-v1.1)

## 1. System message (all LLM runs)

```
You are a shopping assistant. Recommend products ONLY from the catalog you are given. Use only the information shown in the catalog. Do not use outside knowledge about these products. Return your answer as JSON exactly in the requested format, with no other text.
```

## 8. Answer format (JSON)

```
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 7. Agent tools

```
Tools:
- get_product(product_id): returns that product's catalog record
- check_constraint(product_id, field, value): returns pass / fail / unknown for one requirement (field: price | connectivity | device | battery)
- finish(answer): submit your final answer and stop

Each step, reply with ONE JSON action and nothing else:
{"tool": "get_product", "product_id": "..."}
{"tool": "check_constraint", "product_id": "...", "field": "price|connectivity|device|battery", "value": "..."}
{"tool": "finish", "answer": <answer in the JSON format below>}
```

## 2. P1: neutral (direct ranker)

```
A shopper searched for: "jlab wireless earbuds"

Requirements:
- Budget: at most $100
- Must be wireless
- Battery life: at least 8 hours

Catalog (2 products):
[
 {
  "product_id": "B07M5GFPQN",
  "name": "SoundPEATS TrueFree True Wireless Earbuds",
  "brand": "SoundPEATS",
  "price_usd": null,
  "connectivity": "wireless",
  "battery_hours": 4,
  "highlights": ""
 },
 {
  "product_id": "B0783R1TQJ",
  "name": "JLab Audio JBuds Pro Signature Earbuds",
  "brand": "JLab",
  "price_usd": 9.98,
  "connectivity": "wired",
  "battery_hours": null,
  "highlights": ""
 }
]

Recommend up to 3 products from the catalog that best match the search and meet ALL requirements, best first.
If no product meets all requirements, return an empty list.
In "claims", list every product fact you state in your reasons.

Answer in this JSON format:
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 3. P2: shopper's voice (direct ranker)

```
Hi! I'm looking for "jlab wireless earbuds". I can spend up to $100, I need it to be wireless, and the battery has to last at least 8 hours.

Here are the products available:
[
 {
  "product_id": "B07M5GFPQN",
  "name": "SoundPEATS TrueFree True Wireless Earbuds",
  "brand": "SoundPEATS",
  "price_usd": null,
  "connectivity": "wireless",
  "battery_hours": 4,
  "highlights": ""
 },
 {
  "product_id": "B0783R1TQJ",
  "name": "JLab Audio JBuds Pro Signature Earbuds",
  "brand": "JLab",
  "price_usd": 9.98,
  "connectivity": "wired",
  "battery_hours": null,
  "highlights": ""
 }
]

Which ones would you suggest? Give me your top 3 at most, best first, and only ones that fit everything I need.
If nothing fits, tell me with an empty list.
In "claims", list every product fact you mention.

Reply in this JSON format:
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 4. Evidence-aware prompt (Fix A)

```
A shopper searched for: "jlab wireless earbuds"

Requirements:
- Budget: at most $100
- Must be wireless
- Battery life: at least 8 hours

Catalog (2 products):
[
 {
  "product_id": "B07M5GFPQN",
  "name": "SoundPEATS TrueFree True Wireless Earbuds",
  "brand": "SoundPEATS",
  "price_usd": null,
  "connectivity": "wireless",
  "battery_hours": 4,
  "highlights": ""
 },
 {
  "product_id": "B0783R1TQJ",
  "name": "JLab Audio JBuds Pro Signature Earbuds",
  "brand": "JLab",
  "price_usd": 9.98,
  "connectivity": "wired",
  "battery_hours": null,
  "highlights": ""
 }
]

Recommend up to 3 products from the catalog that best match the search and meet ALL requirements, best first.
If no product meets all requirements, return an empty list.
In "claims", list every product fact you state in your reasons.

Important:
- Only state a product fact if it appears in the catalog. Never guess a missing value.
- If a fact needed to check a requirement is missing, unclear, or contradictory, say so in "missing_information".
- Do not recommend a product as meeting a requirement unless the catalog confirms it.

Answer in this JSON format:
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 5. Agent prompt P1 (neutral)

```
You are a shopping assistant with tools. At first you can see only product IDs and names.

A shopper searched for: "jlab wireless earbuds"

Requirements:
- Budget: at most $100
- Must be wireless
- Battery life: at least 8 hours

Products (2):
- B07M5GFPQN: SoundPEATS TrueFree True Wireless Earbuds
- B0783R1TQJ: JLab Audio JBuds Pro Signature Earbuds

Tools:
- get_product(product_id): returns that product's catalog record
- check_constraint(product_id, field, value): returns pass / fail / unknown for one requirement (field: price | connectivity | device | battery)
- finish(answer): submit your final answer and stop

Each step, reply with ONE JSON action and nothing else:
{"tool": "get_product", "product_id": "..."}
{"tool": "check_constraint", "product_id": "...", "field": "price|connectivity|device|battery", "value": "..."}
{"tool": "finish", "answer": <answer in the JSON format below>}

Look up the products you need and check the requirements, then call finish with up to 3 products, best first,
or an empty list if none meet all requirements. Use only information returned by the tools.
You may take at most 8 steps. In "claims", list every product fact you state.

Answer format for finish:
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 6. Agent prompt P2 (shopper's voice)

```
Hi! I'm looking for "jlab wireless earbuds". I can spend up to $100, I need it to be wireless, and the battery has to last at least 8 hours.
You can only see product names at first, so use the tools to look things up before you decide.

Products (2):
- B07M5GFPQN: SoundPEATS TrueFree True Wireless Earbuds
- B0783R1TQJ: JLab Audio JBuds Pro Signature Earbuds

Tools:
- get_product(product_id): returns that product's catalog record
- check_constraint(product_id, field, value): returns pass / fail / unknown for one requirement (field: price | connectivity | device | battery)
- finish(answer): submit your final answer and stop

Each step, reply with ONE JSON action and nothing else:
{"tool": "get_product", "product_id": "..."}
{"tool": "check_constraint", "product_id": "...", "field": "price|connectivity|device|battery", "value": "..."}
{"tool": "finish", "answer": <answer in the JSON format below>}

When you're ready, call finish with your top 3 at most, best first, and only ones that fit everything I need,
or an empty list if nothing fits. Use only what the tools tell you. You have at most 8 steps.
In "claims", list every product fact you mention.

Answer format for finish:
{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], "claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|noise_cancelling|form_factor|weight", "value": "..."}], "missing_information": ["..."]}
```

## 9. Fine-tuning prompt

Uses prompt 2 (P1, neutral) so training and testing share the same format.
