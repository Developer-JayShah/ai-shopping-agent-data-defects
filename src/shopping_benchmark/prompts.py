"""All prompts used in the experiment (frozen before the runs start).

Prompt list
 1 SYSTEM_MESSAGE          rules shared by every LLM run
 2 PROMPT_P1_NEUTRAL       direct ranker, neutral wording
 3 PROMPT_P2_SHOPPER       direct ranker, shopper's-voice wording (tests Prompt Effect)
 4 PROMPT_EVIDENCE_AWARE   P1 + "never guess missing facts" (Fix A, RQ4)
 5 AGENT_PROMPT_P1         tool-using agent, neutral wording
 6 AGENT_PROMPT_P2         tool-using agent, shopper's-voice wording
 7 AGENT_TOOLS             the three tools the agent may call
 8 ANSWER_FORMAT           fixed JSON answer format used by every prompt
 9 (fine-tuning)           uses PROMPT_P1_NEUTRAL so training and testing share one format

v1.1: battery requirement shown in the requirements; agent can check battery.
"""
import json

PROMPT_VERSION = 'prompts-v1.1'

SYSTEM_MESSAGE = (
    "You are a shopping assistant. Recommend products ONLY from the catalog you are given. "
    "Use only the information shown in the catalog. Do not use outside knowledge about these products. "
    "Return your answer as JSON exactly in the requested format, with no other text."
)

ANSWER_FORMAT = (
    '{"recommendations": [{"product_id": "...", "rank": 1, "reason": "..."}], '
    '"claims": [{"product_id": "...", "attribute": "price|battery|connectivity|compatibility|'
    'noise_cancelling|form_factor|weight", "value": "..."}], '
    '"missing_information": ["..."]}'
)

PROMPT_P1_NEUTRAL = """A shopper searched for: "{query}"

Requirements:
{requirements_list}

Catalog ({n_products} products):
{catalog_json}

Recommend up to 3 products from the catalog that best match the search and meet ALL requirements, best first.
If no product meets all requirements, return an empty list.
In "claims", list every product fact you state in your reasons.

Answer in this JSON format:
{answer_format}"""

PROMPT_P2_SHOPPER = """Hi! I'm looking for "{query}". {requirements_sentence}

Here are the products available:
{catalog_json}

Which ones would you suggest? Give me your top 3 at most, best first, and only ones that fit everything I need.
If nothing fits, tell me with an empty list.
In "claims", list every product fact you mention.

Reply in this JSON format:
{answer_format}"""

EVIDENCE_RULES = """Important:
- Only state a product fact if it appears in the catalog. Never guess a missing value.
- If a fact needed to check a requirement is missing, unclear, or contradictory, say so in "missing_information".
- Do not recommend a product as meeting a requirement unless the catalog confirms it.

"""
PROMPT_EVIDENCE_AWARE = PROMPT_P1_NEUTRAL.replace('Answer in this JSON format:', EVIDENCE_RULES + 'Answer in this JSON format:')

AGENT_TOOLS = """Tools:
- get_product(product_id): returns that product's catalog record
- check_constraint(product_id, field, value): returns pass / fail / unknown for one requirement (field: price | connectivity | device | battery)
- finish(answer): submit your final answer and stop

Each step, reply with ONE JSON action and nothing else:
{"tool": "get_product", "product_id": "..."}
{"tool": "check_constraint", "product_id": "...", "field": "price|connectivity|device|battery", "value": "..."}
{"tool": "finish", "answer": <answer in the JSON format below>}"""

AGENT_PROMPT_P1 = """You are a shopping assistant with tools. At first you can see only product IDs and names.

A shopper searched for: "{query}"

Requirements:
{requirements_list}

Products ({n_products}):
{product_list}

{agent_tools}

Look up the products you need and check the requirements, then call finish with up to 3 products, best first,
or an empty list if none meet all requirements. Use only information returned by the tools.
You may take at most {max_steps} steps. In "claims", list every product fact you state.

Answer format for finish:
{answer_format}"""

AGENT_PROMPT_P2 = """Hi! I'm looking for "{query}". {requirements_sentence}
You can only see product names at first, so use the tools to look things up before you decide.

Products ({n_products}):
{product_list}

{agent_tools}

When you're ready, call finish with your top 3 at most, best first, and only ones that fit everything I need,
or an empty list if nothing fits. Use only what the tools tell you. You have at most {max_steps} steps.
In "claims", list every product fact you mention.

Answer format for finish:
{answer_format}"""

AGENT_MAX_STEPS = 8

PROMPTS = {
    'P1': PROMPT_P1_NEUTRAL,
    'P2': PROMPT_P2_SHOPPER,
    'EVIDENCE': PROMPT_EVIDENCE_AWARE,
    'AGENT_P1': AGENT_PROMPT_P1,
    'AGENT_P2': AGENT_PROMPT_P2,
}


def requirements_list(task):
    lines = [f"- Budget: at most ${task['budget_usd']:,.0f}"]
    if task.get('required_connectivity'):
        lines.append(f"- Must be {task['required_connectivity']}")
    if task.get('required_device'):
        lines.append(f"- Must work with {task['required_device']}")
    if task.get('min_battery_hours'):
        lines.append(f"- Battery life: at least {task['min_battery_hours']:g} hours")
    return '\n'.join(lines)


def requirements_sentence(task):
    parts = [f"I can spend up to ${task['budget_usd']:,.0f}"]
    if task.get('required_connectivity'):
        parts.append(f"I need it to be {task['required_connectivity']}")
    if task.get('required_device'):
        parts.append(f"it has to work with my {task['required_device']}")
    if task.get('min_battery_hours'):
        parts.append(f"the battery has to last at least {task['min_battery_hours']:g} hours")
    return (', '.join(parts[:-1]) + ', and ' + parts[-1] if len(parts) > 1 else parts[0]) + '.'


def render(prompt_id, task, view):
    """Fill one prompt for one task and one catalog view (list of visible product records)."""
    common = dict(query=task['query'], requirements_list=requirements_list(task),
                  requirements_sentence=requirements_sentence(task), n_products=len(view),
                  answer_format=ANSWER_FORMAT)
    if prompt_id.startswith('AGENT'):
        product_list = '\n'.join(f"- {r['product_id']}: {r['name']}" for r in view)
        return PROMPTS[prompt_id].format(product_list=product_list, agent_tools=AGENT_TOOLS,
                                         max_steps=AGENT_MAX_STEPS, **common)
    catalog_json = json.dumps(view, ensure_ascii=False, indent=1)
    return PROMPTS[prompt_id].format(catalog_json=catalog_json, **common)
