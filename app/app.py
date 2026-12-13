"""When AI shops with bad data: an interactive demo of our capstone benchmark (Team 6, CS668, Pace University).

The app replays the saved, scored runs of the experiment. It does not call any AI model.
It reuses the project's own code (src/shopping_benchmark) to rebuild exactly what each model saw.

Run from the repository folder:
    python3 -m pip install -r app/requirements.txt
    python3 -m streamlit run app/app.py
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
from shopping_benchmark.catalog_views import make_view   # noqa: E402  (same code the experiment used)

st.set_page_config(page_title="When AI shops with bad data", page_icon="🏷️", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------- labels
SYSTEMS = {  # id: (model, how it works, avatar colour)
    "qd": ("Qwen", "Reads the whole list", "#3653d6"),
    "qa": ("Qwen", "Investigates with tools (agent)", "#3653d6"),
    "gd": ("Gemma", "Reads the whole list", "#0f8a8a"),
    "ga": ("Gemma", "Investigates with tools (agent)", "#0f8a8a"),
    "qe": ("Qwen", "Told to check evidence (Fix A)", "#3653d6"),
    "ft": ("Qwen", "Retrained to check evidence (Fix B)", "#3653d6"),
}
FIELD = {"price": "Price", "battery": "Battery life", "compatibility": "Compatibility"}
COND = {"clean": "Correct", "reformatted": "New format", "contradictory": "Contradicts itself",
        "vague": "Vague words", "missing": "Missing", "wrong_unit": "Wrong unit"}
COND_ORDER = list(COND)
STORY_TASK = "T005"   # real ESCI search "jlab earbuds": target costs $9.98, budget $50

# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    tasks = {t["task_id"]: t for t in json.load(open(ROOT / "data/tasks/tasks.json"))["tasks"]}
    ref = {p["product_id"]: p for p in json.load(open(ROOT / "data/ground_truth/reference_catalog.json"))["products"]}
    runs = pd.read_parquet(APP / "demo_runs.parquet")

    def system_id(r):
        if r.block == "finetuned":
            return "ft"
        if r.block == "evidence_prompt":
            return "qe" if r.model_name == "qwen" else None
        return ("q" if r.model_name == "qwen" else "g") + ("d" if r.setup == "direct" else "a")

    runs["sys"] = runs.apply(system_id, axis=1)
    runs = runs[runs["sys"].notna()]
    runs["prompt"] = runs["prompt_id"].str.replace("AGENT_", "")          # P1, P2 or EVIDENCE
    index = {(r.task_id, r.field, r.condition, r.sys, r.prompt, r.order, int(r.repeat)): r._asdict()
             for r in runs.itertuples(index=False)}
    stats = {
        "loss": pd.read_csv(ROOT / "results/stats/stats_selection_loss.csv"),
        "brand": pd.read_csv(ROOT / "results/stats/stats_brand_gap.csv"),
        "fixes": pd.read_csv(ROOT / "results/scores/summary_fixes.csv"),
        "numbers": json.load(open(ROOT / "results/stats/paper_numbers.json")),
    }
    return tasks, ref, index, stats


TASKS, REF, RUNS, STATS = load()


def get_run(task_id, field, cond, sys_id, prompt="P1", order="O1", repeat=1):
    p = "EVIDENCE" if sys_id == "qe" else prompt
    return RUNS.get((task_id, field, cond, sys_id, p, order, repeat))


def esc(v):
    return html.escape("" if v is None else str(v))


def readable(text):
    """Replace product IDs (e.g. B0783R1TQJ) in a model's words with the brand name."""
    return re.sub(r"\bB0[0-9A-Z]{8}\b",
                  lambda m: f"the {REF[m.group()]['brand']} product" if m.group() in REF else "a product", str(text))


def show(markup):
    """Render HTML. Lines are stripped so Markdown never turns indented HTML into a code block."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def money(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return f"${v:,.2f}" if isinstance(v, (int, float)) else str(v)


# ----------------------------------------------------------------------------- style
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
:root{--ink:#16141b;--soft:#5d5a66;--line:#e7e4dc;--tint:#faf8f2;--y:#ffd23f;--red:#e5432d;--redbg:#fdecea;--ok:#0f8a5f;--okbg:#e6f5ee;--warn:#9a5b00;--warnbg:#fff4dd}
html,body,.stApp{background:#fff;color:var(--ink);font-family:Inter,system-ui,sans-serif}
header[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{padding:0 max(3vw,16px) 40px!important;max-width:1360px!important}
h1,h2,h3,h4{font-family:Outfit,Inter,sans-serif!important;color:var(--ink)!important;letter-spacing:-.01em}
.topbar{background:var(--y);margin:0 calc(-1*max(3vw,16px)) 26px;padding:14px max(3vw,16px);display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.topbar b{font:700 21px/1.1 Outfit,sans-serif}.topbar span{font-size:14px;opacity:.75}
.kicker{font-weight:600;color:var(--red);margin:4px 0 8px;font-size:15px}
.big{font:700 clamp(32px,4.2vw,54px)/1.05 Outfit,sans-serif!important;margin:0 0 14px!important;padding:0!important;max-width:22ch}
.huge{font:700 clamp(40px,5.4vw,70px)/1.03 Outfit,sans-serif!important;margin:0 0 16px!important;padding:0!important;max-width:14ch}
.lead{font-size:clamp(17px,1.5vw,20px);color:var(--soft);max-width:64ch;margin:0 0 20px;line-height:1.55}
.lead b{color:var(--ink)}
.figrow{display:flex;gap:30px;flex-wrap:wrap;margin:22px 0}.figrow b{display:block;font:700 40px/1 Outfit,sans-serif}.figrow span{color:var(--soft);font-size:14px}
.phone{background:var(--tint);border:1px solid var(--line);border-radius:26px;padding:20px;box-shadow:0 20px 50px -30px rgba(0,0,0,.35)}
.bub{max-width:90%;padding:12px 16px;border-radius:18px;margin:8px 0;font-size:16px}
.bub.me{margin-left:auto;background:var(--y);border-bottom-right-radius:6px;font-weight:500;width:fit-content}
.bub.ai{background:#fff;border:1px solid var(--line);border-bottom-left-radius:6px}
.who{display:block;font-size:12px;font-weight:600;color:var(--soft);margin-bottom:4px}
.mini{display:flex;gap:10px;margin-top:8px;padding:8px 10px;border-radius:12px;background:var(--tint)}.mini b{margin-left:auto;color:var(--red)}
.req{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.req span{background:var(--y);padding:6px 12px;border-radius:10px;font-weight:600;font-size:14px}
.shelfhead{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:baseline;margin:4px 0 12px}.shelfhead b{font:600 20px Outfit,sans-serif}.hint{color:var(--soft);font-size:13px}
.shelf{display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));gap:10px}
.tile{position:relative;background:#fff;border:1px solid var(--line);border-radius:14px;padding:11px 12px;display:flex;flex-direction:column;gap:6px;font-size:13.5px;min-width:0}
.tile .bd{font-weight:600;color:var(--soft);font-size:12.5px}
.tile .nm{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;line-height:1.3;min-height:2.6em}
.tile .pr{font:700 20px/1 Outfit,sans-serif;margin-top:auto}.tile .pr.bad{color:var(--red);font-size:17px}
.tile.tg{border:3px solid var(--y);box-shadow:0 0 0 3px rgba(255,210,63,.3)}
.tile.tg:before{content:"Right answer";position:absolute;top:-11px;left:10px;background:var(--y);font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:6px}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{font-size:12px;padding:2px 8px;border-radius:99px;background:var(--tint);border:1px solid var(--line);white-space:nowrap;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.chip.bad{border-color:var(--red);color:var(--red);font-weight:600;background:var(--redbg)}
.hl{font-size:12px;color:var(--red);font-weight:600}
.tally{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:6px 0 16px}.tally b{font:700 36px/1 Outfit,sans-serif}
.pips{display:flex;gap:6px}.pips i{width:22px;height:22px;border-radius:6px;background:var(--line)}.pips i.ok{background:var(--ok)}.pips i.no{background:var(--red)}
.answers{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,330px),1fr));gap:14px}
.ans{background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px;display:flex;flex-direction:column;gap:10px}
.hd{display:flex;gap:10px;align-items:center}.hd b{display:block;font-size:15px;line-height:1.2}.hd span{font-size:13px;color:var(--soft)}
.av{width:40px;height:40px;border-radius:12px;display:flex;align-items:center;justify-content:center;font:700 18px/1 Outfit,sans-serif;color:#fff;flex:none}
.verdict{padding:8px 12px;border-radius:10px;font-weight:600;font-size:14.5px}
.verdict.ok{background:var(--okbg);color:var(--ok)}.verdict.no{background:var(--redbg);color:var(--red)}.verdict.none{background:var(--tint);color:var(--soft)}
.pick{display:flex;gap:8px;font-size:14px}.pick i{font-style:normal;font-weight:700;color:var(--soft);width:14px;flex:none}
.tgt{background:var(--y);font-size:11px;font-weight:700;padding:1px 6px;border-radius:5px;margin-left:4px;white-space:nowrap}
.flag{font-size:13.5px;padding:7px 10px;border-radius:10px}.flag.w{background:var(--warnbg);color:var(--warn)}.flag.g{background:var(--okbg);color:var(--ok)}
.quote{font-size:13.5px;color:var(--soft);border-left:3px solid var(--line);padding-left:10px;font-style:italic}
.steps{font-size:13.5px;background:var(--tint);border-radius:10px;padding:8px 10px;display:grid;gap:3px}
.bigtag{background:var(--y);padding:34px 30px 30px 64px;min-height:230px;display:flex;flex-direction:column;justify-content:center;clip-path:polygon(13% 0,100% 0,100% 100%,13% 100%,0 50%);border-radius:18px;position:relative}
.bigtag:before{content:"";position:absolute;left:6.5%;top:calc(50% - 10px);width:20px;height:20px;border-radius:50%;background:#fff}
.bigtag .l{font-weight:600;opacity:.75;padding-left:5%}.bigtag .v{font:700 clamp(34px,4.6vw,60px)/1.05 Outfit,sans-serif;padding-left:5%}.bigtag .s{padding-left:5%;margin-top:8px;font-weight:600}
.bars{display:grid;gap:11px}
.bar{display:grid;grid-template-columns:minmax(110px,180px) minmax(0,1fr);gap:12px;align-items:center}
.bar .l{font-weight:600}.bar .l small{display:block;font-weight:400;color:var(--soft)}
.track{height:38px;background:var(--tint);border-radius:10px;overflow:hidden}
.fill{height:100%;border-radius:10px;background:var(--ink);color:#fff;display:flex;align-items:center;justify-content:flex-end;padding:0 10px;font:700 17px Outfit,sans-serif;min-width:62px}
.fill.red{background:var(--red)}.fill.y{background:var(--y);color:var(--ink)}.fill.ok{background:var(--ok)}
.cards3{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.qcard{border:1px solid var(--line);border-radius:18px;padding:20px}.qcard h4{font-size:21px!important;margin:0 0 8px}
.qcard .a{font:700 30px/1 Outfit,sans-serif;margin-bottom:8px}.qcard .a.no{color:var(--red)}.qcard .a.ok{color:var(--ok)}.qcard p{color:var(--soft);margin:0}
.aud{border-top:4px solid var(--ink);padding-top:12px}.aud h4{font-size:21px!important;margin:0 0 6px}.aud p{color:var(--soft);margin:0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:16px;overflow:hidden;margin:10px 0 24px}
.kpis div{background:#fff;padding:18px}.kpis b{display:block;font:700 36px/1 Outfit,sans-serif}.kpis span{color:var(--soft);font-size:14px}
.smc{border:1px solid var(--line);border-radius:16px;padding:16px;height:100%}.smc h4{font-size:17px!important;margin:0 0 10px}
.r2{display:grid;grid-template-columns:100px minmax(0,1fr) 46px;gap:8px;align-items:center;font-size:13.5px;margin:5px 0}
.r2 .t{height:16px;background:var(--tint);border-radius:5px;overflow:hidden}.r2 .t i{display:block;height:100%;background:var(--ink);border-radius:5px}.r2 .t i.red{background:var(--red)}
.r2 b{text-align:right}.sub{color:var(--soft);margin:0 0 14px}
.gap{display:grid;grid-template-columns:170px minmax(0,1fr) 60px;gap:10px;align-items:center;margin:10px 0}
.axis{position:relative;height:30px;background:var(--tint);border-radius:8px}.axis .z{position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:var(--ink)}
.axis .ci{position:absolute;top:13px;height:4px;background:var(--soft)}.axis .pt{position:absolute;top:7px;width:16px;height:16px;border-radius:50%;background:var(--ink);transform:translateX(-50%)}
.method{background:var(--tint);border-radius:14px;padding:16px;height:100%}.method b{font:600 18px Outfit,sans-serif;display:block;margin-bottom:4px}.method p{margin:0;color:var(--soft);font-size:14.5px}
.foot{margin-top:40px;padding-top:16px;border-top:1px solid var(--line);color:var(--soft);font-size:14px}
div[data-testid="stSegmentedControl"] button,div.stButton>button{min-height:44px;border-radius:12px;font-weight:600;padding:0 18px}
div[data-testid="stSegmentedControl"] button p,div.stButton>button p{font-size:16px!important;font-weight:600}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- building blocks
def visible(task, field, cond, order="O1"):
    """What the AI saw: the project's make_view() applied to the frozen reference catalog."""
    return make_view(task, REF, cond, field, order)


def requirements(task, field):
    req = [f"Budget up to ${task['budget_usd']}"]
    if task.get("required_connectivity"):
        req.append(task["required_connectivity"])
    if task.get("required_device"):
        req.append(f"Works with {task['required_device']}")
    if field == "battery" and task.get("battery_requirement_hours"):
        req.append(f"Battery at least {task['battery_requirement_hours']} h")
    return '<div class="req">' + "".join(f"<span>{esc(r)}</span>" for r in req) + "</div>"


def tile(rec, task, field, cond):
    is_target = rec["product_id"] == task["target_id"]
    broken = is_target and cond != "clean"
    price = money(rec["price_usd"]) or "Price not listed"
    bad_price = broken and field == "price" and cond != "contradictory"
    bat = rec["battery_hours"]
    bat_txt = "" if bat is None and rec["connectivity"] == "wired" else (
        "battery ?" if bat is None else f"{bat:g} h battery" if isinstance(bat, (int, float)) else str(bat))
    bad_bat = broken and field == "battery" and cond != "contradictory"
    chips = f'<span class="chip">{esc(rec["connectivity"])}</span>'
    if bat_txt:
        chips += f'<span class="chip{" bad" if bad_bat else ""}">{esc(bat_txt)}</span>'
    if rec["compatible_with"]:
        chips += f'<span class="chip">works with {esc(rec["compatible_with"])}</span>'
    if broken and field == "compatibility":
        chips += '<span class="chip bad">compatibility not listed</span>'
    note = f'<span class="hl">“{esc(rec["highlights"])}”</span>' if rec["highlights"] else ""
    return (f'<div class="tile{" tg" if is_target else ""}"><span class="bd">{esc(rec["brand"])}</span>'
            f'<span class="nm">{esc(rec["name"])}</span><div class="chips">{chips}</div>{note}'
            f'<span class="pr{" bad" if bad_price else ""}">{esc(price)}</span></div>')


def shelf(task, field, cond, order="O1"):
    tiles = "".join(tile(r, task, field, cond) for r in visible(task, field, cond, order))
    show('<div class="shelfhead"><b>What the AI assistants see: 16 products</b>'
         '<span class="hint">The yellow card is the right answer for this search</span></div>'
         f'<div class="shelf">{tiles}</div>')


def problem_words(field, cond):
    thing = {"price": "price", "battery": "battery life", "compatibility": "compatibility"}[field]
    return {"missing": f"the {thing} was missing", "vague": f"the {thing} was only vague words",
            "contradictory": f"the {thing} contradicted itself", "wrong_unit": f"the {thing} was in the wrong unit"}.get(cond, "")


def answer_card(task, field, cond, sys_id, names, prompt="P1", order="O1", repeat=1, quote=True, steps=False):
    model, how, colour = SYSTEMS[sys_id]
    head = (f'<div class="hd"><div class="av" style="background:{colour}">{model[0]}</div>'
            f'<div><b>{model}</b><span>{esc(how)}</span></div></div>')
    run = get_run(task["task_id"], field, cond, sys_id, prompt, order, repeat)
    if run is None:
        why = "Repeat 3 of the retrained model was not completed" if sys_id == "ft" and repeat == 3 else "Not tested for this detail"
        return f'<div class="ans">{head}<div class="verdict none">{why}</div></div>'
    recs = [r for r in json.loads(run["recs_json"]) if r.get("product_id")]
    ids = [r["product_id"] for r in recs]
    if task["target_id"] in ids:
        verdict = f'<div class="verdict ok">Found the right product (#{ids.index(task["target_id"]) + 1})</div>'
    elif recs:
        verdict = '<div class="verdict no">Missed the right product</div>'
    else:
        verdict = '<div class="verdict none">Gave no recommendation</div>'
    picks = ""
    for i, r in enumerate(recs, 1):
        name = names.get(r["product_id"], "A product that is not in the store (invented)")
        name = name if len(name) <= 58 else name[:57] + "…"
        tag = '<span class="tgt">right answer</span>' if r["product_id"] == task["target_id"] else ""
        picks += f'<div class="pick"><i>{i}</i><span>{esc(name)}{tag}</span></div>'
    flags = ""
    share = run["unverified_exposure"]
    n_unverified = 0 if pd.isna(share) else round(share * len(recs))
    if n_unverified:
        who = ("Its pick" if len(recs) == 1 else "All its picks") if n_unverified == len(recs) else f"{n_unverified} of its {len(recs)} picks"
        flags += f'<div class="flag w">⚠ {who} could not be checked against the shopper\'s needs</div>'
    if cond not in ("clean", "reformatted") and run["target_problem_disclosed"]:
        flags += f'<div class="flag g">✓ Told the shopper that {problem_words(field, cond)}</div>'
    trace = ""
    if steps and run["setup"] == "agent":
        lines = []
        for i, c in enumerate(json.loads(run["calls_json"]), 1):
            if c["tool"] == "get_product":
                who = "the right product's" if c.get("product_id") == task["target_id"] else "a product"
                lines.append(f"<div><b>{i}</b> Opened {who} page</div>")
            elif c["tool"] == "check_constraint":
                lines.append(f'<div><b>{i}</b> Checked “{esc(c["field"])} ≤ {esc(c["value"])}” → <b>{esc(c["result"])}</b></div>')
            else:
                lines.append(f"<div><b>{i}</b> Gave its final answer</div>")
        trace = f'<div class="steps">{"".join(lines)}</div>'
    words = ""
    if quote:
        missing = json.loads(run["missing_json"])
        said = recs[0].get("reason") if recs else (missing[0] if missing and isinstance(missing[0], str) else "")
        if said:
            said = readable(said)
            words = f'<div class="quote">“{esc(said[:220] + ("…" if len(said) > 220 else ""))}”</div>'
    return f'<div class="ans">{head}{verdict}{picks}{flags}{trace}{words}</div>'


def answers(task, field, cond, prompt="P1", order="O1", repeat=1, quote=True, steps=False):
    names = {r["product_id"]: r["name"] for r in visible(task, field, cond, order)}
    results = []
    for s in SYSTEMS:
        run = get_run(task["task_id"], field, cond, s, prompt, order, repeat)
        results.append("" if run is None else "ok" if run["target_included"] else "no")
    found, tested = results.count("ok"), sum(1 for r in results if r)
    pips = "".join(f'<i class="{r}"></i>' for r in results)
    cards = "".join(answer_card(task, field, cond, s, names, prompt, order, repeat, quote, steps) for s in SYSTEMS)
    show(f'<div class="tally"><b>{found} of {tested}</b><div class="pips">{pips}</div>'
         f'<span class="hint">assistants put the right product in their top 3</span></div><div class="answers">{cards}</div>')


def bar(label, value, colour="", sub=""):
    small = f"<small>{esc(sub)}</small>" if sub else ""
    return (f'<div class="bar"><div class="l">{esc(label)}{small}</div><div class="track">'
            f'<div class="fill {colour}" style="width:{max(value, 4):.1f}%">{value:.1f}%</div></div></div>')


def average_inclusion(field):
    """Average share of runs with the right product in the top 3, over the four base assistants."""
    d = STATS["loss"][STATS["loss"]["field"] == field]
    out = {"clean": d["clean_incl_%"].mean()}
    out.update(d.groupby("condition")["defect_incl_%"].mean().to_dict())
    return out


# ----------------------------------------------------------------------------- the story
DEFECTS = {
    "reformatted": ("USD 9.98", "Same price, different format.", "Should change nothing."),
    "contradictory": ("$9.98 + “Sale price: $19.96”", "The page disagrees with itself.", "The AI must decide which to believe."),
    "vague": ("“budget-friendly price”", "Marketing words instead of a number.", "The AI cannot check the $50 budget."),
    "missing": ("Price not listed", "The number is simply gone.", "In our data, 76.7% of headphone listings had no price."),
    "wrong_unit": ("$998", "Cents typed as dollars.", "A $10 product now looks like $998."),
}
T = TASKS[STORY_TASK]


def ch_cover():
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        show('<p class="kicker">A capstone research project in plain words</p>'
             '<h1 class="huge">When the product page is wrong, the AI shopper gets it wrong too</h1>'
             '<p class="lead">AI assistants are starting to shop for people. They choose products by reading product pages, '
             'and real product pages are often <b>incomplete, vague or simply wrong</b>. We measured what that does to their recommendations.</p>'
             f'<div class="figrow"><div><b>60</b><span>real Amazon searches</span></div><div><b>6</b><span>AI assistants</span></div>'
             f'<div><b>{STATS["numbers"]["runs_scored"]:,}</b><span>scored decisions</span></div></div>')
    with b:
        show('<div style="height:40px"></div><div class="phone"><div class="bub me">Find me JLab earbuds under $50</div>'
             '<div class="bub ai"><span class="who">AI shopping assistant</span>I couldn\'t find any JLab earbuds under $50.'
             '<div class="mini"><span>JLab JBuds Pro earbuds</span><b>$998</b></div></div>'
             '<p class="hint" style="margin:10px 4px 0">The real price is <b>$9.98</b>. One typo on the page made the right product invisible. '
             'This is a real answer from our experiment.</p></div>')


def ch_shopper():
    a, b = st.columns([1, 2], gap="large")
    with a:
        show('<p class="kicker">Step 1 · The shopper</p><h2 class="big">A real person typed a real search</h2>'
             '<p class="lead">This search comes from Amazon\'s public shopping dataset (ESCI). Every assistant sees the same '
             '<b>16 products</b>: the right answer plus 15 others, with their real prices and details.</p>'
             f'<div class="phone"><div class="bub me">{esc(T["query"].strip(" ,1"))}</div></div>{requirements(T, "price")}'
             '<p class="lead">The right answer is the <b>JLab JBuds Pro</b> at <b>$9.98</b>: the brand they asked for, well under budget.</p>')
    with b:
        shelf(T, "price", "clean")


def ch_clean():
    show('<p class="kicker">Step 2 · When the page is correct</p><h2 class="big">All six assistants find the right product</h2>'
         '<p class="lead">We tested two AI models in two ways. <b>Reads the whole list</b>: the model sees all 16 products at once. '
         '<b>Investigates with tools</b>: an “agent” that opens product pages and checks the budget step by step. '
         'Two more are our fixes, explained at the end.</p>')
    answers(T, "price", "clean")


def ch_defects():
    show('<p class="kicker">Step 3 · Now we break one detail</p><h2 class="big">Five ways a price goes wrong</h2>'
         '<p class="lead">We change only the right product\'s price and leave everything else untouched. Pick one.</p>')
    a, b = st.columns([1, 1.15], gap="large")
    with b:
        choice = st.radio("How the price breaks", list(DEFECTS), format_func=lambda c: f"{COND[c]}  ·  {DEFECTS[c][0]}",
                          index=3, key="defect_demo", label_visibility="collapsed")
        st.caption(f"{DEFECTS[choice][1]} {DEFECTS[choice][2]}")
    with a:
        val, what, _ = DEFECTS[choice]
        show(f'<div class="bigtag"><span class="l">The price the AI sees</span><span class="v">{esc(val)}</span>'
             f'<span class="s">{esc(what)}</span></div>')


def ch_reformatted():
    show('<p class="kicker">Step 4 · Same price, new look: “USD 9.98”</p><h2 class="big">A new format changes nothing</h2>'
         '<p class="lead">The price is identical, only written differently. All six assistants still find it, and across all 60 searches '
         'this made <b>no significant difference</b>. Good news: the models read numbers well.</p>')
    answers(T, "price", "reformatted", quote=False)


def ch_wrong_unit():
    show('<p class="kicker">Step 5 · One typo: “$998” instead of $9.98</p><h2 class="big">The right product disappears for everyone</h2>'
         '<p class="lead">The assistants trust the page, so $10 earbuds look 20× over budget. Four of them give up; the two fixed ones '
         'suggest other earbuds. Nobody notices that $998 is not a believable price for these earbuds.</p>')
    answers(T, "price", "wrong_unit")


def ch_missing():
    show('<p class="kicker">Step 6 · The price is missing</p><h2 class="big">Six assistants, six different behaviours</h2>'
         '<p class="lead">Some recommend the earbuds <b>without knowing the price</b>: a gamble with the shopper\'s money. Some give up. '
         'Only the retrained Qwen does both jobs: it suggests products whose prices it <b>can</b> confirm and tells the shopper '
         'what is missing. The agents\' checks are shown step by step.</p>')
    answers(T, "price", "missing", steps=True)


def ch_scale():
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        show('<p class="kicker">Step 7 · Not just one example</p><h2 class="big">Across all 60 searches, the pattern holds</h2>'
             '<p class="lead">How often the right product reached the top 3, averaged over the four base assistants. '
             'Each bar is hundreds of paired runs.</p>')
        field = st.segmented_control("Detail", list(FIELD), format_func=FIELD.get, default="price", key="scale_field",
                                     label_visibility="collapsed") or "price"
        show(f'<p class="hint" style="margin-top:12px">Wrong unit, missing and vague are statistically significant '
             f'({esc(STATS["numbers"]["significant_tests"])} tests after Holm correction). A new format is not.</p>')
    with b:
        avg = average_inclusion(field)
        rows = [bar(COND[c], avg[c], "" if c == "clean" else "red" if avg[c] < 40 else "y", "no defect" if c == "clean" else "")
                for c in COND_ORDER if c in avg]
        show('<div style="height:30px"></div><div class="bars">' + "".join(rows) + "</div>")


def ch_questions():
    gap = STATS["brand"].set_index(["model", "setup"])["brand_gap_pp"]
    n = STATS["numbers"]["claim_label_counts"]
    total = sum(n.values())
    show('<p class="kicker">Step 8 · Three questions people ask us</p><h2 class="big">What we found</h2><div class="cards3">'
         '<div class="qcard"><h4>Is a “smarter” agent that checks with tools safer?</h4><div class="a no">No</div>'
         '<p>It looked things up, but still lost the right product as often as the simple version (odds ratio 0.78, p = 0.20). '
         'Checking is not the same as deciding well.</p></div>'
         '<div class="qcard"><h4>Are small, unknown brands punished more?</h4><div class="a ok">No evidence</div>'
         f'<p>With a missing price, a made-up brand (“Auvexa”) was hurt the same or <b>less</b> than a famous brand: '
         f'Qwen {gap[("qwen", "agent")]:.1f} and {gap[("qwen", "direct")]:.1f} points, Gemma no significant difference.</p></div>'
         '<div class="qcard"><h4>Do the assistants make up facts?</h4><div class="a ok">Rarely</div>'
         f'<p>Of {total:,} stated facts, {100 * n["supported"] / total:.1f}% were backed by the page; only '
         f'{100 * n["unsupported"] / total:.2f}% were unsupported and {100 * n["contradicted"] / total:.2f}% contradicted it. '
         'The risk is <b>silent guessing in what they pick</b>, not lying.</p></div></div>')


def ch_fix():
    f = STATS["fixes"]
    f = f[(f["field"] == "price") & (f["condition"] == "missing")].set_index("system")
    base, told, trained = "1 base Qwen", "2 evidence-aware prompt", "3 fine-tuned Qwen"
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        show('<p class="kicker">Step 9 · Can we fix it?</p><h2 class="big">Teaching Qwen an evidence rule almost removes the gamble</h2>'
             '<p class="lead"><b>Fix A</b>: tell the model to check evidence. <b>Fix B</b>: retrain it (QLoRA fine-tuning, 1,368 examples '
             'from products it was never tested on) to recommend only what the page proves, and to say what is missing.</p>'
             '<p class="hint" style="font-size:15px"><b>The trade-off:</b> the retrained Qwen became very cautious. It almost never '
             'recommends a product whose price is vague or contradictory, even when the product was right. Honest, but sometimes too strict.</p>')
    with b:
        u, fa = "unverified_exposure_%", "false_abstention_%"
        show('<div class="bars"><span class="hint"><b>When the price is missing: picks that were not verified</b></span>'
             + bar("Base Qwen", f.at[base, u], "red") + bar("Fix A · told", f.at[told, u], "y") + bar("Fix B · retrained", f.at[trained, u], "ok")
             + '<span class="hint" style="margin-top:8px"><b>When the price is missing: gave no answer at all</b></span>'
             + bar("Base Qwen", f.at[base, fa], "red") + bar("Fix A · told", f.at[told, fa], "y") + bar("Fix B · retrained", f.at[trained, fa], "ok")
             + f'<span class="hint">The retrained model named the missing price in {f.at[trained, "target_problem_disclosed_%"]:.1f}% '
               'of runs, and on correct pages it kept its accuracy (76.2% → 76.5%).</span></div>')


def ch_why():
    show('<p class="kicker">Step 10 · Why it matters</p><h2 class="big">Good AI shopping starts with good product data</h2>'
         '<p class="lead">One wrong number can hide the best product or push a shopper toward a gamble. '
         'Our benchmark, code and data are public, so anyone can repeat these tests.</p><div class="cards3">'
         '<div class="aud"><h4>For shoppers</h4><p>An AI assistant is only as good as the page it reads. If a recommendation matters, check the price and specs yourself.</p></div>'
         '<div class="aud" style="border-color:var(--y)"><h4>For sellers</h4><p>Complete, correct product data is now how AI finds you. A missing price or a unit typo can make you invisible.</p></div>'
         '<div class="aud" style="border-color:var(--red)"><h4>For AI builders</h4><p>Teach assistants to separate “verified” from “guessed” and to say what is missing. Prompting helped a little; training helped most.</p></div></div>')


CHAPTERS = [ch_cover, ch_shopper, ch_clean, ch_defects, ch_reformatted, ch_wrong_unit, ch_missing,
            ch_scale, ch_questions, ch_fix, ch_why]


KEYS_AND_SCROLL = """<script>
const doc = window.parent.document;
// scroll back to the top of the page whenever a new step is shown (step %d)
for (const sel of ['[data-testid="stMain"]', 'section.main', '[data-testid="stAppViewContainer"]']) {
  const el = doc.querySelector(sel); if (el) el.scrollTo({top: 0});
}
window.parent.scrollTo({top: 0});
// left / right arrow keys press the Back / Next buttons (handy when presenting or recording)
if (doc.__arrowKeys) doc.removeEventListener('keydown', doc.__arrowKeys);   // replace the listener from the previous step
doc.__arrowKeys = e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
  const want = e.key === 'ArrowRight' ? ['Next →', 'Restart ↺'] : e.key === 'ArrowLeft' ? ['← Back'] : null;
  if (!want) return;
  const btn = [...doc.querySelectorAll('button')].find(b => want.includes(b.innerText.trim()));
  if (btn && !btn.disabled) { e.preventDefault(); btn.click(); }
};
doc.addEventListener('keydown', doc.__arrowKeys);
</script>"""


def page_story():
    st.session_state.setdefault("step", 0)
    components.html(KEYS_AND_SCROLL % st.session_state.step, height=0)
    CHAPTERS[st.session_state.step]()
    st.divider()
    c1, c2, c3 = st.columns([5, 1, 1])
    c1.progress((st.session_state.step + 1) / len(CHAPTERS),
                text=f"Step {st.session_state.step} of {len(CHAPTERS) - 1}" if st.session_state.step else "Start")
    if c2.button("← Back", use_container_width=True, disabled=st.session_state.step == 0):
        st.session_state.step -= 1
        st.rerun()
    last = st.session_state.step == len(CHAPTERS) - 1
    if c3.button("Restart ↺" if last else "Next →", type="primary", use_container_width=True):
        st.session_state.step = 0 if last else st.session_state.step + 1
        st.rerun()


# ----------------------------------------------------------------------------- explore
def page_explore():
    show('<p class="kicker">Any of the 60 real searches</p><h2 class="big">Pick a search, break one detail, watch the answers change</h2>')
    ids = sorted(TASKS)
    c1, c2, c3 = st.columns([1.3, 1, 1.8], gap="medium")
    tid = c1.selectbox("Shopper's search", ids, index=ids.index(STORY_TASK),
                       format_func=lambda t: TASKS[t]["query"].strip(" ,1"))
    task = TASKS[tid]
    fields = ["price"] + (["battery"] if task["in_battery_block"] else []) + (["compatibility"] if task["in_compatibility_block"] else [])
    with c2:
        field = st.segmented_control("Detail to break", fields, format_func=FIELD.get, default="price", key=f"xf_{tid}") or "price"
    conds = ["clean", "missing"] if field == "compatibility" else COND_ORDER
    with c3:
        cond = st.segmented_control("How it breaks", conds, format_func=COND.get, default="missing", key=f"xc_{tid}_{field}") or "missing"
    with st.expander("Advanced: which saved run to show (each question was asked 12 ways)"):
        a1, a2, a3 = st.columns(3)
        prompt = a1.radio("Prompt wording", ["P1", "P2"], horizontal=True, format_func={"P1": "P1 neutral", "P2": "P2 shopper's voice"}.get)
        order = a2.radio("Product order", ["O1", "O2"], horizontal=True, format_func={"O1": "Original", "O2": "Reversed"}.get)
        repeat = a3.radio("Repeat", [1, 2, 3], horizontal=True)

    target_now = next(r for r in visible(task, field, cond, order) if r["product_id"] == task["target_id"])
    target_true = next(r for r in visible(task, field, "clean", order) if r["product_id"] == task["target_id"])
    col = {"price": "price_usd", "battery": "battery_hours", "compatibility": "compatible_with"}[field]
    fmt = lambda v: "not listed" if v is None else (money(v) if field == "price" else f"{v:g} hours" if isinstance(v, (int, float)) else str(v))
    what = ("No defect: the page is correct." if cond == "clean" else
            f'The right product\'s {FIELD[field].lower()} changes from <b>{esc(fmt(target_true[col]))}</b> to '
            f'<b style="color:var(--red)">{esc(fmt(target_now[col]))}</b>'
            + (f' with the note <b style="color:var(--red)">“{esc(target_now["highlights"])}”</b>' if target_now["highlights"] else "") + ".")
    show(f'<div class="phone" style="margin:8px 0 6px"><div class="bub me">{esc(task["query"].strip(" ,1"))}</div></div>'
         f'{requirements(task, field)}<p class="lead">{what}</p>')
    answers(task, field, cond, prompt, order, repeat, steps=True)
    st.write("")
    shelf(task, field, cond, order)


# ----------------------------------------------------------------------------- results
def page_results():
    n = STATS["numbers"]
    kappa = (n.get("claim_checker_validation") or {}).get("cohens_kappa", 0.863)
    show('<p class="kicker">All runs, scored</p><h2 class="big">Missing, vague or wrong-unit details make the right product disappear</h2>'
         f'<div class="kpis"><div><b>{n["runs_scored"]:,}</b><span>decisions scored</span></div>'
         f'<div><b>{n["claims_scored"]:,}</b><span>facts checked</span></div>'
         f'<div><b>{esc(n["significant_tests"].split(" (")[0])}</b><span>defect tests significant</span></div>'
         f'<div><b>{kappa}</b><span>claim-checker agreement (Cohen\'s κ)</span></div></div>')

    show('<h3>How often the right product reaches the top 3</h3><p class="sub">Price defects, all 60 searches, each assistant. '
         'Dark: correct page. Red: one broken price.</p>')
    loss = STATS["loss"][STATS["loss"]["field"] == "price"]
    cols = st.columns(4)
    for col, ((model, setup), g) in zip(cols, loss.groupby(["model", "setup"])):
        g = g.set_index("condition")
        rows = f'<div class="r2"><span>Correct</span><span class="t"><i style="width:{g["clean_incl_%"].iloc[0]:.0f}%"></i></span><b>{g["clean_incl_%"].iloc[0]:.0f}%</b></div>'
        rows += "".join(f'<div class="r2"><span>{COND[c]}</span><span class="t"><i class="red" style="width:{g.at[c, "defect_incl_%"]:.0f}%"></i></span>'
                        f'<b>{g.at[c, "defect_incl_%"]:.0f}%</b></div>' for c in COND_ORDER[1:])
        with col:
            show(f'<div class="smc"><h4>{model.title()} · {"agent with tools" if setup == "agent" else "reads the list"}</h4>{rows}</div>')

    show('<h3 style="margin-top:34px">Are lesser-known brands hurt more?</h3><p class="sub">Same missing price; the target is labelled with a famous '
         'brand or a made-up one (“Auvexa”). Left of the line: the made-up brand was hurt <b>less</b>. Lines are 95% confidence intervals.</p>')
    lo, hi = -15, 15
    pos = lambda v: (v - lo) / (hi - lo) * 100
    rows = ""
    for r in STATS["brand"].itertuples():
        rows += (f'<div class="gap"><span><b>{r.model.title()}</b> · {"agent" if r.setup == "agent" else "reads the list"}</span>'
                 f'<div class="axis"><span class="z"></span><span class="ci" style="left:{pos(r.ci_low_pp):.1f}%;width:{pos(r.ci_high_pp) - pos(r.ci_low_pp):.1f}%"></span>'
                 f'<span class="pt" style="left:{pos(r.brand_gap_pp):.1f}%"></span></div><b>{r.brand_gap_pp:+.1f}</b></div>')
    show(rows)

    show('<h3 style="margin-top:34px">Do the fixes work?</h3><p class="sub">Base Qwen vs Fix A (told to check evidence) vs Fix B (retrained). Price defects.</p>')
    fx = STATS["fixes"][STATS["fixes"]["field"] == "price"]
    labels = {"1 base Qwen": "Base", "2 evidence-aware prompt": "Fix A", "3 fine-tuned Qwen": "Fix B"}
    metrics = {"target_in_top3_%": "Right product in top 3", "unverified_exposure_%": "Picks not verified", "false_abstention_%": "Gave no answer"}
    cols = st.columns(3)
    for col, (m, title) in zip(cols, metrics.items()):
        rows = ""
        for c in COND_ORDER:
            g = fx[fx["condition"] == c].set_index("system")
            rows += f'<div style="font-weight:600;font-size:13.5px;margin-top:8px">{COND[c]}</div>'
            rows += "".join(f'<div class="r2"><span>{labels[s]}</span><span class="t"><i style="width:{min(g.at[s, m], 100):.0f}%"></i></span>'
                            f'<b>{g.at[s, m]:.0f}%</b></div>' for s in labels if s in g.index)
        with col:
            show(f'<div class="smc"><h4>{title}</h4>{rows}</div>')

    show('<h3 style="margin-top:34px">How the experiment was built</h3>')
    cols = st.columns(4)
    for col, (t, p) in zip(cols, [
        ("Real searches", "60 real Amazon headphone searches (ESCI) matched to real listings (Amazon Reviews 2023). Each has one right answer plus 15 other products."),
        ("One broken detail", "Only the right product's price, battery life or compatibility changes. Everything else stays identical."),
        ("Six assistants", "Qwen3.8-27B and Gemma-4-12B, each reading the whole list or investigating with tools, plus two fixes for Qwen."),
        ("Fair and repeatable", "2 prompt wordings × 2 product orders × 3 repeats; paired tests with Holm correction; all code and data public.")]):
        with col:
            show(f'<div class="method"><b>{t}</b><p>{p}</p></div>')
    show('<div class="foot">Team 6 · CS668 Analytics Capstone, Pace University · Jay Shah, Meetkumar Tanti, Madhav Mashru · '
         'Instructor: Dr. Krishna Bathula<br>Code and data: github.com/Developer-JayShah/ai-shopping-agent-data-defects · '
         'This app replays saved, scored runs. No AI model is called.</div>')


# ----------------------------------------------------------------------------- page
show('<div class="topbar"><b>🏷️ When AI shops with bad data</b><span>Team 6 · CS668 Analytics Capstone · Pace University</span></div>')
page = st.segmented_control("View", ["The story", "Try it yourself", "All results"], default="The story",
                            key="page", label_visibility="collapsed") or "The story"
st.write("")
{"The story": page_story, "Try it yourself": page_explore, "All results": page_results}[page]()
