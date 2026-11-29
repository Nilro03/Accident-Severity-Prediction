"""
AccidentIQ - Road Collision Severity Dashboard (Streamlit), STATS19 edition

Run:   streamlit run app.py          (Streamlit 1.36 or newer; 1.46+ recommended)

FOUR pages, chosen from the menu on the LEFT:
    1. Overview            what the dashboard is, how to use it, the main findings
    2. Explore Risk        pick an area and a time, then find the collisions on a map that zooms to your choice
    3. Predict             describe a situation (today or a future date) and see the severity the model expects
    4. Model Performance   how well the model did on unseen collisions, and how it was built

Files (everything the notebook exported goes in ONE folder: data/ next to app.py, the folder of app.py itself,
or the folder named in the environment variable STATS19_DIR):
    app.py, stats19_models.py (written by notebook section 10), .streamlit/config.toml (the theme)
    STATS19_Streamlit_Cleaned_150K.csv        needed by Overview and Explore Risk
    STATS19_Streamlit_Test_Predictions.csv    needed by Model Performance
    STATS19_v6_All_Results.csv                needed by Model Performance
    STATS19_Best_Model.joblib                 } needed by Predict
    STATS19_Streamlit_Model_Settings.json     }
    STATS19_Feature_Importance.csv            optional (Model Performance)

THEME: the colours, fonts and sidebar come from .streamlit/config.toml, so the whole dashboard has one look.
The extra CSS below only uses the current text colour and the accent colour, so it also works if a user switches
Streamlit's own theme (top-right menu > Settings > Theme).
"""
import html
import inspect
import json
import math
import os
import sys
import warnings
from datetime import date
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ================================================================= setup
st.set_page_config(page_title="AccidentIQ", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

HERE = Path(__file__).parent

# STATS19 severity classes (collision_severity): 1 = Fatal, 2 = Serious, 3 = Slight
SEV_LABEL = {1: "Fatal", 2: "Serious", 3: "Slight"}
SEV_ORDER = list(SEV_LABEL.values())
SEV_PLAIN = {1: "someone died", 2: "serious injury", 3: "slight injury"}
DOW = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}       # STATS19: 1 = Sunday ... 7 = Saturday
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]          # same rule as the notebook: 07:00-09:59 and 16:00-19:59

# ONE palette for the whole dashboard. Blue = the dashboard / the model. Red, amber, teal = severity (always the same).
ACCENT, GREY = "#1565C0", "#8A94A6"
RED, AMBER, TEAL = "#D32F2F", "#F59E0B", "#2A9D8F"
SEV_COLOR = {"Fatal": RED, "Serious": AMBER, "Slight": TEAL}
METHOD_COLOR = {"No balancing": GREY, "Class weights": ACCENT, "SMOTE (simple)": "#7E57C2",
                "SMOTENC": "#00ACC1", "Borderline-SMOTE": "#8D6E63"}
NEUTRAL = "rgba(128,128,128,.18)"
BLUE_SCALE = [[0, "rgba(21,101,192,.06)"], [1, ACCENT]]
HEAT_SCALE = [[0, "rgba(245,158,11,.06)"], [0.55, AMBER], [1, RED]]

MODEL_ORDER = ["Random Forest", "SVM", "LightGBM", "XGBoost"]
CVS, TES = "CV (out-of-fold)", "Test"            # values of the "Set" column in STATS19_v6_All_Results.csv

HELP = {
    "recall": "Out of all REAL collisions of a severity level, the share the model correctly spotted, averaged over "
              "Fatal, Serious and Slight so the rare Fatal level counts as much as the common Slight one.",
    "f1": "One balanced score that combines 'how often an alert is right' and 'how many real cases are caught'. "
          "Averaged over the three levels. Higher is better.",
    "acc": "Share of all predictions that were exactly right. It can look high simply because most collisions are Slight.",
    "fatal": "Share of the real Fatal collisions in the test data that the model flagged as Fatal.",
}

FEATURE_NAMES = {
    "number_of_vehicles": "Number of vehicles", "speed_limit": "Speed limit", "Hour": "Hour of day",
    "Day": "Day of month", "Month": "Month", "n_motorcycles": "Motorcycles involved",
    "n_pedal_cycles": "Pedal cycles involved", "n_bus_coach": "Buses or coaches involved",
    "n_goods_vehicles": "Goods vehicles involved", "youngest_driver_age": "Youngest driver's age",
    "oldest_driver_age": "Oldest driver's age", "Weekend": "Weekend", "Peak_Hour": "Rush hour",
    "pedestrian_involved": "Pedestrian involved", "police_force": "Police force area", "day_of_week": "Day of week",
    "first_road_class": "Road class", "road_type": "Road type", "junction_detail": "Junction type",
    "junction_control": "Junction control", "second_road_class": "Class of the second road",
    "pedestrian_crossing": "Pedestrian crossing", "light_conditions": "Light conditions",
    "weather_conditions": "Weather", "road_surface_conditions": "Road surface",
    "special_conditions_at_site": "Special conditions at the site", "carriageway_hazards": "Hazards on the road",
    "urban_or_rural_area": "Urban or rural area", "trunk_road_flag": "Trunk road",
}

# STATS19 code -> plain label (DfT "road safety data guide"; unknown codes show as "Code N")
CODE_LABELS = {
    "day_of_week": {1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday", 7: "Saturday"},
    "first_road_class": {1: "Motorway", 2: "A(M) road", 3: "A road", 4: "B road", 5: "C road", 6: "Unclassified"},
    "second_road_class": {0: "No second road (not at a junction)", 1: "Motorway", 2: "A(M) road", 3: "A road",
                          4: "B road", 5: "C road", 6: "Unclassified"},
    "road_type": {1: "Roundabout", 2: "One-way street", 3: "Dual carriageway", 6: "Single carriageway",
                  7: "Slip road", 12: "One-way street / slip road"},
    "junction_detail": {0: "Not at or within 20 m of a junction", 1: "Roundabout", 2: "Mini-roundabout",
                        3: "T or staggered junction", 5: "Slip road", 6: "Crossroads", 7: "More than 4 arms",
                        8: "Private drive or entrance", 9: "Other junction"},
    "junction_control": {0: "Not at or within 20 m of a junction", 1: "Authorised person", 2: "Traffic signals",
                         3: "Stop sign", 4: "Give way or uncontrolled"},
    "light_conditions": {1: "Daylight", 4: "Darkness, street lights lit", 5: "Darkness, street lights unlit",
                         6: "Darkness, no street lighting", 7: "Darkness, lighting unknown"},
    "weather_conditions": {1: "Fine, no high winds", 2: "Raining, no high winds", 3: "Snowing, no high winds",
                           4: "Fine, high winds", 5: "Raining, high winds", 6: "Snowing, high winds",
                           7: "Fog or mist", 8: "Other"},
    "road_surface_conditions": {1: "Dry", 2: "Wet or damp", 3: "Snow", 4: "Frost or ice", 5: "Flood over 3 cm deep",
                                6: "Oil or diesel", 7: "Mud"},
    "special_conditions_at_site": {0: "None", 1: "Traffic signals out", 2: "Traffic signals defective",
                                   3: "Sign or marking defective", 4: "Roadworks", 5: "Road surface defective",
                                   6: "Oil or diesel", 7: "Mud"},
    "carriageway_hazards": {0: "None", 1: "Vehicle load on road", 2: "Other object on road",
                            3: "Previous collision", 4: "Dog on road", 5: "Other animal on road",
                            6: "Pedestrian in carriageway", 7: "Animal in carriageway"},
    "urban_or_rural_area": {1: "Urban", 2: "Rural", 3: "Unallocated"},
    "trunk_road_flag": {1: "Trunk road", 2: "Non-trunk road"},
    "police_force": {1: "Metropolitan Police", 3: "Cumbria", 4: "Lancashire", 5: "Merseyside", 6: "Greater Manchester",
                     7: "Cheshire", 10: "Northumbria", 11: "Durham", 12: "North Yorkshire", 13: "West Yorkshire",
                     14: "South Yorkshire", 16: "Humberside", 17: "Cleveland", 20: "West Midlands",
                     21: "Staffordshire", 22: "West Mercia", 23: "Warwickshire", 30: "Derbyshire",
                     31: "Nottinghamshire", 32: "Lincolnshire", 33: "Leicestershire", 34: "Northamptonshire",
                     35: "Cambridgeshire", 36: "Norfolk", 37: "Suffolk", 40: "Bedfordshire", 41: "Hertfordshire",
                     42: "Essex", 43: "Thames Valley", 44: "Hampshire", 45: "Surrey", 46: "Kent", 47: "Sussex",
                     48: "City of London", 50: "Devon and Cornwall", 52: "Avon and Somerset", 53: "Gloucestershire",
                     54: "Wiltshire", 55: "Dorset", 60: "North Wales", 61: "Gwent", 62: "South Wales",
                     63: "Dyfed-Powys", 99: "Police Scotland"},
}


def _fallback_label(col, v):
    return f"{FEATURE_NAMES.get(col, col)} code {int(v)}" if col == "police_force" else f"Code {int(v)}"


def code_label(col, v):
    """Plain-language label of one STATS19 code ('Unknown' for missing values)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "Unknown"
    return CODE_LABELS.get(col, {}).get(int(v), _fallback_label(col, v))


def labelled(series, col):
    """Vectorised version of code_label for a whole column (fast on 150,000 rows)."""
    codes = pd.to_numeric(series, errors="coerce")
    lab = codes.map(CODE_LABELS.get(col, {}))
    lost = lab.isna() & codes.notna()
    if lost.any():
        lab[lost] = codes[lost].map(lambda v: _fallback_label(col, v))
    lab[codes.isna()] = "Unknown"
    return lab


def fname(f):
    return FEATURE_NAMES.get(f, f)


# ================================================================= look and feel
# One consistent style. Colours come from .streamlit/config.toml (the theme) or from the current text colour,
# so nothing here fights the theme. No animation, no decoration that carries no information.
CSS = """
<style>
:root{
  --accent:#1565C0;
  --card:rgba(128,128,128,.07); --line:rgba(128,128,128,.28); --tint:rgba(21,101,192,.12);
}
@supports (color: color-mix(in srgb, red 50%, blue)){
  :root{
    --card:color-mix(in srgb, currentColor 5%, transparent);
    --line:color-mix(in srgb, currentColor 16%, transparent);
    --tint:color-mix(in srgb, var(--accent) 13%, transparent);
  }
}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stAppDeployButton,footer{display:none !important;}
.block-container{padding-top:2.6rem;padding-bottom:3rem;max-width:1240px;}

/* Titles: one page title, short subtitle, section headings */
.page-title{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;line-height:1.2;margin:0 0 .25rem;}
.page-sub{font-size:1.02rem;line-height:1.55;opacity:.78;margin:0 0 1.4rem;max-width:860px;}
h3{font-size:1.2rem !important;font-weight:700 !important;margin-top:1.4rem !important;padding-bottom:.2rem !important;}
.muted{opacity:.7;}

/* LEFT menu: big, clear links; the current page has an accent bar */
[data-testid="stSidebar"]{border-right:1px solid var(--line);}
[data-testid="stSidebarNav"]{padding-top:.4rem;}
[data-testid="stSidebarNavLink"]{
  border-radius:10px;padding:.7rem .9rem;margin-bottom:6px;border-left:4px solid transparent;
  transition:background .15s ease;}
[data-testid="stSidebarNavLink"] span{font-size:1.04rem !important;font-weight:600 !important;}
[data-testid="stSidebarNavLink"]:hover{background:var(--tint) !important;}
[data-testid="stSidebarNavLink"][aria-current="page"]{
  background:var(--tint) !important;border-left-color:var(--accent);color:var(--accent) !important;}
[data-testid="stSidebarNavLink"][aria-current="page"] span{color:var(--accent) !important;font-weight:800 !important;}
[data-testid="stSidebarHeader"]{padding-bottom:.4rem;}

/* Cards, numbers and notes */
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;}
[data-testid="stMetricValue"]{color:var(--accent);font-weight:750;}
[data-testid="stPlotlyChart"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:6px;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--card);}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:.3rem 0 1rem;}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;}
.card .t{font-weight:750;color:var(--accent);margin-bottom:6px;font-size:1.02rem;}
.card .n{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;border-radius:50%;
         background:var(--accent);color:#fff;font-size:.8rem;font-weight:800;margin-right:8px;}
.card p{margin:0;font-size:.93rem;line-height:1.5;opacity:.85;}
.card .lbl{font-size:.76rem;letter-spacing:.7px;text-transform:uppercase;opacity:.65;font-weight:650;}
.card .big{font-size:1.9rem;font-weight:800;line-height:1.15;margin:4px 0 6px;color:var(--accent);}
.note{border-left:4px solid var(--accent);background:var(--tint);border-radius:8px;padding:12px 16px;
      margin:.6rem 0 1rem;font-size:.97rem;line-height:1.55;}
.note.warn{border-left-color:#F59E0B;background:rgba(245,158,11,.12);}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 4px;}
.chip{display:inline-flex;align-items:center;gap:8px;padding:5px 12px;border-radius:999px;border:1px solid var(--line);
      background:var(--card);font-size:.86rem;}
.chip i{width:10px;height:10px;border-radius:50%;display:inline-block;}

/* Tables */
.tbl-wrap{overflow-x:auto;border-radius:12px;background:var(--card);border:1px solid var(--line);margin-bottom:8px;}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;}
.tbl th,.tbl td{padding:10px 14px;text-align:right;white-space:nowrap;}
.tbl th:first-child,.tbl td:first-child{text-align:left;}
.tbl thead th{background:var(--tint);font-weight:700;}
.tbl tbody th{font-weight:600;}
.tbl tbody tr + tr th,.tbl tbody tr + tr td{border-top:1px solid var(--line);}
.tbl td.best{background:var(--tint);font-weight:700;color:var(--accent);}

/* Score bars (Predict page) */
.bars{display:flex;flex-direction:column;gap:14px;margin:10px 0 6px;}
.bar-top{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:.96rem;}
.bar-row .name{font-weight:700;}
.bar-row .desc{opacity:.65;font-size:.82rem;margin-left:8px;}
.bar-row .val{font-weight:800;font-variant-numeric:tabular-nums;}
.track{position:relative;height:14px;border-radius:999px;background:var(--card);border:1px solid var(--line);margin-top:6px;}
.fill{height:100%;border-radius:999px;}
.mark{position:absolute;top:-5px;bottom:-5px;width:3px;margin-left:-1px;border-radius:2px;background:currentColor;opacity:.55;}

@media(max-width:760px){.block-container{padding-left:1rem;padding-right:1rem;padding-top:3.4rem;}
 .page-title{font-size:1.6rem;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='190' height='40' viewBox='0 0 190 40'>"
    "<rect x='2' y='2' width='36' height='36' rx='10' fill='#1565C0'/>"
    "<rect x='13' y='8' width='14' height='24' rx='5' fill='#0F172A' fill-opacity='.88'/>"
    "<circle cx='20' cy='14' r='3' fill='#D32F2F'/><circle cx='20' cy='20' r='3' fill='#F59E0B'/>"
    "<circle cx='20' cy='26' r='3' fill='#2A9D8F'/>"
    "<text x='48' y='27' font-family='Inter,Segoe UI,Arial,sans-serif' font-size='20' font-weight='800' "
    "fill='#7B8798'>Accident</text>"
    "<text x='127' y='27' font-family='Inter,Segoe UI,Arial,sans-serif' font-size='20' font-weight='800' "
    "fill='#1565C0'>IQ</text></svg>"
)


def brand():
    """Logo at the top of the left menu."""
    uri = "data:image/svg+xml;utf8," + quote(LOGO_SVG)
    try:
        st.logo(uri, icon_image=uri, size="large", link=None)
    except Exception:       # very old Streamlit: no st.logo, the page still works
        pass


# ================================================================= small building blocks
def pct(x):
    return f"{x:.0%}"


def page_header(title, sub):
    st.markdown(f'<div class="page-title">{html.escape(title)}</div><p class="page-sub">{html.escape(sub)}</p>',
                unsafe_allow_html=True)


def note(text, warn=False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def guide_cards(items):
    """Numbered "how to use" cards in ONE html grid, so all cards have the same height."""
    inner = "".join(f'<div class="card"><div class="t"><span class="n">{i}</span>{html.escape(t)}</div>'
                    f'<p>{html.escape(txt)}</p></div>' for i, (t, txt) in enumerate(items, 1))
    st.markdown(f'<div class="cards">{inner}</div>', unsafe_allow_html=True)


def fact_cards(items):
    """Cards with a small label, a big value and one line of explanation."""
    def one(lbl, big, txt, col):
        sty = f' style="color:{col}"' if col else ""
        return (f'<div class="card"><div class="lbl">{html.escape(lbl)}</div>'
                f'<div class="big"{sty}>{html.escape(big)}</div><p>{html.escape(txt)}</p></div>')
    inner = "".join(one(*it) for it in items)
    st.markdown(f'<div class="cards">{inner}</div>', unsafe_allow_html=True)


def sev_legend():
    chips = "".join(f'<span class="chip"><i style="background:{SEV_COLOR[SEV_LABEL[k]]}"></i>'
                    f'<b>{SEV_LABEL[k]}</b> · {SEV_PLAIN[k]}</span>' for k in SEV_LABEL)
    st.markdown(f'<div class="legend">{chips}</div>', unsafe_allow_html=True)


def style(fig, height=380):
    """Transparent background and sizes only; text and grid colours follow the Streamlit theme."""
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13), title=dict(font=dict(size=15), x=0.02),
                      margin=dict(l=14, r=14, t=52, b=14), legend=dict(orientation="h", y=-0.2, title=None))
    fig.update_xaxes(gridcolor=NEUTRAL, zeroline=False)
    fig.update_yaxes(gridcolor=NEUTRAL, zeroline=False)
    return fig


_NEW_PLOTLY_API = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig, box=st, config=None):
    kw = {"theme": "streamlit"}
    if config:
        kw["config"] = config
    if _NEW_PLOTLY_API:
        box.plotly_chart(fig, width="stretch", **kw)
    else:  # older Streamlit
        box.plotly_chart(fig, use_container_width=True, **kw)


def html_table(df, fmt=None, highlight_max=False):
    """Small table as plain HTML, so it follows the theme colours."""
    fmt = fmt or {}
    maxes = df.select_dtypes("number").max() if highlight_max else {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    rows = []
    for idx, r in df.iterrows():
        cells = [f"<th scope='row'>{html.escape(str(idx))}</th>"]
        for c in df.columns:
            v = r[c]
            txt = "-" if pd.isna(v) else fmt.get(c, fmt.get("*", "{}")).format(v)
            best = " class='best'" if highlight_max and c in maxes and v == maxes[c] else ""
            cells.append(f"<td{best}>{html.escape(txt)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(f"<div class='tbl-wrap'><table class='tbl'><thead><tr>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)


# ================================================================= data
FILE_ACC = "STATS19_Streamlit_Cleaned_150K.csv"
FILE_PRED = "STATS19_Streamlit_Test_Predictions.csv"
FILE_RES = "STATS19_v6_All_Results.csv"
FILE_IMP = "STATS19_Feature_Importance.csv"
MODEL_FILE, SETTINGS_FILE = "STATS19_Best_Model.joblib", "STATS19_Streamlit_Model_Settings.json"


def default_folder():
    env = os.environ.get("STATS19_DIR")
    if env and Path(env).exists():
        return env
    return str(HERE / "data") if (HERE / "data").exists() else str(HERE)


def folder_picker():
    """Only shown when something is wrong with the data folder (no clutter on the normal pages)."""
    st.text_input("Folder with the CSV files exported from the notebook", key="folder")


st.session_state.setdefault("folder", default_folder())
folder = st.session_state["folder"]

if not Path(folder).exists():
    st.error(f"Folder '{folder}' not found. Copy the notebook's exported files into it, or change the folder below.")
    folder_picker()
    st.stop()

missing = [n for n in (FILE_ACC, FILE_PRED, FILE_RES) if not (Path(folder) / n).exists()]
if missing:
    st.error("Missing file(s) in the data folder: " + ", ".join(missing) +
             ". The notebook exports them (sections 16 and 20, Cells B and D).")
    folder_picker()
    st.stop()


@st.cache_resource(show_spinner="Loading collision data…")
def load_frames(folder, stamps):
    """Read and prepare the three data files ONCE (stamps = file modified times, so re-exporting refreshes it).
    The returned frames are shared between reruns: treat them as read-only."""
    p = Path(folder)

    def rd(name):
        d = pd.read_csv(p / name, low_memory=False)
        return d.loc[:, ~d.columns.str.startswith("Unnamed")]

    acc, pred, res = rd(FILE_ACC), rd(FILE_PRED), rd(FILE_RES)
    imp = rd(FILE_IMP) if (p / FILE_IMP).exists() else None

    acc["Severity"] = pd.to_numeric(acc["collision_severity"], errors="coerce").astype(int)
    acc["Severity Label"] = acc["Severity"].map(SEV_LABEL)
    acc["Severe"] = acc["Severity"] <= 2                     # Fatal or Serious
    acc["Hour"] = pd.to_numeric(acc["Hour"], errors="coerce").fillna(0).astype(int)
    acc["Weekday"] = acc["day_of_week"].map(DOW)
    for c in ("police_force", "weather_conditions", "road_type", "urban_or_rural_area"):
        if c in acc.columns:
            acc[c + "_label"] = labelled(acc[c], c)
    return {"acc": acc, "pred": pred, "res": res, "imp": imp}


_names = (FILE_ACC, FILE_PRED, FILE_RES, FILE_IMP, MODEL_FILE, SETTINGS_FILE)
STAMPS = tuple(round((Path(folder) / n).stat().st_mtime, 3) if (Path(folder) / n).exists() else 0 for n in _names)
_frames = load_frames(folder, STAMPS)
acc, pred, res, imp = _frames["acc"], _frames["pred"], _frames["res"], _frames["imp"]


@st.cache_data(show_spinner=False)
def read_json(name, folder, stamp):
    return json.loads((Path(folder) / name).read_text(encoding="utf-8"))


SETTINGS = {}
_sp = Path(folder) / SETTINGS_FILE
if _sp.exists():
    try:
        SETTINGS = read_json(SETTINGS_FILE, folder, _sp.stat().st_mtime)
    except Exception:
        SETTINGS = {}


def has(col):
    return col in acc.columns


# ---- model scores: 4 models x 5 balancing options x (cross-validation, test) x (default, tuned decision rule)
T = res[(res["Set"] == TES) & (res["Rule"] == "Tuned")]          # test set, tuned rule
CT = res[(res["Set"] == CVS) & (res["Rule"] == "Tuned")]         # out-of-fold (training only), tuned rule
MODELS = [m for m in MODEL_ORDER if m in set(CT["Model"])]
BESTM = {n: CT[CT["Model"] == n].sort_values("Selection").iloc[-1]["Method"] for n in MODELS}   # best option per model

best_model = str(pred["Best_Model"].iloc[0]) if "Best_Model" in pred else CT.sort_values("Selection").iloc[-1]["Model"]
best_method = str(pred["Best_Balancing"].iloc[0]) if "Best_Balancing" in pred else BESTM.get(best_model, "")


def pick_row(df, model, method):
    r = df[(df["Model"] == model) & (df["Method"] == method)]
    if r.empty:
        r = df[df["Model"] == model].sort_values("Selection").tail(1)
    return r.iloc[0]


pb = pick_row(T, best_model, best_method)         # FINAL model on the unseen test set

# what "always guess Slight" would score (the honest baseline for every headline number)
BASE_ACC = float((pred["Actual_Severity"] == 3).mean())
BASE_F1 = (2 * BASE_ACC / (1 + BASE_ACC)) / 3
BASE_RECALL = 1 / 3
YEARS = (int(acc["Year"].min()), int(acc["Year"].max())) if has("Year") else tuple(SETTINGS.get("years", ["?", "?"]))


# ================================================================= page 1: Overview
def risk_table(df, col, min_n=100):
    """Share of Fatal + Serious collisions for every value of `col` (values with at least min_n collisions)."""
    d = df[df[col] != "Unknown"]
    g = d.groupby(col).agg(n=("Severe", "size"), risk=("Severe", "mean"))
    return g[g["n"] >= min_n].sort_values("risk", ascending=False)


def overview():
    page_header("Road collision severity in Great Britain",
                "AccidentIQ learns from police-recorded road collisions (DfT STATS19) to predict how severe a "
                "collision is likely to be, and shows where and when the risk is highest.")

    st.markdown("### How to use this dashboard")
    st.caption("Use the menu on the left to move between pages.")
    guide_cards([("Explore Risk", "Choose an area and a time of day, then find the collisions on the map."),
                 ("Predict", "Describe a road situation and see which severity level the model expects."),
                 ("Model Performance", "Check how often the predictions were right on collisions the model never saw.")])

    sev_fs = acc["Severe"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collisions analysed", f"{len(acc):,}", help="Random sample of the DfT STATS19 collision records.")
    c2.metric("Years covered", f"{YEARS[0]}–{YEARS[1]}")
    c3.metric("Fatal + Serious share", pct(sev_fs), help="Share of collisions recorded as Fatal or Serious.")
    c4.metric("Prediction model", best_model, help=f"{best_model} with {best_method} and a decision rule.")

    st.markdown("### What the data says")
    sev_legend()
    peak_hour = int(acc["Hour"].value_counts().idxmax())
    rush_share = acc["Hour"].isin(RUSH_HOURS).mean()
    rush_txt = (f"Rush hours (7–9 am, 4–8 pm) are {len(RUSH_HOURS) / 24:.0%} of the day but have {pct(rush_share)} "
                "of collisions." if rush_share > len(RUSH_HOURS) / 24 else "The busiest hour of the day.")
    facts = [("Busiest hour", f"{peak_hour:02d}:00", rush_txt, None)]
    wx = risk_table(acc, "weather_conditions_label") if has("weather_conditions") else pd.DataFrame()
    if len(wx):
        facts.append(("Highest-risk weather", str(wx.index[0]),
                      f"{pct(wx.iloc[0]['risk'])} of these collisions are Fatal or Serious (overall {pct(sev_fs)}).", None))
    if has("police_force"):
        forces = acc["police_force_label"].value_counts()
        facts.append(("Most collisions", str(forces.index[0]), f"{pct(forces.iloc[0] / len(acc))} of all collisions.", None))
    fact_cards(facts)

    left, right = st.columns(2)
    sev = acc["Severity Label"].value_counts().reindex(SEV_ORDER).reset_index()
    sev.columns = ["Severity", "Collisions"]
    fig = px.pie(sev, names="Severity", values="Collisions", hole=0.58, color="Severity", color_discrete_map=SEV_COLOR,
                 category_orders={"Severity": SEV_ORDER}, title="Share of collisions by severity")
    fig.update_traces(textinfo="percent", textfont_size=14)
    show(style(fig, 360), left)
    if len(wx):
        wx8 = wx.head(8).iloc[::-1].reset_index()
        show(style(px.bar(wx8, x="risk", y="weather_conditions_label", orientation="h", color_discrete_sequence=[AMBER],
                          title="Weather with the highest Fatal + Serious share", labels={"weather_conditions_label": ""})
                   .update_xaxes(tickformat=".0%", title="Fatal + Serious share"), 360), right)
        right.caption("Only weather types with at least 100 collisions.")

    heat = (acc.groupby(["Weekday", "Hour"]).size().unstack(fill_value=0)
            .reindex(index=DAYS, columns=range(24), fill_value=0))
    show(style(px.imshow(heat, aspect="auto", color_continuous_scale=HEAT_SCALE,
                         labels=dict(x="Hour of day (0 = midnight)", y="", color="Collisions"),
                         title="When collisions happen (darker = more collisions)"), 330))
    st.caption("Data: DfT road safety data (STATS19), Great Britain, random sample.")


# ================================================================= page 2: Explore Risk
GB_LAT, GB_LON = (49.8, 61.0), (-9.0, 2.2)       # points outside Great Britain are bad coordinates: ignore them
ALL_GB = "All of Great Britain"


def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def fit_view(lat, lon, w=1000, h=560):
    """Centre and zoom so the map opens exactly on the collisions that are shown (not on a fixed view)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if len(lat) >= 30:        # ignore the 1% most distant points, so one stray record cannot zoom the map out
        lo_lat, hi_lat = np.percentile(lat, [1, 99])
        lo_lon, hi_lon = np.percentile(lon, [1, 99])
    else:
        lo_lat, hi_lat, lo_lon, hi_lon = lat.min(), lat.max(), lon.min(), lon.max()
    lat_frac = max((merc_y(hi_lat) - merc_y(lo_lat)) / (2 * math.pi), 1e-5)
    lon_frac = max((hi_lon - lo_lon) / 360, 1e-5)
    pad = 1.35
    zoom = min(math.log2(h / (512 * lat_frac * pad)), math.log2(w / (512 * lon_frac * pad)))
    return dict(lat=float((lo_lat + hi_lat) / 2), lon=float((lo_lon + hi_lon) / 2)), float(min(max(zoom, 4.0), 12.5))


def map_style():
    """A light or dark base map to match the theme (falls back to OpenStreetMap on older Streamlit)."""
    try:
        return "carto-darkmatter" if st.context.theme.type == "dark" else "carto-positron"
    except Exception:
        return "open-street-map"


def collision_map(d, show_sev, mode, height=560):
    """Map of the collisions in `d` for the chosen severity levels. Returns (figure, points shown, points matching)."""
    d = d[d["Severity Label"].isin(show_sev)].dropna(subset=["latitude", "longitude"])
    d = d[d["latitude"].between(*GB_LAT) & d["longitude"].between(*GB_LON)]
    if d.empty:
        return None, 0, 0
    total = len(d)
    center, zoom = fit_view(d["latitude"], d["longitude"], h=height)
    base = dict(zoom=zoom, center=center)

    if mode == "Heat map":
        s = d if total <= 15000 else d.sample(15000, random_state=1)
        fn = getattr(px, "density_map", None)
        kw = dict(map_style=map_style()) if fn else dict(mapbox_style=map_style())
        fn = fn or px.density_mapbox
        fig = fn(s, lat="latitude", lon="longitude", radius=14, opacity=0.85, **base, **kw,
                 color_continuous_scale=[[0, "rgba(245,158,11,0)"], [0.5, AMBER], [1, RED]])
        fig.update_coloraxes(showscale=False)
    else:
        parts = []                                       # every Fatal collision is always drawn; the common levels are sampled
        for label, cap in (("Fatal", None), ("Serious", 4000), ("Slight", 3000)):
            p = d[d["Severity Label"] == label]
            parts.append(p if (cap is None or len(p) <= cap) else p.sample(cap, random_state=1))
        s = pd.concat(parts).assign(Dot=lambda x: x["Severity Label"].map({"Fatal": 3, "Serious": 2, "Slight": 1}))
        s["Area"] = s["police_force_label"] if "police_force_label" in s else ""
        s["When"] = s["Weekday"].astype(str) + " " + s["Hour"].astype(str).str.zfill(2) + ":00"
        s["Weather"] = s["weather_conditions_label"] if "weather_conditions_label" in s else ""
        hover = {"Area": True, "When": True, "Weather": True, "Dot": False, "latitude": False, "longitude": False,
                 "Severity Label": False}
        fn = getattr(px, "scatter_map", None)
        kw = dict(map_style=map_style()) if fn else dict(mapbox_style=map_style())
        fn = fn or px.scatter_mapbox
        fig = fn(s, lat="latitude", lon="longitude", color="Severity Label", color_discrete_map=SEV_COLOR,
                 category_orders={"Severity Label": ["Slight", "Serious", "Fatal"]}, size="Dot", size_max=11,
                 opacity=0.8, hover_name="Severity Label", hover_data=hover, **base, **kw)
        fig.update_layout(legend=dict(orientation="h", y=1.03, x=0, title=None))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=34, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13))
    return fig, len(s), total


def explorer():
    page_header("Explore risk",
                "Choose an area and a time. The map zooms to your choice so you can find where collisions happened. "
                "These are past collisions, not a forecast.")

    f1, f2, f3 = st.columns([2, 2, 1.4])
    areas = sorted(acc["police_force_label"].unique()) if has("police_force") else []
    area = f1.selectbox("1. Area (police force)", [ALL_GB] + areas, help="Click and type to search. The map zooms to the area.")
    hours = f2.slider("2. Time of day", 0, 23, (0, 23), help="0 = midnight, 17 = 5 pm. Drag both ends to choose a period.")
    days = f3.selectbox("3. Days", ["All days", "Weekdays", "Weekends"])
    weather_sel = []
    if has("weather_conditions"):
        with st.expander("More filters"):
            wopts = acc.loc[acc["weather_conditions_label"] != "Unknown", "weather_conditions_label"].value_counts().index.tolist()
            weather_sel = st.multiselect("Weather", wopts, placeholder="All weather")

    f = acc
    if area != ALL_GB:
        f = f[f["police_force_label"] == area]
    if weather_sel:
        f = f[f["weather_conditions_label"].isin(weather_sel)]
    f = f[f["Hour"].between(hours[0], hours[1])]
    if days == "Weekdays":
        f = f[f["Weekend"] == 0]
    elif days == "Weekends":
        f = f[f["Weekend"] == 1]

    if f.empty:
        st.warning("No collisions match these choices. Try a wider time range or another area.")
        return
    if len(f) < 100:
        note(f"Only <b>{len(f):,}</b> matching collisions, so treat the percentages as rough.", warn=True)

    overall, scen = acc["Severe"].mean(), f["Severe"].mean()
    fat_all, fat_scen = (acc["Severity"] == 1).mean(), (f["Severity"] == 1).mean()
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching collisions", f"{len(f):,}", f"{len(f) / len(acc):.1%} of the sample", delta_color="off")
    m2.metric("Fatal + Serious share", pct(scen), f"{(scen - overall) * 100:+.1f} pts vs all collisions",
              delta_color="inverse", help="Higher than average is shown in red.")
    m3.metric("Fatal share", f"{fat_scen:.1%}", f"{(fat_scen - fat_all) * 100:+.2f} pts vs all collisions",
              delta_color="inverse")

    st.markdown(f"### Map: {area}")
    if has("latitude") and has("longitude"):
        o1, o2 = st.columns([3, 2])
        show_sev = o1.multiselect("Show on the map", SEV_ORDER, default=["Fatal", "Serious"],
                                  help="Slight collisions are very many, so they are hidden at first.")
        mode = o2.radio("Map type", ["Dots", "Heat map"], horizontal=True,
                        help="Dots = each collision. Heat map = where collisions are most concentrated.")
        if not show_sev:
            st.info("Choose at least one severity level to see the map.")
        else:
            fig, shown, total = collision_map(f, show_sev, mode)
            if fig is None:
                st.info("No collisions with a map position match these choices.")
            else:
                show(fig, config={"scrollZoom": True, "displaylogo": False,
                                  "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
                st.caption("Scroll or pinch to zoom, drag to move. "
                           + (f"Showing {shown:,} of {total:,} matching collisions (every Fatal one is shown)."
                              if (shown < total and mode == "Dots") else f"{total:,} collisions with a map position."))
    else:
        st.info("The data has no map positions (latitude and longitude).")

    left, right = st.columns(2)

    def share(d):
        return d["Severity Label"].value_counts(normalize=True).reindex(SEV_ORDER).fillna(0).values

    mix = pd.DataFrame({"Severity": SEV_ORDER, "Your choice": share(f), "All collisions": share(acc)}).melt(
        id_vars="Severity", var_name="Group", value_name="Share")
    show(style(px.bar(mix, x="Severity", y="Share", color="Group", barmode="group",
                      color_discrete_sequence=[ACCENT, GREY], category_orders={"Severity": SEV_ORDER},
                      title="Severity mix: your choice vs all collisions")
               .update_yaxes(tickformat=".0%", title="Share of collisions")), left)
    hr = f.groupby("Hour").size().reindex(range(24), fill_value=0).reset_index(name="Collisions")
    show(style(px.area(hr, x="Hour", y="Collisions", color_discrete_sequence=[ACCENT], title="Collisions by hour of day")
               .update_xaxes(title="Hour of day (0 = midnight)")), right)


# ================================================================= page 3: Predict
TIME_FEATS = {"Hour", "Day", "Month", "Weekend", "Peak_Hour", "day_of_week", "Day_of_Week"}
SPEED_LIMITS = [20, 30, 40, 50, 60, 70]
GROUPS = [        # (title of the group, the predictors that belong in it)
    ("Where", ["police_force", "urban_or_rural_area", "trunk_road_flag"]),
    ("The road", ["first_road_class", "road_type", "speed_limit", "junction_detail", "junction_control",
                  "second_road_class", "pedestrian_crossing"]),
    ("Conditions", ["light_conditions", "weather_conditions", "road_surface_conditions",
                    "special_conditions_at_site", "carriageway_hazards"]),
    ("Who is involved", ["number_of_vehicles", "n_motorcycles", "n_pedal_cycles", "n_bus_coach",
                         "n_goods_vehicles", "youngest_driver_age", "oldest_driver_age", "pedestrian_involved"]),
]
INT_WIDGETS = {   # min, max, default
    "number_of_vehicles": (1, 12, 2), "n_motorcycles": (0, 6, 0), "n_pedal_cycles": (0, 6, 0),
    "n_bus_coach": (0, 4, 0), "n_goods_vehicles": (0, 6, 0), "youngest_driver_age": (16, 100, 30),
    "oldest_driver_age": (16, 100, 45)}
AUTO = "auto"


def _patch_old_imputers(obj, _seen=None):
    """A model saved with an older scikit-learn lacks SimpleImputer._fill_dtype, which newer versions need.
    Re-create it from the fitted statistics so the old file still works. (Best fix: re-export the model
    from the notebook with the same scikit-learn version that runs the dashboard.)"""
    _seen = set() if _seen is None else _seen
    if id(obj) in _seen:
        return
    _seen.add(id(obj))
    if type(obj).__name__ == "SimpleImputer" and not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
        obj._fill_dtype = obj.statistics_.dtype
    kids = []
    for attr in ("steps", "transformers_", "transformers"):
        for item in getattr(obj, attr, None) or []:
            kids.extend(x for x in (item[1:] if isinstance(item, tuple) else (item,)) if hasattr(x, "__dict__"))
    kids.extend(v for v in getattr(obj, "__dict__", {}).values() if hasattr(v, "fit") or hasattr(v, "steps"))
    for k in kids:
        _patch_old_imputers(k, _seen)


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(folder, stamp):
    """stamp = modified time of the model files, so a re-exported model is picked up without restarting the app."""
    import joblib
    for d in (Path(folder), HERE):          # the saved model needs stats19_models.py (WeightedRule, XGBSeverity)
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    pipe = joblib.load(Path(folder) / MODEL_FILE)
    _patch_old_imputers(pipe)
    settings = json.loads((Path(folder) / SETTINGS_FILE).read_text(encoding="utf-8"))
    return pipe, settings


def load_for_page():
    """Load the saved model + settings, or show a clear message and return None."""
    gone = [n for n in (MODEL_FILE, SETTINGS_FILE) if not (Path(folder) / n).exists()]
    if gone:
        note("<b>This page needs more files</b> in the data folder: "
             + ", ".join(f"<code>{html.escape(n)}</code>" for n in gone)
             + ". The notebook creates them (Cell D re-exports them for the final model).", warn=True)
        return None
    try:
        stamp = max((Path(folder) / n).stat().st_mtime for n in (MODEL_FILE, SETTINGS_FILE))
        return load_model(folder, stamp)
    except Exception as e:      # usually a missing stats19_models.py or a library-version mismatch
        st.error("The saved model could not be loaded. Check that `stats19_models.py` is in the same folder as app.py "
                 "and that scikit-learn, xgboost (and lightgbm, imbalanced-learn) have the same versions as in the "
                 f"notebook (see the versions in {SETTINGS_FILE}). Details: {type(e).__name__}: {e}")
        return None


def model_columns(pipe, settings):
    """The predictors the saved model expects, in order."""
    inner = getattr(pipe, "pipeline", pipe)
    cols = getattr(inner.named_steps["prep"], "feature_names_in_", None)
    return list(cols) if cols is not None else list(settings["features"])


def time_values(when, hour):
    dow = ((when.weekday() + 1) % 7) + 1                 # STATS19: 1 = Sunday ... 7 = Saturday
    return {"Hour": float(hour), "Day": float(when.day), "Month": float(when.month), "day_of_week": float(dow),
            "Day_of_Week": float(dow), "Weekend": float(dow in (1, 7)), "Peak_Hour": float(hour in RUSH_HOURS)}


def light_code(when, hour):
    """Rough daylight for Great Britain from the date and hour: 1 = daylight, 4 = darkness with street lights."""
    doy = when.timetuple().tm_yday
    day_len = 11.95 + 4.85 * math.cos(2 * math.pi * (doy - 172) / 365)
    return 1.0 if (12 - day_len / 2) <= hour + 0.5 < (12 + day_len / 2) else 4.0


def build_frame(cols, base_vals, times):
    """One input row per (date, hour, overrides), built like the training data. Anything the page does not set is
    left empty, and the model's own imputer fills it exactly as in training."""
    rows = []
    for when, hour, over in times:
        r = {**base_vals, **time_values(when, hour), **over}
        rows.append({c: r.get(c, np.nan) for c in cols})
    return pd.DataFrame(rows, columns=cols).astype(float)


def feature_widgets(prefix, cols, settings):
    """One input per model predictor that is not date or hour. Returns {predictor: value}.
    Light conditions default to 'Automatic' (worked out from the date and hour)."""
    cat_opts = settings.get("categorical_options", {})
    ranges = settings.get("numeric_ranges", {})
    binary = set(settings.get("binary_features", []))
    vals = {}
    todo = [f for f in cols if f not in TIME_FEATS]
    groups = [(t, [f for f in fs if f in todo]) for t, fs in GROUPS]
    groups.append(("Other details", [f for f in todo if all(f not in fs for _, fs in GROUPS)]))
    for gi, (title, feats) in enumerate(groups):
        if not feats:
            continue
        with st.expander(title, expanded=(gi < 2)):
            for f in feats:
                key, label = f"{prefix}_{f}", fname(f)
                if f in cat_opts or f in CODE_LABELS:
                    opts = [int(v) if float(v).is_integer() else float(v) for v in
                            (cat_opts.get(f) or sorted(acc[f].dropna().unique()))]
                    opts = sorted(opts, key=lambda v, f=f: code_label(f, v)) if f == "police_force" else sorted(opts)
                    if f == "light_conditions":
                        vals[f] = st.selectbox(label, [AUTO] + opts, index=0, key=key,
                                               format_func=lambda v, f=f: "Automatic (from the date and hour)"
                                               if v == AUTO else code_label(f, v))
                        continue
                    mode = acc[f].mode().iloc[0] if (f in acc.columns and acc[f].notna().any()) else opts[0]
                    idx = opts.index(int(mode)) if int(mode) in opts else 0
                    vals[f] = float(st.selectbox(label, opts, index=idx, key=key,
                                                 format_func=lambda v, f=f: code_label(f, v)))
                elif f == "speed_limit":
                    vals[f] = float(st.selectbox(label + " (mph)", SPEED_LIMITS, index=1, key=key))
                elif f in INT_WIDGETS:
                    lo, hi, dflt = INT_WIDGETS[f]
                    med = ranges.get(f, {}).get("median")
                    if med is not None and lo <= med <= hi and f.endswith("_age"):
                        dflt = int(round(med))
                    vals[f] = float(st.number_input(label, lo, hi, dflt, step=1, key=key))
                elif f in binary:
                    vals[f] = float(st.checkbox(label, key=key))
                else:
                    r_ = ranges.get(f, {})
                    vals[f] = float(st.number_input(label, value=float(r_.get("median", 0.0)), key=key))
    if "youngest_driver_age" in vals and "oldest_driver_age" in vals and vals["youngest_driver_age"] > vals["oldest_driver_age"]:
        st.warning("The youngest driver cannot be older than the oldest driver; the model will still score it.")
    return vals


def base_rates(classes):
    base = acc["Severity"].value_counts(normalize=True).reindex(classes).fillna(0)
    return base, float(base[[c for c in classes if c <= 2]].sum())


def score_bars(classes, proba, base, top):
    """Horizontal bars: the bar is the model's score; the thin mark shows how common the level is in the data."""
    rows = []
    for c, p in zip(classes, proba):
        rows.append(
            f'<div class="bar-row"><div class="bar-top"><span><span class="name">{SEV_LABEL[c]}</span>'
            f'<span class="desc">{SEV_PLAIN[c]}</span></span><span class="val">{p:.0%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{SEV_COLOR[SEV_LABEL[c]]}"></div>'
            f'<div class="mark" style="left:{base[c] * 100:.1f}%" title="How common this level is in the data"></div>'
            f'</div></div>')
    st.markdown('<div class="bars">' + "".join(rows) + "</div>", unsafe_allow_html=True)


def risk_curve(x, y, base, xtitle, mark, title, xticks=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Fatal + Serious score", line=dict(color=ACCENT, width=3),
                             marker=dict(size=6), hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[mark[0]], y=[mark[1]], mode="markers", name="Your choice",
                             marker=dict(size=15, color=AMBER, line=dict(width=2, color="white")),
                             hovertemplate="%{x}: %{y:.0%}<extra>Your choice</extra>"))
    fig.add_hline(y=base, line_dash="dash", line_color="#8892a6",
                  annotation_text=f"Usual share in the data ({base:.0%})", annotation_position="bottom right")
    fig.update_yaxes(tickformat=".0%", title="Fatal + Serious score", rangemode="tozero")
    fig.update_xaxes(title=xtitle, **({"tickmode": "array", "tickvals": xticks[0], "ticktext": xticks[1]} if xticks else {}))
    fig.update_layout(title=title)
    return style(fig, 340)


def predictor():
    page_header("Predict severity",
                "Describe a collision, today or on a future date. The model shows which severity level the details "
                "point to. Change any detail and the result updates straight away.")
    loaded = load_for_page()
    if loaded is None:
        return
    pipe, settings = loaded
    cols = model_columns(pipe, settings)
    model_name = settings.get("best_model", best_model)
    balancing = settings.get("best_balancing", best_method)

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("### 1. Describe the situation")
        when = st.date_input("Date", value=date.today(), key="pr_date", help="Any date, past or future.")
        hour = st.slider("Hour of day", 0, 23, 17, key="pr_hour", help="0 = midnight, 17 = 5 pm")
        vals = feature_widgets("pr", cols, settings)

    auto_light = vals.get("light_conditions") == AUTO
    fixed = {k: v for k, v in vals.items() if v != AUTO}

    def over(d, h):
        return {"light_conditions": light_code(d, h)} if (auto_light and "light_conditions" in cols) else {}

    X = build_frame(cols, fixed, [(when, hour, over(when, hour))])
    proba = pipe.predict_proba(X)[0]
    classes = [int(c) for c in pipe.classes_]
    top = int(pipe.predict(X)[0])                      # the decision rule is applied inside predict()
    base, base_fs = base_rates(classes)
    hi_idx = [i for i, c in enumerate(classes) if c <= 2]
    hi_score = float(sum(proba[i] for i in hi_idx))

    with right:
        st.markdown("### 2. What the model expects")
        fact_cards([("Predicted level", SEV_LABEL[top], f"{SEV_PLAIN[top].capitalize()}", SEV_COLOR[SEV_LABEL[top]]),
                    ("Leaning to Fatal or Serious", pct(hi_score),
                     f"{'Above' if hi_score > base_fs else 'Below'} the usual {pct(base_fs)}", None)])
        score_bars(classes, proba, base, top)
        st.caption("Bar = the model's score for each level. Thin mark = how common that level is in the data.")

        # how the score changes through the chosen day and through the chosen year
        day_X = build_frame(cols, fixed, [(when, h, over(when, h)) for h in range(24)])
        day_hi = pipe.predict_proba(day_X)[:, hi_idx].sum(axis=1)
        months = [date(when.year, m, 15) for m in range(1, 13)]
        yr_X = build_frame(cols, fixed, [(d, hour, over(d, hour)) for d in months])
        yr_hi = pipe.predict_proba(yr_X)[:, hi_idx].sum(axis=1)
        mnames = [d.strftime("%b") for d in months]
        t_day, t_year = st.tabs(["Through the day", "Through the year"])
        with t_day:
            show(risk_curve(list(range(24)), day_hi, base_fs, "Hour of day (0 = midnight)", (hour, float(day_hi[hour])),
                            f"Fatal + Serious score across {when:%d %B %Y}",
                            xticks=(list(range(0, 24, 3)), [f"{h:02d}" for h in range(0, 24, 3)])))
        with t_year:
            show(risk_curve(mnames, yr_hi, base_fs, "Month", (mnames[when.month - 1], float(yr_hi[when.month - 1])),
                            f"Fatal + Serious score across {when.year} (15th of each month, {hour:02d}:00)"))
        note("<b>Read with care:</b> these are the model's scores, not real-world chances. Fatal collisions are rare "
             f"and the hardest to spot: on unseen data the model caught {pct(pb['Fatal_recall'])} of real Fatal "
             f"collisions, and {pct(pb['Fatal_precision'])} of its Fatal alerts were real. Future dates assume your "
             "inputs; the model does not know the future weather or road changes.", warn=True)
        st.caption(f"Model: {model_name} with {balancing} and a decision rule.")


# ================================================================= page 4: Model Performance
def class_table(p, pcol):
    """Precision / recall / F1 / support per severity level for the predictions in column `pcol`."""
    rows = []
    for k in (1, 2, 3):
        actual, said = (p["Actual_Severity"] == k), (p[pcol] == k)
        tp, n_act, n_said = int((actual & said).sum()), int(actual.sum()), int(said.sum())
        rec = tp / n_act if n_act else np.nan
        prec = tp / n_said if n_said else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (n_act and n_said and (prec + rec) > 0) else (0.0 if n_act else np.nan)
        rows.append({"Severity": SEV_LABEL[k], "Precision": prec, "Recall": rec, "F1": f1, "Support": n_act})
    return pd.DataFrame(rows)


def test_tab():
    note("<b>In plain words:</b> 20% of the collisions were hidden from the model while it learned. We then asked it to "
         "guess their severity and compared its guesses with what really happened.")
    a, b, c, d = st.columns(4)
    a.metric("Average catch rate", pct(pb["Macro_recall"]), f"{(pb['Macro_recall'] - BASE_RECALL) * 100:+.0f} pts vs always guessing Slight",
             delta_color="off", help=HELP["recall"])
    b.metric("Balanced score (F1)", pct(pb["Macro_F1"]), f"{(pb['Macro_F1'] - BASE_F1) * 100:+.0f} pts vs always guessing Slight",
             delta_color="off", help=HELP["f1"])
    c.metric("Fatal collisions caught", pct(pb["Fatal_recall"]), f"{pct(pb['Fatal_precision'])} of Fatal alerts are real",
             delta_color="off", help=HELP["fatal"])
    d.metric("Overall accuracy", pct(pb["Accuracy"]), f"Always guessing Slight: {pct(BASE_ACC)}", delta_color="off", help=HELP["acc"])
    st.caption(f"Final model: {best_model} with {best_method} and a decision rule. “Always guessing Slight” is right "
               f"{pct(BASE_ACC)} of the time but never finds a Fatal or Serious collision, so accuracy alone is not the goal.")

    left, right = st.columns(2)
    mat = (pd.crosstab(pred["Actual_Severity"], pred["Best_Model_Predicted"]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0))
    m_pct = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
    m_pct.index = [SEV_LABEL[i] for i in m_pct.index]
    m_pct.columns = [SEV_LABEL[i] for i in m_pct.columns]
    show(style(px.imshow(m_pct, text_auto=".0%", color_continuous_scale=BLUE_SCALE, zmin=0, zmax=1,
                         labels=dict(x="What the model predicted", y="What really happened", color="Share"),
                         title="Predicted vs what really happened (each row = 100%)").update_coloraxes(showscale=False), 380), left)

    cmp_ = pd.concat([pick_row(T, n, BESTM[n]).to_frame().T for n in MODELS], ignore_index=True)
    cmp_["Option"] = cmp_["Model"] + "<br>(" + cmp_["Method"] + ")"
    for col in ("Macro_recall", "Macro_F1", "ROC_AUC"):
        cmp_[col] = pd.to_numeric(cmp_[col])
    pl = cmp_.rename(columns={"Macro_recall": "Catch rate", "Macro_F1": "Balanced score (F1)", "ROC_AUC": "Ranking quality (AUC)"})
    pl = pl.melt(id_vars="Option", value_vars=["Catch rate", "Balanced score (F1)", "Ranking quality (AUC)"], var_name="Score", value_name="Value")
    show(style(px.bar(pl, x="Option", y="Value", color="Score", barmode="group",
                      color_discrete_sequence=[ACCENT, AMBER, GREY], title="The four models on test data")
               .update_yaxes(range=[0, 1], tickformat=".0%", title="Score").update_xaxes(title="")), right)

    st.markdown("### Results per severity level")
    r = class_table(pred, "Best_Model_Predicted").set_index("Severity")
    r = r.rename(columns={"Recall": "Recall (catch rate)", "Support": "Real cases in test data"})
    html_table(r, {"Precision": "{:.1%}", "Recall (catch rate)": "{:.1%}", "F1": "{:.1%}", "Real cases in test data": "{:,.0f}"})
    st.caption("The model does best on the common Slight level. Fatal is the hardest to catch and to alert correctly because it is rare.")
    with st.expander("What do these words mean?"):
        st.markdown(
            "- **Recall (catch rate):** of the real collisions at a level, how many the model spotted.\n"
            "- **Precision:** when the model says a level, how often it is right.\n"
            "- **F1 (balanced score):** one number that balances precision and recall.\n"
            "- **AUC (ranking quality):** how well the model puts riskier cases above safer ones (0.5 = guessing, 1.0 = perfect).\n"
            "- **Average:** every severity level counts equally, even the rare Fatal one.")


def build_tab():
    dr = SETTINGS.get("decision_rule", {})
    w = dr.get("weights_fatal_serious_slight")
    floor = dr.get("accuracy_floor", 0.75)
    rule = (f" The decision rule multiplies the scores for Fatal by <b>{w[0]:.2f}</b> and Serious by <b>{w[1]:.2f}</b> "
            f"before choosing a level, keeping accuracy at or above {floor:.0%}.") if w else ""
    note(f"<b>In plain words:</b> four AI models were each tried with five ways of handling the rare severe collisions and "
         f"compared on the training data only, so the test data stayed unseen. The best was <b>{html.escape(best_model)}</b> "
         f"with <b>{html.escape(best_method)}</b>.{rule}")

    cvp = CT.copy()
    cvp["Model"] = pd.Categorical(cvp["Model"], MODELS, ordered=True)
    show(style(px.bar(cvp.sort_values("Model"), x="Model", y="Macro_F1", color="Method", barmode="group",
                      color_discrete_map=METHOD_COLOR, title="Balanced score (F1) of every model and balancing option, training data")
               .update_yaxes(tickformat=".0%", title="Macro F1 (cross-validation)").update_xaxes(title="")))

    with st.expander("See all scores"):
        board = CT.copy()
        board["Model · balancing option"] = board["Model"] + " · " + board["Method"]
        board.loc[(board["Model"] == best_model) & (board["Method"] == best_method), "Model · balancing option"] += "  ★"
        board = board.sort_values("Selection", ascending=False).set_index("Model · balancing option")[
            ["Accuracy", "Macro_precision", "Macro_recall", "Macro_F1", "MCC", "Selection"]]
        board.columns = ["Accuracy", "Precision", "Recall", "F1", "MCC", "Overall score"]
        html_table(board, {"MCC": "{:.3f}", "*": "{:.1%}"}, highlight_max=True)
        st.caption("★ = the model used in this dashboard. Overall score = average of recall and F1 (training data, "
                   "cross-validation). Differences of about 0.002 or less are ties.")

    if imp is not None and (imp["Model"] == best_model).any():
        top = imp[imp["Model"] == best_model].sort_values("Importance", ascending=False).head(10).iloc[::-1].copy()
        top["Feature"] = top["Feature"].map(fname)
        show(style(px.bar(top, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=BLUE_SCALE,
                          title=f"What {best_model} pays most attention to (top 10)")
                   .update_xaxes(tickformat=".0%", title="Share of the model's decisions").update_yaxes(title="")
                   .update_coloraxes(showscale=False), 400))
        st.caption("This shows what the model relies on, not what causes a severe collision.")


def performance():
    page_header("Model performance",
                "How well does the model work, and how was it built? The first tab uses collisions it never saw "
                "while learning, which is the honest test.")
    t1, t2 = st.tabs(["Test results", "How the model was built"])
    with t1:
        test_tab()
    with t2:
        build_tab()


# ================================================================= navigation: the menu on the LEFT
brand()
PAGES = [
    st.Page(overview, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(explorer, title="Explore Risk", icon="🗺️", url_path="explore"),
    st.Page(predictor, title="Predict", icon="🔮", url_path="predict"),
    st.Page(performance, title="Model Performance", icon="📊", url_path="performance"),
]
try:
    nav = st.navigation(PAGES, position="sidebar")
except TypeError:           # Streamlit 1.36 - 1.45: the sidebar menu is already the default
    nav = st.navigation(PAGES)
st.sidebar.caption("Tip: hover the ⓘ icons for a short explanation.")
nav.run()
