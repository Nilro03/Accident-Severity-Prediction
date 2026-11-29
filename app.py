"""
AccidentIQ - Road Collision Severity Dashboard (Streamlit), STATS19 edition

Run:  streamlit run app.py
Needs Streamlit >= 1.46 for the real top menu (older versions fall back to the sidebar menu).

Folder layout (everything the notebook exported goes in ONE folder, either  data/  next to app.py,
the folder of app.py itself, or the folder named in the environment variable STATS19_DIR):
    app.py
    stats19_models.py             (written by notebook section 10: the saved model needs it)
    requirements.txt
    STATS19_Streamlit_Cleaned_150K.csv        } needed by every page
    STATS19_Streamlit_Test_Predictions.csv    }   (Cell D re-exports the predictions of the FINAL model)
    STATS19_v6_All_Results.csv                }   (written by Cell B)
    STATS19_Balancing_Summary.csv             optional (Model Training page)
    STATS19_Feature_Importance.csv            optional (Model Training page)
    STATS19_Best_Model.joblib                 } needed by Predict Severity and Future Scenario
    STATS19_Streamlit_Model_Settings.json     }   (both re-exported by Cell D)

The dashboard follows the FINAL model chosen at the end of the notebook (Cell D: XGBoost + its best balancing
option + decision rule). Nothing about the model is hard-coded: name, balancing option, decision-rule weights and
the list of predictors are read from the exported files, so re-running Cell D with another model just works.

THEME: there is ONE theme control - Streamlit's own  (top-right menu) > Settings > Theme.
The dashboard follows it automatically. Do NOT add a [theme] section to .streamlit/config.toml.
"""
import html
import inspect
import json
import math
import os
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ================================================================= setup
st.set_page_config(page_title="AccidentIQ - Collision Severity Prediction", page_icon="🚦", layout="wide",
                   initial_sidebar_state="auto")

HERE = Path(__file__).parent

# STATS19 severity classes (collision_severity): 1 = Fatal, 2 = Serious, 3 = Slight
SEV_LABEL = {1: "Fatal", 2: "Serious", 3: "Slight"}
SEV_ORDER = list(SEV_LABEL.values())
SEV_PLAIN = {1: "someone died", 2: "serious injury", 3: "slight injury"}
SEV_SHORT = {1: "fatal", 2: "serious", 3: "slight"}
# STATS19 day_of_week: 1 = Sunday ... 7 = Saturday
DOW = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]          # same rule as the notebook: 07:00-09:59 and 16:00-19:59

# Mid-tone colours that stay readable on BOTH the light and the dark theme
ACCENT, GREEN, ORANGE, RED, GREY, BLUE = "#2E9BD6", "#22B07D", "#F59E0B", "#EF4444", "#8A94A6", "#4F6BED"
CYAN = ACCENT
SEV_COLOR = {"Fatal": RED, "Serious": ORANGE, "Slight": GREEN}
METHOD_COLOR = {"No balancing": GREY, "Class weights": ORANGE, "SMOTE (simple)": CYAN, "SMOTENC": BLUE,
                "Borderline-SMOTE": GREEN}
NEUTRAL = "rgba(128,128,128,.18)"       # tracks / land / grid: a translucent grey works on any background
ACCENT_SCALE = [[0, "rgba(46,155,214,.10)"], [1, ACCENT]]                       # low = almost transparent
HEAT_SCALE = [[0, "rgba(245,158,11,.08)"], [0.55, ORANGE], [1, RED]]

MODEL_ORDER = ["Random Forest", "SVM", "LightGBM", "XGBoost"]
CVS, TES = "CV (out-of-fold)", "Test"            # values of the "Set" column in STATS19_v6_All_Results.csv

# Short plain-language explanations shown as "?" tooltips
HELP = {
    "recall": "Out of all REAL collisions of a severity level, the share the model correctly spotted. "
              "Averaged over the three levels, so the rare Fatal level counts as much as the common Slight one.",
    "f1": "One balanced score that combines 'how often an alert is right' (precision) and 'how many real cases "
          "are caught' (recall). Averaged over the three levels. Higher is better.",
    "auc": "How well the model ranks riskier collisions above safer ones. 0.5 = pure guessing, 1.0 = perfect.",
    "acc": "Share of all predictions that were exactly right. It can look high simply because most collisions "
           "are Slight.",
    "within": "Share of predictions that were exactly right or only one severity level away "
              "(e.g. said 'Serious', was 'Slight').",
    "mcc": "Matthews correlation: one number for all three classes together. 0 = no better than guessing, 1 = perfect.",
}

# Friendly names for the model's predictors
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


def code_label(col, v):
    """Plain-language label of a STATS19 code ('Unknown' for missing values)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "Unknown"
    fallback = f"{FEATURE_NAMES.get(col, col)} code {int(v)}" if col == "police_force" else f"Code {int(v)}"
    return CODE_LABELS.get(col, {}).get(int(v), fallback)


def labelled(series, col):
    return series.map(lambda v: code_label(col, v))


def fname(f):
    return FEATURE_NAMES.get(f, f)


# ================================================================= styling (theme-agnostic CSS)
# Every colour below is derived from the CURRENT text colour (currentColor) or is a translucent tint,
# so the same CSS looks right on Streamlit's light and dark themes without Python knowing which is active.
CSS = """
<style>
:root{
  --accent:#2E9BD6; --accent2:#22B07D; --warn:#F59E0B;
  --card:rgba(128,128,128,.08); --line:rgba(128,128,128,.28); --tint:rgba(46,155,214,.16);
  --shadow:rgba(0,0,0,.14);
}
@supports (color: color-mix(in srgb, red 50%, blue)){
  :root{
    --card:color-mix(in srgb, currentColor 6%, transparent);
    --line:color-mix(in srgb, currentColor 16%, transparent);
    --tint:color-mix(in srgb, var(--accent) 18%, transparent);
  }
}
/* App shell: keep Streamlit's own background (so the theme switch works) and add a soft accent glow */
.stApp{background-image:radial-gradient(1100px 520px at 88% -8%, rgba(46,155,214,.16), transparent 62%),
                        radial-gradient(900px 480px at -6% 4%, rgba(34,176,125,.09), transparent 60%);
       background-attachment:fixed;}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stAppDeployButton,footer{display:none !important;}
.block-container{padding-top:5.2rem;padding-bottom:3rem;max-width:1440px;}
html{scroll-behavior:smooth;}
h1,h2,h3,h4{letter-spacing:-.02em;}
.muted{opacity:.72;}

/* Brand bar */
.topbar{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin:0 0 18px;
        padding:4px 0 14px;border-bottom:1px solid var(--line);}
.brand{font-size:1.3rem;font-weight:800;display:flex;align-items:center;gap:10px;letter-spacing:-.02em;}
.brand .logo{display:inline-flex;align-items:center;justify-content:center;width:40px;height:40px;border-radius:12px;
             background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 6px 16px rgba(46,155,214,.35);}
.brand b{color:var(--accent);}
.tagline{font-size:.85rem;opacity:.7;}

/* Hero */
.hero{position:relative;overflow:hidden;padding:30px 34px;border-radius:22px;margin-bottom:22px;
      background:linear-gradient(125deg,rgba(46,155,214,.22),rgba(34,176,125,.10) 60%,rgba(46,155,214,.06));
      border:1px solid rgba(46,155,214,.38);box-shadow:0 12px 34px var(--shadow);}
.hero h1{font-size:clamp(1.7rem,3vw,2.5rem);margin:10px 0 8px;line-height:1.14;font-weight:800;padding:0;}
.hero p{font-size:1.02rem;margin:0;max-width:900px;line-height:1.6;opacity:.85;}
.tag{display:inline-flex;align-items:center;font-size:.7rem;letter-spacing:1.4px;font-weight:700;color:var(--accent);
     border:1px solid rgba(46,155,214,.55);border-radius:999px;padding:5px 11px;background:rgba(46,155,214,.08);}
.tag::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--accent);margin-right:8px;}

/* Cards and metric blocks */
[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stAlert"],.glass,.step,[data-testid="stExpander"]{
  background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 4px 18px var(--shadow);
  transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease;}
[data-testid="stMetric"]{padding:16px 18px;}
[data-testid="stMetricValue"]{color:var(--accent);font-weight:750;}
[data-testid="stPlotlyChart"]{padding:8px;}
[data-testid="stMetric"]:hover,.glass:hover,.step:hover{transform:translateY(-2px);border-color:rgba(46,155,214,.55);}
.glass{padding:18px 20px;height:100%;margin-bottom:1rem;}   /* the 1rem cancels Streamlit's negative bottom margin on markdown blocks */
.glass h4{margin:0 0 8px;color:var(--accent);font-size:1rem;padding:0;}
.glass p{margin:0;font-size:.92rem;line-height:1.55;opacity:.9;}
.insight .lbl{font-size:.78rem;letter-spacing:.8px;text-transform:uppercase;opacity:.65;font-weight:650;}
.insight .big{font-size:2.1rem;font-weight:800;color:var(--accent);line-height:1.15;margin:4px 0 6px;}
.callout{padding:16px 20px;border-radius:16px;margin:8px 0 18px;font-size:1rem;line-height:1.55;
         background:linear-gradient(90deg,rgba(34,176,125,.20),rgba(34,176,125,.05));border:1px solid rgba(34,176,125,.5);}
.callout.warn{background:linear-gradient(90deg,rgba(245,158,11,.20),rgba(245,158,11,.05));border-color:rgba(245,158,11,.55);}

/* Tables */
.tbl-wrap{overflow-x:auto;border-radius:14px;background:var(--card);border:1px solid var(--line);
          box-shadow:0 4px 18px var(--shadow);margin-bottom:8px;}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;}
.tbl th,.tbl td{padding:11px 14px;text-align:right;white-space:nowrap;}
.tbl th:first-child,.tbl td:first-child{text-align:left;}
.tbl thead th{background:var(--tint);font-weight:700;}
.tbl tbody th{font-weight:600;}
.tbl tbody tr + tr th,.tbl tbody tr + tr td{border-top:1px solid var(--line);}
.tbl td.best{background:var(--tint);font-weight:700;color:var(--accent);}

/* Workflow */
.steps{display:flex;gap:10px;align-items:stretch;margin:8px 0 20px;}
.step{flex:1;padding:14px;text-align:center;}
.step b{color:var(--accent);display:block;margin-bottom:5px;}
.step span{font-size:.84rem;line-height:1.4;opacity:.85;}
.arrow{align-self:center;color:var(--accent);font-size:1.1rem;}
hr{border-color:var(--line);}
button:active{transform:scale(.98);}
[data-baseweb="select"] > div:hover{border-color:var(--accent) !important;}

/* Loading */
.loader{max-width:480px;margin:32px auto;padding:24px;border-radius:16px;text-align:center;background:var(--card);border:1px solid var(--line);}
.road{position:relative;height:36px;overflow:hidden;border-bottom:2px dashed var(--line);}
.car{position:absolute;bottom:2px;font-size:1.6rem;animation:drive 1.7s linear infinite;}
@keyframes drive{0%{left:-12%;}100%{left:104%;}}
.loader-title{margin-top:12px;font-weight:700;}
.loader-sub{opacity:.65;font-size:.84rem;}
[data-testid="stProgress"] [role="progressbar"] > div{background:linear-gradient(90deg,#2E9BD6,#22B07D) !important;}

/* Animated score bars, legend chips, pop-in numbers */
.bars{display:flex;flex-direction:column;gap:16px;margin:10px 0 8px;}
.bar-top{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:.96rem;}
.bar-row .name{font-weight:700;}
.bar-row .desc{opacity:.65;font-size:.82rem;margin-left:8px;}
.bar-row .val{font-weight:800;font-variant-numeric:tabular-nums;}
.bar-row.pick .name{color:var(--accent);}
.track{position:relative;height:16px;border-radius:999px;background:var(--card);border:1px solid var(--line);margin-top:6px;}
.fill{height:100%;width:0;border-radius:999px;animation:grow 1s cubic-bezier(.2,.75,.25,1) forwards;animation-delay:var(--d,0s);}
@keyframes grow{from{width:0}to{width:var(--w)}}
.mark{position:absolute;top:-5px;bottom:-5px;width:3px;margin-left:-1px;border-radius:2px;background:currentColor;opacity:.55;}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 4px;}
.chip{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;border:1px solid var(--line);
      background:var(--card);font-size:.86rem;}
.chip i{width:10px;height:10px;border-radius:50%;display:inline-block;}
.insight .big{animation:pop .65s cubic-bezier(.2,.9,.3,1.25) backwards;}
@keyframes pop{from{opacity:0;transform:scale(.7)}to{opacity:1;transform:none}}
.loader-title{animation:pulse 1.6s ease-in-out infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}

/* Equal-height cards: every card in a row stretches to the tallest one */
[data-testid="stHorizontalBlock"]{align-items:stretch !important;}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"]{height:100%;}
[data-testid="stElementContainer"]:has(.glass),
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]){flex:1 1 auto;}
[data-testid="stElementContainer"]:has(.glass){display:flex;flex-direction:column;}
[data-testid="stElementContainer"]:has(.glass) > *,
[data-testid="stElementContainer"]:has(.glass) > * > *,
[data-testid="stElementContainer"]:has(.glass) > * > * > *{flex:1 1 auto;display:flex;flex-direction:column;}
[data-testid="stMetric"]{height:100%;}

/* Website-style top navigation bar: solid bar, logo left, links beside it, thin line underneath */
[data-testid="stHeader"]{
  border-bottom:1px solid var(--line);
  box-shadow:0 2px 14px var(--shadow);
}
[data-testid="stToolbar"]{padding:0 .5rem;}
[data-testid="stHeaderLogo"]{height:2rem;width:auto;}
[data-testid="stTopNavLinkContainer"]{gap:2px;}

/* Top navigation links: quiet text links, accent underline on the current page */
[data-testid="stTopNavLink"]{
  background:transparent !important;
  border-radius:8px !important;
  font-size:.92rem !important;
  font-weight:600 !important;
  padding:.45rem .85rem !important;
  opacity:.72;
  transition:opacity .15s ease, background .15s ease !important;
}
[data-testid="stTopNavLink"]:hover{
  opacity:1;
  background:var(--tint) !important;
}
[data-testid="stTopNavLink"][aria-current="page"]{
  opacity:1;
  background:transparent !important;
  color:var(--accent) !important;
  box-shadow:inset 0 -2px 0 var(--accent) !important;
  border-radius:0 !important;
}

[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: var(--tint) !important;
}

/* Page-in animation (each page has its own keyframe name so it replays when you switch pages) */
__ANIM__

@media(max-width:760px){
 .block-container{padding-left:1rem;padding-right:1rem;padding-top:4.6rem;}
 .hero{padding:22px 20px;border-radius:18px;}
 .hero h1{font-size:1.65rem;}
 .hero p{font-size:.94rem;}
 .steps{flex-direction:column;}
 .arrow{transform:rotate(90deg);}
}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important;}
 .fill{width:var(--w) !important;}}
</style>
"""


def page_anim_css():
    out = []
    for key, kf in (("overview", "riseA"), ("explore", "riseB"), ("training", "riseC"), ("test", "riseD"),
                    ("predict", "riseE"), ("scenario", "riseF")):
        out.append(f"@keyframes {kf}{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:none}}}}")
        out.append(f".st-key-page_{key}>*{{animation:{kf} .6s cubic-bezier(.2,.75,.25,1) backwards}}")
        for i in range(2, 21):
            out.append(f".st-key-page_{key}>*:nth-child({i}){{animation-delay:{min((i - 1) * 60, 800)}ms}}")
    return "".join(out)


st.markdown(CSS.replace("__ANIM__", page_anim_css()), unsafe_allow_html=True)

LOADER_SECONDS = 1.6      # how long the first-load animation plays at least (set to 0 to skip the pause)


def loader_html(title, sub=""):
    return ('<div class="loader"><div class="road"><span class="car">🚗</span></div>'
            f'<div class="loader-title">{html.escape(title)}</div><div class="loader-sub">{html.escape(sub)}</div></div>')


LOADER = loader_html("Loading accident data…", "Reading the result files exported from the notebook")


@contextmanager
def loading(title, sub=""):
    """Show the driving-car animation while a slow step (loading the model, scoring a scenario) runs."""
    box = st.empty()
    box.markdown(loader_html(title, sub), unsafe_allow_html=True)
    try:
        yield
    finally:
        box.empty()


def sev_legend():
    chips = "".join(f'<span class="chip"><i style="background:{SEV_COLOR[SEV_LABEL[k]]}"></i>'
                    f'<b>{SEV_LABEL[k]}</b> · {SEV_PLAIN[k]}</span>' for k in SEV_LABEL)
    st.markdown(f'<div class="legend">{chips}</div>', unsafe_allow_html=True)
    st.caption("In STATS19, severity is the most serious injury recorded in a collision: Fatal (someone died), "
               "Serious or Slight. Most collisions are Slight; Fatal is rare.")


# ================================================================= helpers
def pct(x):
    return f"{x:.0%}"


def style(fig, height=380):
    """Transparent background + sizes only. Text / grid colours come from Streamlit's Plotly theme,
    so the charts switch between light and dark together with the rest of the app."""
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13), title=dict(font=dict(size=16), x=0.02),
        margin=dict(l=14, r=14, t=56, b=14), legend=dict(orientation="h", y=-0.22, title=None),
    )
    fig.update_xaxes(gridcolor=NEUTRAL, zeroline=False)
    fig.update_yaxes(gridcolor=NEUTRAL, zeroline=False)
    fig.update_geos(bgcolor="rgba(0,0,0,0)", landcolor=NEUTRAL, showlakes=False, subunitcolor="rgba(128,128,128,.45)")
    return fig


_NEW_PLOTLY_API = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig, box=st):
    # theme="streamlit" (explicit) = charts follow the app theme automatically
    if _NEW_PLOTLY_API:
        box.plotly_chart(fig, width="stretch", theme="streamlit")
    else:  # older Streamlit
        box.plotly_chart(fig, use_container_width=True, theme="streamlit")


def html_table(df, fmt=None, highlight_max=False):
    """Small table as plain HTML, so it follows the light / dark colours."""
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


def hero(tag, title, sub):
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{title}</h1><p>{sub}</p></div>',
                unsafe_allow_html=True)


def section(title, sub=None):
    st.markdown(f"### {title}")
    if sub:
        st.caption(sub)


def glass(box, icon, title, text):
    box.markdown(f'<div class="glass"><h4>{icon} {title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def insight(box, label, big, text):
    box.markdown(f'<div class="glass insight"><div class="lbl">{label}</div><div class="big">{big}</div>'
                 f'<p>{text}</p></div>', unsafe_allow_html=True)


def callout(text, warn=False):
    st.markdown(f'<div class="callout{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def keyed(key):
    """st.container with a key (gives the CSS hook for the page animation); falls back on old Streamlit."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='190' height='40' viewBox='0 0 190 40'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0' stop-color='#2E9BD6'/><stop offset='1' stop-color='#22B07D'/></linearGradient></defs>"
    "<rect x='2' y='2' width='36' height='36' rx='10' fill='url(#g)'/>"
    "<rect x='13' y='8' width='14' height='24' rx='5' fill='#0F172A' fill-opacity='.85'/>"
    "<circle cx='20' cy='14' r='3' fill='#EF4444'/><circle cx='20' cy='20' r='3' fill='#F59E0B'/>"
    "<circle cx='20' cy='26' r='3' fill='#22B07D'/>"
    "<text x='48' y='27' font-family='Inter,Segoe UI,Arial,sans-serif' font-size='20' font-weight='800' "
    "fill='#7B8798'>Accident</text>"
    "<text x='127' y='27' font-family='Inter,Segoe UI,Arial,sans-serif' font-size='20' font-weight='800' "
    "fill='#2E9BD6'>IQ</text></svg>"
)


def brand_bar():
    """Put the brand (logo + name) into the top navigation bar itself instead of a second bar in the page."""
    from urllib.parse import quote
    uri = "data:image/svg+xml;utf8," + quote(LOGO_SVG)
    try:
        st.logo(uri, icon_image=uri, size="large", link=None)
    except Exception:  # very old Streamlit: no st.logo -> skip, the page still works
        pass


def glossary():
    with st.expander("📖 What do these words mean?"):
        st.markdown(
            "- **Severity (Fatal, Serious, Slight)**: the most serious injury recorded in the collision, as classified by the police.\n"
            "- **Accuracy**: share of predictions that were exactly right. It can look high just because most collisions "
            "are 'Slight'.\n"
            "- **Recall (catch rate)**: of the real collisions at a level, how many the model spotted. "
            "Especially useful for the rare Fatal and Serious classes.\n"
            "- **Precision**: when the model says a level, how often it is right.\n"
            "- **F1**: one score that balances precision and recall.\n"
            "- **MCC**: one score for all three classes together; 0 = no better than guessing, 1 = perfect.\n"
            "- **AUC**: how well the model ranks risky cases above safe ones (0.5 = guessing, 1.0 = perfect).\n"
            "- **Average over three levels (macro)**: every severity level counts equally, even the rare ones.\n"
            "- **Class weights**: the rare levels count more when the model learns, without adding or removing records.\n"
            "- **Decision rule**: the model's scores for Fatal and Serious are multiplied by two weights before the level "
            "is chosen, which controls how many alerts it raises.\n"
            "- **Out-of-fold (cross-validation)**: the training data is split into parts; the model learns on all but one "
            "part and is checked on the part left out, in turn. This compares models fairly without touching the test data.")


def data_settings():
    with st.expander("⚙️ Data settings"):
        st.text_input("Folder with the CSV files exported from the notebook", key="folder")


# ================================================================= data
FILE_ACC = "STATS19_Streamlit_Cleaned_150K.csv"
FILE_PRED = "STATS19_Streamlit_Test_Predictions.csv"
FILE_RES = "STATS19_v6_All_Results.csv"
FILE_BAL = "STATS19_Balancing_Summary.csv"
FILE_IMP = "STATS19_Feature_Importance.csv"
MODEL_FILE, SETTINGS_FILE = "STATS19_Best_Model.joblib", "STATS19_Streamlit_Model_Settings.json"


def default_folder():
    env = os.environ.get("STATS19_DIR")
    if env and Path(env).exists():
        return env
    return str(HERE / "data") if (HERE / "data").exists() else str(HERE)


st.session_state.setdefault("folder", default_folder())
folder = st.session_state["folder"]

if not Path(folder).exists():
    st.error(f"Folder '{folder}' not found. Copy the notebook's exported files into it, or change the folder below.")
    data_settings()
    st.stop()


@st.cache_data
def read(name, folder, stamp, clean=True):
    """stamp = file modified time: re-exporting the CSV files from the notebook refreshes the cache by itself."""
    df = pd.read_csv(Path(folder) / name, low_memory=False)
    return df.loc[:, ~df.columns.str.startswith("Unnamed")] if clean else df


@st.cache_data
def read_json(name, folder, stamp):
    return json.loads((Path(folder) / name).read_text(encoding="utf-8"))


REQUIRED = [("acc", FILE_ACC), ("pred", FILE_PRED), ("res", FILE_RES)]
OPTIONAL = [("bal", FILE_BAL), ("imp", FILE_IMP)]
ALL_FILES = REQUIRED + OPTIONAL

first_load = "data_loaded" not in st.session_state
if first_load:  # animated loader (car on a road + progress bar) on the first load of the session
    loader = st.empty()
    with loader.container():
        st.markdown(LOADER, unsafe_allow_html=True)
        bar = st.progress(0.0, text="Starting…")

data, missing = {}, []
for i, (key, fname_) in enumerate(ALL_FILES):
    if first_load:
        bar.progress(i / len(ALL_FILES), text=f"Reading {fname_} ({i + 1} of {len(ALL_FILES)})")
    t_file = time.time()
    path = Path(folder) / fname_
    if not path.exists():
        if (key, fname_) in REQUIRED:
            missing.append(fname_)
        continue
    data[key] = read(fname_, folder, path.stat().st_mtime, clean=(key != "bal"))
    if first_load:                                    # small pause so the animation is visible
        time.sleep(max(0.0, LOADER_SECONDS / len(ALL_FILES) - (time.time() - t_file)))

if missing:
    if first_load:
        loader.empty()
    st.error("Missing file(s) in the data folder: " + ", ".join(missing)
             + ". They are exported by the notebook (sections 18 and 20, Cells B and D).")
    data_settings()
    st.stop()

if first_load:
    bar.progress(1.0, text="Ready")
    loader.empty()
    st.session_state["data_loaded"] = True

SETTINGS = {}
_sp = Path(folder) / SETTINGS_FILE
if _sp.exists():
    try:
        SETTINGS = read_json(SETTINGS_FILE, folder, _sp.stat().st_mtime)
    except Exception:
        SETTINGS = {}

acc, pred, res = data["acc"], data["pred"], data["res"]
imp, bal_raw = data.get("imp"), data.get("bal")

# ---- all collisions (cleaned dataset)
acc["collision_index"] = acc["collision_index"].astype(str)
acc["Severity"] = pd.to_numeric(acc["collision_severity"], errors="coerce").astype(int)
acc["Severity Label"] = acc["Severity"].map(SEV_LABEL)
acc["Hour"] = pd.to_numeric(acc["Hour"], errors="coerce").fillna(0).astype(int)
acc["Weekday"] = acc["day_of_week"].map(DOW)
for _c in ("police_force", "weather_conditions", "light_conditions", "road_type", "urban_or_rural_area",
           "first_road_class", "road_surface_conditions"):
    if _c in acc.columns:
        acc[_c + "_label"] = labelled(acc[_c], _c)


def has(col):
    return col in acc.columns


# ---- test-set predictions (the notebook's Cell D writes the FINAL model into the Best_Model_* columns)
pred["collision_index"] = pred["collision_index"].astype(str)
pred["Hour"] = pd.to_datetime(pred["time"].astype(str), format="%H:%M", errors="coerce").dt.hour
_extra = [c for c in ("police_force_label", "weather_conditions_label", "light_conditions_label") if has(c)]
if _extra:
    pred = pred.merge(acc[["collision_index"] + _extra].drop_duplicates("collision_index"),
                      on="collision_index", how="left")

# ---- model scores: 4 models x 5 balancing options x (cross-validation, test) x (default, tuned decision rule)
T = res[(res["Set"] == TES) & (res["Rule"] == "Tuned")]          # test set, tuned rule
CT = res[(res["Set"] == CVS) & (res["Rule"] == "Tuned")]         # out-of-fold (training only), tuned rule
MODELS = [m for m in MODEL_ORDER if m in set(CT["Model"])]
# best balancing option of each model, judged on training-only scores (the same rule the notebook uses)
BESTM = {n: CT[CT["Model"] == n].sort_values("Selection").iloc[-1]["Method"] for n in MODELS}

best_model = str(pred["Best_Model"].iloc[0]) if "Best_Model" in pred else CT.sort_values("Selection").iloc[-1]["Model"]
best_method = str(pred["Best_Balancing"].iloc[0]) if "Best_Balancing" in pred else BESTM.get(best_model, "")


def pick_row(df, model, method):
    r = df[(df["Model"] == model) & (df["Method"] == method)]
    if r.empty:
        r = df[df["Model"] == model].sort_values("Selection").tail(1)
    return r.iloc[0]


pb = pick_row(T, best_model, best_method)         # FINAL model on the unseen test set
pcv = pick_row(CT, best_model, best_method)       # FINAL model on the out-of-fold training data

# what "always guess Slight" would score (the honest baseline for every headline number)
SHARE_SLIGHT = float((pred["Actual_Severity"] == 3).mean())
BASE_ACC = SHARE_SLIGHT
BASE_F1 = (2 * SHARE_SLIGHT / (1 + SHARE_SLIGHT)) / 3
BASE_RECALL = 1 / 3
YEARS = (int(acc["Year"].min()), int(acc["Year"].max())) if has("Year") else SETTINGS.get("years", ["?", "?"])

# ================================================================= pages
def risk_table(df, col, min_n=100):
    """Share of Fatal + Serious collisions for every value of `col` (values with at least min_n collisions)."""
    d = df[df[col] != "Unknown"]
    g = d.groupby(col).agg(n=("Severity", "size"), risk=("Severity", lambda s: (s <= 2).mean()))
    return g[g["n"] >= min_n].sort_values("risk", ascending=False)


def uk_map(df, height=420, title=""):
    """Collision locations on a map of Great Britain (a sample of the points, Fatal drawn on top)."""
    d = df.dropna(subset=["latitude", "longitude"])
    if d.empty:
        return None
    d = d.sample(min(len(d), 6000), random_state=1)
    kw = dict(lat="latitude", lon="longitude", color="Severity Label", color_discrete_map=SEV_COLOR,
              category_orders={"Severity Label": SEV_ORDER[::-1]}, zoom=4.4, center=dict(lat=54.4, lon=-2.8),
              opacity=0.75, hover_name="Severity Label", hover_data={"latitude": False, "longitude": False,
                                                                     "Severity Label": False}, title=title)
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(d, map_style="open-street-map", **kw)
    else:  # older Plotly
        fig = px.scatter_mapbox(d, mapbox_style="open-street-map", **kw)
    return style(fig, height)


def overview():
    with keyed("page_overview"):
        hero("AI · BIG DATA · ROAD SAFETY",
             "Turning collision data into severity insight",
             "AccidentIQ learns from police-recorded road collisions in Great Britain (DfT STATS19) to predict how "
             "severe a collision is likely to be, and shows where, when and in what conditions the risk concentrates.")
        sev_legend()

        section("Where to go")
        guide = [("🔮", "Predict Severity", "Describe a new collision and see what the model expects."),
                 ("📈", "Future Scenario", "What severity does the model expect on a future date and conditions?"),
                 ("🔎", "Risk Explorer", "Filter by police force area, weather and time to see how risk changes."),
                 ("🎯", "Test Results", "Technical: how well the model did on unseen collisions."),
                 ("🧠", "Model Training", "Technical: how the four models were built and compared.")]
        for col, (icon, title, text) in zip(st.columns(5), guide):
            glass(col, icon, title, text)

        sev_fs = (acc["Severity"] <= 2).mean()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Collisions analysed", f"{len(acc):,}", help="Random sample of the DfT STATS19 collision records.")
        c2.metric("Years covered", f"{YEARS[0]}–{YEARS[1]}")
        c3.metric("Fatal + Serious share", pct(sev_fs), help="Share of collisions recorded as Fatal or Serious.")
        c4.metric("Final model", best_model, help=f"{best_model} with {best_method} and a decision rule, "
                                                   "chosen on training data only.")

        # ---- 1. what the data says (all numbers computed from the data) ----
        section("What the data says")
        peak_hour = int(acc["Hour"].value_counts().idxmax())
        rush_share = acc["Hour"].isin(RUSH_HOURS).mean()
        rush_txt = (f"Rush hours (7–9 am and 4–8 pm) are {len(RUSH_HOURS) / 24:.0%} of the day but see "
                    f"{pct(rush_share)} of collisions."
                    if rush_share > len(RUSH_HOURS) / 24 else "The busiest hour of the day in this sample.")
        a, b, c = st.columns(3)
        insight(a, "Busiest hour", f"{peak_hour:02d}:00", html.escape(rush_txt))
        wx = risk_table(acc, "weather_conditions_label") if has("weather_conditions") else pd.DataFrame()
        if len(wx):
            top_wx = wx.iloc[0]
            insight(b, "Highest-risk weather", html.escape(str(wx.index[0])),
                    f"{pct(top_wx['risk'])} of its collisions are Fatal or Serious, versus {pct(sev_fs)} overall.")
        else:
            insight(b, "Highest-risk weather", "n/a", "Not enough records per weather type.")
        if has("police_force"):
            forces = acc["police_force_label"].value_counts().reset_index()
            forces.columns = ["Police force area", "Collisions"]
            insight(c, "Most collisions", html.escape(str(forces.iloc[0]["Police force area"])),
                    f"{pct(forces.iloc[0]['Collisions'] / len(acc))} of all collisions in the sample.")

        # ---- 2. proof ----
        section("Does it work?", "Measured on collisions the model never saw during training.")
        within = ((pred["Best_Model_Predicted"] - pred["Actual_Severity"]).abs() <= 1).mean()
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Balanced score (macro F1)", pct(pb["Macro_F1"]),
                  f"{(pb['Macro_F1'] - BASE_F1) * 100:+.0f} pts vs always guessing Slight", help=HELP["f1"])
        p2.metric("Average catch rate (macro recall)", pct(pb["Macro_recall"]),
                  f"{(pb['Macro_recall'] - BASE_RECALL) * 100:+.0f} pts vs always guessing Slight", help=HELP["recall"])
        p3.metric("Ranking quality (AUC)", f"{pb['ROC_AUC']:.2f}", f"{pb['ROC_AUC'] - 0.5:+.2f} vs guessing (0.50)",
                  help=HELP["auc"])
        p4.metric("Fatal collisions caught", pct(pb["Fatal_recall"]),
                  f"{pct(pb['Fatal_precision'])} of Fatal alerts are real", delta_color="off",
                  help="Recall and precision of the rarest and most serious level.")
        acc_note = (f"Its overall accuracy ({pct(pb['Accuracy'])}) is below the {pct(BASE_ACC)} you would get by always guessing "
                    "Slight; that is the price of looking for the rare severe cases."
                    if pb["Accuracy"] < BASE_ACC else
                    f"Its overall accuracy ({pct(pb['Accuracy'])}) is also above the {pct(BASE_ACC)} of always guessing Slight.")
        callout("<b>Honest reading:</b> always guessing <i>Slight</i> is right "
                f"{pct(BASE_ACC)} of the time but never spots a Fatal or Serious collision. The model catches "
                f"{pct(pb['Fatal_recall'])} of Fatal and {pct(pb['Serious_recall'])} of Serious collisions. {acc_note} "
                f"Only {pct(pb['Fatal_precision'])} of its Fatal alerts are real Fatal collisions, so read it as a "
                f"risk ranking rather than a firm yes-or-no. It is right or only one level off {pct(within)} of the time.",
                warn=True)

        # ---- 3. patterns ----
        section("Collision patterns across location, time and conditions")
        left, right = st.columns(2)
        sev = acc["Severity Label"].value_counts().reindex(SEV_ORDER).reset_index()
        sev.columns = ["Severity", "Collisions"]
        fig = px.pie(sev, names="Severity", values="Collisions", hole=0.58, color="Severity",
                     color_discrete_map=SEV_COLOR, category_orders={"Severity": SEV_ORDER},
                     title="Collisions by recorded severity (share of all collisions)")
        fig.update_traces(textinfo="percent", textfont_size=14)
        show(style(fig), left)
        fmap = uk_map(acc, 380, "Where collisions happen (sample of the points)")
        if fmap is not None:
            show(fmap, right)

        heat = (acc.groupby(["Weekday", "Hour"]).size().unstack(fill_value=0)
                .reindex(index=DAYS, columns=range(24), fill_value=0))
        show(style(px.imshow(heat, aspect="auto", color_continuous_scale=HEAT_SCALE,
                             labels=dict(x="Hour of day (0 = midnight)", y="", color="Collisions"),
                             title="When collisions happen (darker / redder = more collisions)"), 340))

        left, right = st.columns(2)
        if len(wx):
            wx10 = wx.head(10).iloc[::-1].reset_index()
            show(style(px.bar(wx10, x="risk", y="weather_conditions_label", orientation="h",
                              color_discrete_sequence=[ORANGE],
                              title="Weather with the highest Fatal + Serious share",
                              labels={"weather_conditions_label": ""})
                       .update_xaxes(tickformat=".0%", title="Share of Fatal + Serious collisions")), left)
            left.caption("Only weather types with at least 100 collisions.")
        if has("police_force"):
            top = forces.head(10).iloc[::-1]
            show(style(px.bar(top, x="Collisions", y="Police force area", orientation="h", color_discrete_sequence=[CYAN],
                              title="Top 10 police force areas by number of collisions")), right)

        yr = acc.groupby(["Year", "Severity Label"]).size().reset_index(name="Collisions")
        show(style(px.line(yr, x="Year", y="Collisions", color="Severity Label", markers=True,
                           color_discrete_map=SEV_COLOR, category_orders={"Severity Label": SEV_ORDER},
                           title="Collisions per year, by severity"), 340))

        # ---- 4. how it works ----
        section("How it works")
        st.markdown(
            '<div class="steps">'
            '<div class="step"><b>1 Collect</b><span>Real collision, vehicle and casualty records from DfT STATS19</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>2 Prepare</b><span>Clean the data and deal with the rare severe levels</span></div><div class="arrow">➜</div>'
            f'<div class="step"><b>3 Predict</b><span>Four AI models compared; the final one is {html.escape(best_model)}</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>4 Explain</b><span>This dashboard turns results into clear insight</span></div>'
            '</div>', unsafe_allow_html=True)

        # ---- 5. value + next steps ----
        section("Next steps")
        a, b, c = st.columns(3)
        glass(a, "🌦️", "Live conditions", "Feed in live weather and traffic data so the model can score conditions as they happen.")
        glass(b, "🛣️", "Richer road data", "Add traffic volume and road layout to improve the rare, serious classes.")
        glass(c, "🏙️", "Local dashboards", "Tailor views for a city, county or road agency with their own data.")


def explorer():
    with keyed("page_explore"):
        hero("RISK EXPLORER", "Explore collision risk by scenario",
             "Pick a police force area, weather and time of day to see how the mix of severity changes. "
             "This shows historical patterns in the sample, not a forecast.")

        c1, c2, c3, c4 = st.columns(4)
        forces_sel, weather_sel = [], []
        if has("police_force"):
            forces_sel = c1.multiselect("Police force area", sorted(acc["police_force_label"].unique()),
                                        placeholder="All areas")
        if has("weather_conditions"):
            weather_opts = (acc.loc[acc["weather_conditions_label"] != "Unknown", "weather_conditions_label"]
                            .value_counts().index.tolist())
            weather_sel = c2.multiselect("Weather", weather_opts, placeholder="All weather")
        hours = c3.slider("Hour of day", 0, 23, (0, 23), help="0 = midnight, 17 = 5 pm")
        days = c4.selectbox("Days", ["All days", "Weekdays", "Weekends"])

        f = acc
        if forces_sel:
            f = f[f["police_force_label"].isin(forces_sel)]
        if weather_sel:
            f = f[f["weather_conditions_label"].isin(weather_sel)]
        f = f[f["Hour"].between(hours[0], hours[1])]
        if days == "Weekdays":
            f = f[f["Weekend"] == 0]
        elif days == "Weekends":
            f = f[f["Weekend"] == 1]

        if f.empty:
            st.warning("No collisions match this scenario. Try widening the filters.")
            return
        if len(f) < 100:
            callout(f"Only <b>{len(f):,}</b> matching collisions, so treat the percentages below as rough.", warn=True)

        overall = (acc["Severity"] <= 2).mean()
        scen = (f["Severity"] <= 2).mean()
        fat_all, fat_scen = (acc["Severity"] == 1).mean(), (f["Severity"] == 1).mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Matching collisions", f"{len(f):,}", f"{len(f) / len(acc):.1%} of the sample", delta_color="off")
        m2.metric("Fatal + Serious share", pct(scen), f"{(scen - overall) * 100:+.1f} pts vs all collisions",
                  delta_color="inverse", help="Higher than average is shown in red.")
        m3.metric("Fatal share", f"{fat_scen:.1%}", f"{(fat_scen - fat_all) * 100:+.2f} pts vs all collisions",
                  delta_color="inverse", help="Share of the matching collisions that were Fatal.")

        left, right = st.columns(2)

        def share(d):
            return d["Severity Label"].value_counts(normalize=True).reindex(SEV_ORDER).fillna(0).values

        mix = pd.DataFrame({"Severity": SEV_ORDER, "Your scenario": share(f), "All collisions": share(acc)}).melt(
            id_vars="Severity", var_name="Group", value_name="Share")
        show(style(px.bar(mix, x="Severity", y="Share", color="Group", barmode="group",
                          color_discrete_sequence=[ORANGE, GREY], category_orders={"Severity": SEV_ORDER},
                          title="Severity mix: your scenario vs all collisions")
                   .update_yaxes(tickformat=".0%", title="Share of collisions")), left)

        hr = f.groupby("Hour").size().reindex(range(24), fill_value=0).reset_index(name="Collisions")
        show(style(px.area(hr, x="Hour", y="Collisions", color_discrete_sequence=[CYAN],
                           title="Collisions by hour in this scenario")
                   .update_xaxes(title="Hour of day (0 = midnight)")), right)

        fmap = uk_map(f, 380, "Where the matching collisions happened (sample of the points)")
        if fmap is not None:
            show(fmap)


def training():
    with keyed("page_training"):
        hero("MODEL TRAINING", "How the models were built",
             "Everything on this page comes from the training data only (out-of-fold predictions), "
             "so the test data stays completely unseen.")
        callout(f"<b>In plain words:</b> four AI models studied thousands of past collisions. Each was tried with five "
                f"ways of handling the rare severe cases and checked fairly. The model kept for this dashboard is "
                f"<b>{html.escape(best_model)}</b> with <b>{html.escape(best_method)}</b> and a decision rule. This is "
                "the technical page; <i>Predict Severity</i> is the simple one.")
        glossary()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final model", best_model, help=f"With {best_method} and the decision rule.")
        c2.metric("Balanced score (F1)", pct(pcv["Macro_F1"]), help=HELP["f1"])
        c3.metric("Average catch rate (recall)", pct(pcv["Macro_recall"]), help=HELP["recall"])
        n_train = SETTINGS.get("train_records")
        c4.metric("Training collisions", f"{int(n_train):,}" if n_train else "n/a",
                  help="Collisions used to train the models. The other 20% were kept as the unseen test set.")

        st.markdown(
            '<div class="steps">'
            '<div class="step"><b>1 Clean</b><span>Remove duplicates and details only known after the collision</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>2 Select</b><span>Keep the 20 most useful pieces of information</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>3 Balance</b><span>Compare five ways of handling the rare severe levels</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>4 Tune</b><span>Try many settings, then set a decision rule</span></div><div class="arrow">➜</div>'
            '<div class="step"><b>5 Choose</b><span>Pick the model by recall and F1 on training data</span></div>'
            '</div>', unsafe_allow_html=True)

        fat_share = (acc["Severity"] == 1).mean()
        if best_method == "Class weights":
            how = ("The final model uses <b>class weights</b>: no records are added or removed, the rare levels simply "
                   "count more when the model learns.")
        elif best_method == "No balancing":
            how = "The final model uses <b>no balancing</b>; the decision rule below does the work of favouring rare levels."
        else:
            how = (f"The final model uses <b>{html.escape(best_method)}</b>: synthetic examples of the rare levels were "
                   "created in the training data only.")
        callout(f"<b>Why balance the data?</b> Fatal collisions are only {fat_share:.1%} of the records, so a model can "
                f"ignore them and still look accurate. {how} The test data was left untouched.")

        left, right = st.columns(2)
        if bal_raw is not None:
            bal = bal_raw.rename(columns={bal_raw.columns[0]: "Severity"})
            bal = bal.melt(id_vars="Severity", var_name="Stage", value_name="Records")
            show(style(px.bar(bal, x="Severity", y="Records", color="Stage", barmode="group",
                              category_orders={"Severity": SEV_ORDER},
                              color_discrete_sequence=[GREY, CYAN, GREEN],
                              title="Training collisions per level under each balancing option")), left)
        else:
            cnt = acc["Severity Label"].value_counts().reindex(SEV_ORDER).reset_index()
            cnt.columns = ["Severity", "Collisions"]
            show(style(px.bar(cnt, x="Severity", y="Collisions", color="Severity", color_discrete_map=SEV_COLOR,
                              title="Collisions per severity level")), left)

        cvp = CT.copy()
        cvp["Model"] = pd.Categorical(cvp["Model"], MODELS, ordered=True)
        show(style(px.bar(cvp.sort_values("Model"), x="Model", y="Macro_F1", color="Method", barmode="group",
                          color_discrete_map=METHOD_COLOR,
                          title="Balanced score (macro F1) per model and balancing option, training data")
                   .update_yaxes(tickformat=".0%", title="Macro F1 (out-of-fold)")), right)

        st.markdown("### Model scoreboard")
        board = CT.copy()
        board["Model · balancing option"] = board["Model"] + " · " + board["Method"]
        board.loc[(board["Model"] == best_model) & (board["Method"] == best_method),
                  "Model · balancing option"] += "  ★"
        board = board.sort_values("Selection", ascending=False)
        rank = int(np.where((board["Model"] == best_model) & (board["Method"] == best_method))[0][0]) + 1
        board = board.set_index("Model · balancing option")[["Accuracy", "Macro_precision", "Macro_recall", "Macro_F1",
                                                              "MCC", "Selection"]]
        board.columns = ["Accuracy", "Precision", "Recall", "F1", "MCC", "Overall score"]
        html_table(board, {"MCC": "{:.3f}", "*": "{:.1%}"}, highlight_max=True)
        st.caption(f"Overall score = average of recall and F1 after the decision rule (training data, out-of-fold). "
                   f"★ marks the dashboard model; it ranks #{rank} of {len(board)} on this score. "
                   "Differences of about 0.002 or less are ties. Precision, recall and F1 are averaged over the three levels.")

        dr = SETTINGS.get("decision_rule", {})
        w = dr.get("weights_fatal_serious_slight") or [pcv["Wf"], pcv["Ws"], 1.0]
        floor = dr.get("accuracy_floor", 0.75)
        callout(f"<b>Decision rule:</b> before choosing a level, the model's score for Fatal is multiplied by "
                f"<b>{w[0]:.2f}</b>, Serious by <b>{w[1]:.2f}</b> and Slight by 1.00. The weights were tuned on training "
                f"data only and must keep accuracy at or above {floor:.0%}. A weight below 1 gives fewer alerts for that "
                "level and higher accuracy; above 1 gives more alerts.")

        if imp is not None and (imp["Model"] == best_model).any():
            top = imp[imp["Model"] == best_model].sort_values("Importance", ascending=False).head(10).iloc[::-1].copy()
            top["Feature"] = top["Feature"].map(fname)
            show(style(px.bar(top, x="Importance", y="Feature", orientation="h", color="Importance",
                              color_continuous_scale=ACCENT_SCALE,
                              title=f"Features {best_model} relies on (top 10)")
                       .update_xaxes(tickformat=".0%", title="Share of the model's decisions")
                       .update_coloraxes(showscale=False), 400))
            first = top.iloc[-1]
            callout(f"💡 <b>{html.escape(str(first['Feature']))}</b> is the strongest signal, about "
                    f"{pct(first['Importance'])} of the model's decisions. This shows what the model relies on, not what "
                    "causes a severe collision. Importance of this kind tends to favour numbers with many split points "
                    "(hour, day, month, driver ages) over categories.")


def class_table(p, pcol):
    """Precision / recall / F1 / support per severity level for the predictions in column `pcol` (filters applied)."""
    rows = []
    for k in (1, 2, 3):
        actual, said = (p["Actual_Severity"] == k), (p[pcol] == k)
        tp, n_act, n_said = int((actual & said).sum()), int(actual.sum()), int(said.sum())
        rec = tp / n_act if n_act else np.nan
        prec = tp / n_said if n_said else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (n_act and n_said and (prec + rec) > 0) else (0.0 if n_act else np.nan)
        rows.append({"Severity": SEV_LABEL[k], "Precision": prec, "Recall": rec, "F1": f1, "Support": n_act})
    return pd.DataFrame(rows)


def results():
    with keyed("page_test"):
        hero("UNSEEN TEST DATA", "How well does it work on new collisions?",
             "These collisions were never used to train the models. This is the honest measure of performance.")
        callout("<b>In plain words:</b> 20% of the collisions were hidden from the models. We then asked the final model "
                "to guess their severity and compared its guesses with what really happened. Below: how often it was "
                "right, and where it struggled.")
        glossary()

        f1_, f2_ = st.columns(2)
        forces_sel, years = [], []
        if "police_force_label" in pred.columns:
            forces_sel = f1_.multiselect("Show only these police force areas", sorted(pred["police_force_label"].dropna().unique()))
        years = f2_.multiselect("Show only these years", sorted(pred["Year"].dropna().unique()))
        p = pred.copy()
        if forces_sel:
            p = p[p["police_force_label"].isin(forces_sel)]
        if years:
            p = p[p["Year"].isin(years)]
        if p.empty:
            st.warning("No records match these filters.")
            return

        g, k = st.columns([1, 2])
        acc_val = p["Best_Model_Correct"].mean() * 100
        base = (p["Actual_Severity"] == 3).mean() * 100
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=acc_val, number=dict(suffix="%", font=dict(size=44)),
            title=dict(text="Overall accuracy", font=dict(size=16)),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=CYAN), bgcolor=NEUTRAL,
                       threshold=dict(line=dict(color=ORANGE, width=4), thickness=0.8, value=base))))
        show(style(gauge, 300), g)
        g.caption(f"Orange line ({base:.0f}%) = the score of a model that always guesses Slight. "
                  "Accuracy alone can look good because most collisions are Slight, so also check the catch rate below.")

        fatal = p[p["Actual_Severity"] == 1]
        fat_hit = int((fatal["Best_Model_Predicted"] == 1).sum())
        with k:
            r1 = st.columns(3)
            r1[0].metric("Test records (filtered)", f"{len(p):,}")
            r1[1].metric("Average catch rate (recall)", pct(pb["Macro_recall"]), help=HELP["recall"])
            r1[2].metric("Balanced score (F1)", pct(pb["Macro_F1"]), help=HELP["f1"])
            r2 = st.columns(3)
            r2[0].metric("Ranking quality (AUC)", f"{pb['ROC_AUC']:.2f}", help=HELP["auc"])
            within = ((p["Best_Model_Predicted"] - p["Actual_Severity"]).abs() <= 1).mean()
            r2[1].metric("Right or 1 level off", pct(within), help=HELP["within"])
            r2[2].metric("Fatal collisions caught", pct(fat_hit / len(fatal)) if len(fatal) else "n/a",
                         help=f"{fat_hit:,} of {len(fatal):,} real Fatal collisions in the filtered test data. "
                              f"Only {pct(pb['Fatal_precision'])} of the model's Fatal alerts are real Fatal collisions.")
            st.caption(f"Final model: {best_model} with {best_method}. Catch rate, F1 and ranking quality cover the full "
                       "test set; the other figures follow the filters.")

        left, right = st.columns(2)
        cmp_ = pd.concat([pick_row(T, n, BESTM[n]).to_frame().T for n in MODELS], ignore_index=True)
        cmp_["Option"] = cmp_["Model"] + "<br>(" + cmp_["Method"] + ")"
        for c in ("Accuracy", "Macro_recall", "Macro_F1", "ROC_AUC"):
            cmp_[c] = pd.to_numeric(cmp_[c])
        pl = cmp_.rename(columns={"Macro_recall": "Catch rate (recall)", "Macro_F1": "Balanced score (F1)",
                                  "ROC_AUC": "Ranking quality (AUC)"})
        pl = pl.melt(id_vars="Option", value_vars=["Accuracy", "Catch rate (recall)", "Balanced score (F1)",
                                                   "Ranking quality (AUC)"], var_name="Score", value_name="Value")
        show(style(px.bar(pl, x="Option", y="Value", color="Score", barmode="group",
                          color_discrete_sequence=[CYAN, ORANGE, GREEN, GREY],
                          title="Model comparison on test data (best balancing option of each model)")
                   .update_yaxes(range=[0, 1], tickformat=".0%", title="Score")), left)
        left.caption(f"Always guessing Slight scores {pct(BASE_ACC)} accuracy but only {pct(BASE_F1)} balanced score (F1).")

        model_pick = right.selectbox("Model for the two charts below", MODELS, index=MODELS.index(best_model)
                                     if best_model in MODELS else 0)
        pcol = model_pick.replace(" ", "_") + "_Predicted"
        if pcol not in p.columns:
            right.warning("This model's predictions are not in the exported file.")
            return
        mat = (pd.crosstab(p["Actual_Severity"], p[pcol]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0))
        m_pct = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
        m_pct.index = [SEV_LABEL[i] for i in m_pct.index]
        m_pct.columns = [SEV_LABEL[i] for i in m_pct.columns]
        show(style(px.imshow(m_pct, text_auto=".0%", color_continuous_scale=ACCENT_SCALE, zmin=0, zmax=1,
                             labels=dict(x="What the model predicted", y="What really happened", color="Share"),
                             title="Predicted vs what really happened (each row adds up to 100%)"), 380), right)

        left, right = st.columns(2)
        r = class_table(p, pcol)
        r["Catch rate"] = pd.cut(r["Recall"].fillna(0), [-1, 0.5, 0.7, 2],
                                 labels=["Low (under 50%)", "Medium (50-70%)", "Good (over 70%)"]).astype(str)
        show(style(px.bar(r, x=r["Recall"].fillna(0), y="Severity", orientation="h", color="Catch rate",
                          color_discrete_map={"Good (over 70%)": GREEN, "Medium (50-70%)": ORANGE, "Low (under 50%)": RED},
                          category_orders={"Severity": SEV_ORDER[::-1]},
                          title="How many real cases were caught, per severity")
                   .update_xaxes(range=[0, 1], tickformat=".0%", title="Catch rate (recall)")), left)

        ap = pd.DataFrame({"Severity": SEV_ORDER,
                           "Actual": [int((p["Actual_Severity"] == k_).sum()) for k_ in (1, 2, 3)],
                           "Predicted": [int((p[pcol] == k_).sum()) for k_ in (1, 2, 3)]})
        ap = ap.melt(id_vars="Severity", var_name="Type", value_name="Collisions")
        show(style(px.bar(ap, x="Severity", y="Collisions", color="Type", barmode="group",
                          color_discrete_map={"Actual": GREY, "Predicted": CYAN},
                          category_orders={"Severity": SEV_ORDER}, title="Actual vs predicted collisions per severity")), right)

        left, right = st.columns(2)
        if "police_force_label" in p.columns:
            fa = (p.groupby("police_force_label").agg(n=("Best_Model_Correct", "size"), Accuracy=("Best_Model_Correct", "mean"))
                  .reset_index().sort_values("n", ascending=False).head(15).sort_values("Accuracy"))
            show(style(px.bar(fa, x="Accuracy", y="police_force_label", orientation="h", color_discrete_sequence=[CYAN],
                              labels={"police_force_label": ""}, title="Accuracy in the 15 police force areas with most test records")
                       .update_xaxes(range=[0, 1], tickformat=".0%")), left)
        hr = p.dropna(subset=["Hour"]).groupby("Hour")["Best_Model_Correct"].mean().reset_index()
        show(style(px.line(hr, x="Hour", y="Best_Model_Correct", markers=True, color_discrete_sequence=[CYAN],
                           title="Accuracy by hour of day")
                   .update_yaxes(range=[0, 1], tickformat=".0%", title="Accuracy")
                   .update_xaxes(title="Hour of day (0 = midnight)")), right)

        st.markdown("### Details per severity level")
        detail = r.drop(columns=["Catch rate"]).set_index("Severity")
        detail = detail.rename(columns={"Recall": "Recall (catch rate)", "Support": "Real cases in test data"})
        html_table(detail, {"Precision": "{:.1%}", "Recall (catch rate)": "{:.1%}", "F1": "{:.1%}",
                            "Real cases in test data": "{:,.0f}"})
        st.caption("The model does best on the common Slight level. Fatal is the hardest to catch and to alert correctly "
                   "because it is rare. The test set is 20% of the data and was never used in training.")

def score_bars(classes, proba, base, top):
    """Animated horizontal bars: the bar grows from 0; the thin mark shows how common the level is in the data."""
    rows = []
    for i, (c, p) in enumerate(zip(classes, proba)):
        rows.append(
            f'<div class="bar-row{" pick" if c == top else ""}"><div class="bar-top"><span>'
            f'<span class="name">{SEV_LABEL[c]}</span><span class="desc">{SEV_PLAIN[c]}</span></span>'
            f'<span class="val">{p:.0%}</span></div><div class="track">'
            f'<div class="fill" style="--w:{p * 100:.1f}%;--d:{i * 0.12:.2f}s;background:{SEV_COLOR[SEV_LABEL[c]]}"></div>'
            f'<div class="mark" style="left:{base[c] * 100:.1f}%" title="How common this level is in the data"></div>'
            f'</div></div>')
    st.markdown('<div class="bars">' + "".join(rows) + "</div>", unsafe_allow_html=True)




# ================================================================= predict severity + future scenario
TIME_FEATS = {"Hour", "Day", "Month", "Weekend", "Peak_Hour", "day_of_week", "Day_of_Week"}
SPEED_LIMITS = [20, 30, 40, 50, 60, 70]
# (label of the widget group, the predictors that belong in it)
GROUPS = [
    ("Where", ["police_force", "urban_or_rural_area", "trunk_road_flag"]),
    ("The road", ["first_road_class", "road_type", "speed_limit", "junction_detail", "junction_control",
                  "second_road_class", "pedestrian_crossing"]),
    ("Conditions", ["light_conditions", "weather_conditions", "road_surface_conditions",
                    "special_conditions_at_site", "carriageway_hazards"]),
    ("Who is involved", ["number_of_vehicles", "n_motorcycles", "n_pedal_cycles", "n_bus_coach",
                         "n_goods_vehicles", "youngest_driver_age", "oldest_driver_age", "pedestrian_involved"]),
]
INT_WIDGETS = {  # label, min, max, default
    "number_of_vehicles": (1, 12, 2), "n_motorcycles": (0, 6, 0), "n_pedal_cycles": (0, 6, 0),
    "n_bus_coach": (0, 4, 0), "n_goods_vehicles": (0, 6, 0), "youngest_driver_age": (16, 100, 30),
    "oldest_driver_age": (16, 100, 45)}


def missing_files(names):
    return [n for n in names if not (Path(folder) / n).exists()]


def need_files(names, what):
    callout(f"<b>{what} needs {len(names)} more file(s)</b> in the data folder: "
            + ", ".join(f"<code>{html.escape(n)}</code>" for n in names)
            + ". They are created by the notebook (Cell D re-exports them for the final model).", warn=True)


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


@st.cache_resource(show_spinner=False)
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
    gone = missing_files([MODEL_FILE, SETTINGS_FILE])
    if gone:
        need_files(gone, "This page")
        return None
    try:
        with loading("Loading the trained model…", "Waking up the prediction engine"):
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


def feature_widgets(prefix, cols, settings, skip=()):
    """One widget per model predictor that is not date or hour. Returns {predictor: value}."""
    cat_opts = settings.get("categorical_options", {})
    ranges = settings.get("numeric_ranges", {})
    binary = set(settings.get("binary_features", []))
    vals = {}
    todo = [f for f in cols if f not in TIME_FEATS and f not in skip]
    placed = set()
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
    fs = [c for c in classes if c <= 2]
    return base, float(base[fs].sum())


def uses_caption(cols):
    st.caption("The model uses " + str(len(cols)) + " details: " + ", ".join(fname(c) for c in cols) + ".")


def predictor():
    with keyed("page_predict"):
        hero("NEW COLLISION", "Predict the severity of a new collision",
             "Describe a collision: where, when, the weather and the road. The final model, trained on thousands of "
             "past collisions, shows which severity level the details point to.")
        sev_legend()

        loaded = load_for_page()
        if loaded is None:
            return
        pipe, settings = loaded
        cols = model_columns(pipe, settings)
        model_name = settings.get("best_model", best_model)
        balancing = settings.get("best_balancing", best_method)

        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown("#### 1. Describe the collision")
            when = st.date_input("Date", value=date.today(), key="pr_date")
            hour = st.slider("Hour of day", 0, 23, 17, help="0 = midnight, 17 = 5 pm", key="pr_hour")
            vals = feature_widgets("pr", cols, settings)

        X = build_frame(cols, vals, [(when, hour, {})])
        proba = pipe.predict_proba(X)[0]
        classes = [int(c) for c in pipe.classes_]
        top = int(pipe.predict(X)[0])                      # the decision rule is applied inside predict()
        base, base_fs = base_rates(classes)
        hi_score = float(sum(p_ for c, p_ in zip(classes, proba) if c <= 2))

        with right:
            st.markdown("#### 2. What the model expects")
            a, b = st.columns(2)
            insight(a, "Predicted level", SEV_LABEL[top], f"{SEV_PLAIN[top].capitalize()} · after the decision rule")
            insight(b, "Leaning to Fatal or Serious", pct(hi_score),
                    f"{'Above' if hi_score > base_fs else 'Below'} the usual {pct(base_fs)}")
            score_bars(classes, proba, base, top)
            st.caption("Bar = the model's score. Thin mark = how common that level is in the data. The predicted level "
                       "also applies the decision rule, which can differ from the highest bar.")
            callout("<b>Read with care:</b> these are scores, not real-world chances (the model learned with extra "
                    "weight on the rare levels). Fatal is rare and the hardest to spot: on the test data "
                    f"{pct(pb['Fatal_recall'])} of real Fatal collisions were caught and only {pct(pb['Fatal_precision'])} "
                    "of Fatal alerts were real.", warn=True)
            uses_caption(cols)
        st.caption(f"Model: {model_name} with {balancing}")


# ---------------------------------------------------------------- future scenario
def scenario_figure(x, y, base, title, xtitle, xticks=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Fatal + Serious score",
                             line=dict(color=ORANGE, width=3), marker=dict(size=7),
                             hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_hline(y=base, line_dash="dash", line_color="#8892a6",
                  annotation_text=f"Usual share in the data ({base:.0%})", annotation_position="bottom right")
    fig.update_yaxes(tickformat=".0%", title="Leaning to Fatal or Serious", rangemode="tozero")
    fig.update_xaxes(title=xtitle, **({"tickmode": "array", "tickvals": xticks[0], "ticktext": xticks[1]} if xticks else {}))
    fig.update_layout(title=title)
    return style(fig, 360)


def scenario():
    with keyed("page_scenario"):
        hero("WHAT-IF", "Future scenario: how severe could a collision be?",
             "Choose a future date and the conditions you expect. The final model scores the severity "
             "for every hour of that day and for every month of the year.")
        sev_legend()

        loaded = load_for_page()
        if loaded is None:
            return
        pipe, settings = loaded
        cols = model_columns(pipe, settings)
        model_name = settings.get("best_model", best_model)
        balancing = settings.get("best_balancing", best_method)

        callout("<b>Read with care:</b> the future is not known, so the conditions below are your own "
                "<b>what-if assumptions</b>, not a forecast. The scores are not real-world chances (the model learned "
                f"with extra weight on the rare levels). It learned from collisions recorded in {YEARS[0]}–{YEARS[1]} and "
                "does not know about future changes in roads, vehicles or police reporting.", warn=True)

        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown("#### 1. Set the scenario")
            when = st.date_input("Future date", value=date.today() + timedelta(days=365), min_value=date.today(),
                                 key="sc_date", help="Pick any date from today onwards.")
            hour = st.slider("Hour used for the year view", 0, 23, 17, key="sc_hour", help="0 = midnight, 17 = 5 pm")
            vals = feature_widgets("sc", cols, settings, skip={"light_conditions"})
            if "light_conditions" in cols:
                st.caption("Light is set automatically from the date and hour (roughly the daylight in Great Britain).")

        classes = [int(c) for c in pipe.classes_]
        hi_idx = [i for i, c in enumerate(classes) if c <= 2]
        base, base_fs = base_rates(classes)

        def over(d, h):
            return {"light_conditions": light_code(d, h)} if "light_conditions" in cols else {}

        # ---- across the 24 hours of the chosen date
        Xd = build_frame(cols, vals, [(when, h, over(when, h)) for h in range(24)])
        day_proba = pipe.predict_proba(Xd)
        day_hi = day_proba[:, hi_idx].sum(axis=1)
        day_top = [int(c) for c in pipe.predict(Xd)]
        peak = int(np.argmax(day_hi))
        main = int(pd.Series(day_top).mode().iloc[0])

        # ---- across the 12 months (15th of each month, at the chosen hour)
        month_dates = [date(when.year, m, 15) for m in range(1, 13)]
        Xy = build_frame(cols, vals, [(d, hour, over(d, hour)) for d in month_dates])
        yr_hi = pipe.predict_proba(Xy)[:, hi_idx].sum(axis=1)
        mnames = [d.strftime("%b") for d in month_dates]

        with right:
            st.markdown(f"#### 2. What the model expects on {when:%d %B %Y}")
            a, b, c = st.columns(3)
            insight(a, "Most common prediction", SEV_LABEL[main], f"{SEV_PLAIN[main].capitalize()} · across the 24 hours")
            insight(b, "Leaning to Fatal or Serious", pct(float(day_hi.mean())),
                    f"{'Above' if day_hi.mean() > base_fs else 'Below'} the usual {pct(base_fs)} · day average")
            insight(c, "Highest-risk hour", f"{peak:02d}:00", f"Fatal + Serious score {pct(float(day_hi[peak]))}")
            show(scenario_figure(list(range(24)), day_hi, base_fs, f"Across the day: {when:%d %B %Y}", "Hour of day (0 = midnight)",
                                 xticks=(list(range(0, 24, 3)), [f"{h:02d}" for h in range(0, 24, 3)])))
            show(scenario_figure(mnames, yr_hi, base_fs, f"Across the year {when.year} (15th of each month, {hour:02d}:00)", "Month"))

        with st.expander("Hour-by-hour scores"):
            tbl = pd.DataFrame(day_proba, columns=[SEV_LABEL[c] for c in classes])
            tbl.insert(0, "Hour", [f"{h:02d}:00" for h in range(24)])
            tbl["Predicted"] = [SEV_LABEL[c] for c in day_top]
            tbl["Fatal + Serious"] = day_hi
            html_table(tbl.set_index("Hour"), fmt={**{SEV_LABEL[c]: "{:.0%}" for c in classes}, "Fatal + Serious": "{:.0%}"})
        with st.expander("ℹ️ How this page works"):
            st.markdown(
                f"- **Model:** {model_name} with {balancing}, the same trained model as the Predict Severity page.\n"
                "- **Input:** the date sets the month, day and weekday; the hour and your assumed road, vehicle and "
                "weather details are fed to the model exactly like a real collision record.\n"
                "- **Output:** the model's score for each severity level. The chart shows the combined score for "
                "Fatal + Serious against how common they are in the data (dashed line).\n"
                "- **Limit:** it does not forecast how many collisions will happen and it does not know the future weather.")
        uses_caption(cols)
        st.caption(f"Model: {model_name} with {balancing}")


# ================================================================= navigation (real top menu)
brand_bar()
PAGES = [
    st.Page(overview, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(explorer, title="Risk Explorer", icon="🔎", url_path="explore"),
    st.Page(training, title="Model Training", icon="🧠", url_path="training"),
    st.Page(results, title="Test Results", icon="🎯", url_path="results"),
    st.Page(predictor, title="Predict Severity", icon="🔮", url_path="predict"),
    st.Page(scenario, title="Future Scenario", icon="📈", url_path="scenario"),
]
try:
    nav = st.navigation(PAGES, position="top")
except TypeError:  # Streamlit 1.36 - 1.45: menu goes to the sidebar (hamburger button on phones)
    nav = st.navigation(PAGES)
nav.run()

st.markdown("---")
st.caption("Data: DfT road safety data (STATS19), Great Britain, random sample · Severity = Fatal, Serious or Slight "
           "as recorded by police · 4 machine-learning models compared (Random Forest, SVM, LightGBM, XGBoost) · "
           "Python, scikit-learn, XGBoost, LightGBM, Streamlit")
data_settings()
