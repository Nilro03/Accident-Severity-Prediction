"""
AccidentIQ - Road Collision Severity Dashboard (Streamlit), STATS19 edition
4 pages: Overview, Explore, Predict, Model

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
    STATS19_Model_<Name>.joblib               optional, one per model (notebook Cell E): lets the Predict page switch models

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
.hero .hero-title{font-size:clamp(1.7rem,3vw,2.5rem);margin:10px 0 8px;line-height:1.14;font-weight:800;
                  letter-spacing:-.02em;padding:0;}
.hero p{font-size:1.02rem;margin:0;max-width:900px;line-height:1.6;opacity:.85;}
.tag{display:inline-flex;align-items:center;font-size:.7rem;letter-spacing:1.4px;font-weight:700;color:var(--accent);
     text-transform:uppercase;border:1px solid rgba(46,155,214,.55);border-radius:999px;padding:5px 11px;
     background:rgba(46,155,214,.08);}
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


/* Overview: animated collision scene. One 9 s loop = one collision; the 27 s loop = Slight, Serious, Fatal. */
@property --nw{syntax:'<integer>';initial-value:0;inherits:false;}
@property --nt{syntax:'<integer>';initial-value:0;inherits:false;}
.cnt{animation:countup 1.8s cubic-bezier(.2,.8,.2,1) .25s backwards;counter-reset:cw var(--nw) ct var(--nt);}
.cnt::after{content:counter(cw);}
.cnt.dec::after{content:counter(cw) "." counter(ct) "%";}
.cnt{--nw:var(--tw,0);--nt:var(--tt,0);}
@keyframes countup{from{--nw:0;--nt:0;}to{--nw:var(--tw,0);--nt:var(--tt,0);}}

.scene{border-radius:22px;overflow:hidden;margin-bottom:22px;border:1px solid var(--line);box-shadow:0 12px 34px var(--shadow);
       background:linear-gradient(180deg,rgba(15,23,42,.92),rgba(15,23,42,.98));color:#E5EDF7;}
.scene-head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;padding:18px 24px 0;}
.scene-head .big{font-size:2.1rem;font-weight:800;letter-spacing:-.02em;color:#5CC0F2;line-height:1;}
.scene-head .txt{font-size:.95rem;opacity:.8;line-height:1.5;}
.stage{position:relative;height:196px;overflow:hidden;
       background-image:radial-gradient(rgba(148,163,184,.16) 1px,transparent 1.2px);background-size:22px 22px;}
.layer{position:absolute;inset:0;animation:shake 9s linear infinite;}
.road{position:absolute;left:0;right:0;bottom:0;height:44px;background:#0A101D;border-top:2px solid rgba(148,163,184,.35);}
.road::after{content:"";position:absolute;left:0;right:0;top:20px;height:3px;
             background:repeating-linear-gradient(90deg,rgba(226,232,240,.55) 0 26px,transparent 26px 50px);}
.veh{position:absolute;bottom:41px;left:50%;width:108px;height:46px;}
.veh.a{margin-left:-108px;animation:carA 9s infinite;}
.veh.b{margin-left:-4px;animation:carB 9s infinite;}
.car{position:relative;width:100%;height:100%;}
.car.flip{transform:scaleX(-1);}
.car .body{position:absolute;left:0;right:0;bottom:8px;height:24px;border-radius:10px 12px 6px 6px;background:var(--c);}
.car .body::after{content:"";position:absolute;right:2px;top:6px;width:7px;height:6px;border-radius:2px;background:#FDE68A;
                  box-shadow:0 0 10px 2px rgba(253,230,138,.65);}
.car .body::before{content:"";position:absolute;left:2px;top:6px;width:5px;height:6px;border-radius:2px;background:#EF4444;}
.car .cab{position:absolute;left:24px;width:56px;bottom:30px;height:18px;border-radius:12px 14px 2px 2px;background:var(--c);
          filter:brightness(.9);}
.car .cab::after{content:"";position:absolute;inset:4px 6px 0 6px;border-radius:8px 10px 0 0;background:rgba(15,23,42,.6);}
.car .wh{position:absolute;bottom:0;width:20px;height:20px;box-sizing:border-box;border-radius:50%;background:#0F172A;
         border:4px solid #64748B;}
.car .wh.w1{left:14px;}.car .wh.w2{right:14px;}
@keyframes carA{
  0%{transform:translateX(-60vw);opacity:1;animation-timing-function:cubic-bezier(.45,0,.85,.5);}
  40%{transform:translateX(0) rotate(0);}
  46%{transform:translateX(-16px) rotate(-5deg);}
  86%{transform:translateX(-16px) rotate(-5deg);opacity:1;}
  95%,100%{transform:translateX(-16px) rotate(-5deg);opacity:0;}}
@keyframes carB{
  0%{transform:translateX(60vw);opacity:1;animation-timing-function:cubic-bezier(.45,0,.85,.5);}
  40%{transform:translateX(0) rotate(0);}
  46%{transform:translateX(16px) rotate(5deg);}
  86%{transform:translateX(16px) rotate(5deg);opacity:1;}
  95%,100%{transform:translateX(16px) rotate(5deg);opacity:0;}}
@keyframes shake{0%,40%,46%,100%{transform:none;}41%{transform:translate(-5px,2px);}42%{transform:translate(5px,-2px);}
                 43%{transform:translate(-3px,1px);}44%{transform:translate(2px,0);}}
.spark{position:absolute;left:50%;bottom:68px;width:6px;height:6px;margin-left:-3px;border-radius:50%;background:#FDE68A;
       opacity:0;animation:spark 9s ease-out infinite;}
@keyframes spark{0%,39.5%{opacity:0;transform:translate(0,0);}40%{opacity:1;}
                 55%{opacity:0;transform:translate(var(--dx),var(--dy));}100%{opacity:0;}}
.burst{position:absolute;left:50%;bottom:48px;width:130px;height:130px;margin-left:-65px;border-radius:50%;opacity:0;
       background:radial-gradient(circle,var(--bc) 0%,transparent 68%);animation:burst 27s ease-out infinite;
       animation-delay:var(--dl);}
@keyframes burst{0%,13.2%{opacity:0;transform:scale(.1);}13.6%{opacity:.95;transform:scale(.5);}
                 18%{opacity:0;transform:scale(2.3);}100%{opacity:0;}}
.badge{position:absolute;left:50%;bottom:122px;display:inline-flex;align-items:center;gap:8px;white-space:nowrap;
       padding:7px 14px;border-radius:999px;font-size:.88rem;font-weight:700;opacity:0;transform:translate(-50%,10px);
       background:rgba(15,23,42,.92);border:1px solid var(--bc);box-shadow:0 0 22px -4px var(--bc);
       animation:badge 27s infinite;animation-delay:var(--dl);}
.badge i{width:9px;height:9px;border-radius:50%;background:var(--bc);}
.badge span{font-weight:500;opacity:.75;}
@keyframes badge{0%,14%{opacity:0;transform:translate(-50%,10px) scale(.85);}16%{opacity:1;transform:translate(-50%,0) scale(1.06);}
                 17.5%{transform:translate(-50%,0) scale(1);}29%{opacity:1;transform:translate(-50%,0);}
                 31%,100%{opacity:0;transform:translate(-50%,-8px);}}
.sev-row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:16px 24px 20px;}
.sev{padding:12px 14px;border-radius:14px;border:1px solid rgba(148,163,184,.25);background:rgba(148,163,184,.06);
     animation:sevon 27s infinite;animation-delay:var(--dl);}
.sev .top{display:flex;justify-content:space-between;align-items:baseline;gap:8px;}
.sev .nm{display:flex;align-items:center;gap:8px;font-weight:700;font-size:.95rem;}
.sev .nm i{width:10px;height:10px;border-radius:50%;background:var(--bc);}
.sev .pc{font-size:1.35rem;font-weight:800;font-variant-numeric:tabular-nums;}
.sev .ds{font-size:.8rem;opacity:.65;margin-top:2px;}
.sev .track{height:8px;background:rgba(148,163,184,.16);border-color:rgba(148,163,184,.25);margin-top:10px;}
@keyframes sevon{0%,13%{border-color:rgba(148,163,184,.25);background:rgba(148,163,184,.06);}
                 15%,29%{border-color:var(--bc);background:rgba(148,163,184,.14);}
                 31%,100%{border-color:rgba(148,163,184,.25);background:rgba(148,163,184,.06);}}

/* Scene extras: trees, traffic light (turns red at the crash), motorcycle riding past */
.scenery{position:absolute;inset:0;}
.tree{position:absolute;bottom:44px;width:64px;height:100px;transform-origin:50% 100%;animation:sway 5.5s ease-in-out infinite;}
.tree.big{left:8%;}
.tree.sm{left:23%;scale:.62;animation-delay:-2.2s;}
.tree .trunk{position:absolute;left:50%;bottom:0;width:10px;height:50px;margin-left:-5px;border-radius:3px;
             background:linear-gradient(90deg,#6B4A2E,#8A6140);}
.tree .crown{position:absolute;left:50%;bottom:30px;width:48px;height:48px;margin-left:-24px;border-radius:50%;background:#2F9E6B;
             box-shadow:-15px 12px 0 -3px #278A5C,15px 10px 0 -3px #3AB67C;}
.tree .crown::after{content:"";position:absolute;left:9px;top:-16px;width:30px;height:30px;border-radius:50%;background:#3AB67C;}
@keyframes sway{0%,100%{transform:rotate(-1.4deg);}50%{transform:rotate(1.4deg);}}
.tlight{position:absolute;bottom:44px;left:70%;width:20px;height:100px;}
.tlight .pole{position:absolute;left:50%;bottom:0;width:4px;height:70px;margin-left:-2px;background:#64748B;}
.tlight .box{position:absolute;left:0;bottom:58px;width:20px;height:40px;box-sizing:border-box;border-radius:5px;background:#0B1220;
             border:1px solid #475569;display:flex;flex-direction:column;justify-content:space-evenly;align-items:center;}
.lamp{display:block;width:9px;height:9px;border-radius:50%;opacity:.2;}
.lamp.r{background:#EF4444;animation:lampR 9s infinite;}
.lamp.y{background:#F59E0B;animation:lampY 9s infinite;}
.lamp.g{background:#22B07D;animation:lampG 9s infinite;}
@keyframes lampR{0%,38.9%{opacity:.2;box-shadow:none;}39%,91%{opacity:1;box-shadow:0 0 10px 3px rgba(239,68,68,.75);}92%,100%{opacity:.2;box-shadow:none;}}
@keyframes lampY{0%,32%{opacity:.2;box-shadow:none;}33%,38.9%{opacity:1;box-shadow:0 0 10px 3px rgba(245,158,11,.75);}39%,100%{opacity:.2;box-shadow:none;}}
@keyframes lampG{0%,32%{opacity:1;box-shadow:0 0 10px 3px rgba(34,176,125,.7);}33%,91%{opacity:.2;box-shadow:none;}
                 92%,100%{opacity:1;box-shadow:0 0 10px 3px rgba(34,176,125,.7);}}
.mc{position:absolute;bottom:2px;left:0;width:80px;height:52px;scale:.7;transform-origin:0 100%;animation:moto 9s linear infinite;}
.mc .w{position:absolute;bottom:0;width:24px;height:24px;box-sizing:border-box;border-radius:50%;border:4px solid #CBD5E1;background:#0F172A;}
.mc .w1{left:0;}.mc .w2{right:0;}
.mc .eng{position:absolute;left:24px;bottom:9px;width:26px;height:11px;border-radius:3px;background:#475569;}
.mc .tank{position:absolute;left:24px;bottom:20px;width:28px;height:13px;border-radius:9px 11px 3px 3px;background:#F59E0B;}
.mc .seat{position:absolute;left:8px;bottom:22px;width:22px;height:5px;border-radius:3px;background:#1E293B;}
.mc .fork{position:absolute;right:11px;bottom:11px;width:4px;height:28px;border-radius:2px;background:#CBD5E1;
          transform:rotate(-22deg);transform-origin:50% 100%;}
.mc .rider{position:absolute;left:16px;bottom:27px;width:16px;height:21px;border-radius:7px;background:#E2E8F0;
           transform:rotate(18deg);transform-origin:50% 100%;}
.mc .rider::before{content:"";position:absolute;left:4px;top:-12px;width:13px;height:13px;border-radius:50%;background:#EF4444;}
.mc .rider::after{content:"";position:absolute;left:11px;top:6px;width:22px;height:5px;border-radius:3px;background:#E2E8F0;
                  transform:rotate(24deg);transform-origin:0 50%;}
.mc::after{content:"";position:absolute;right:3px;bottom:36px;width:6px;height:6px;border-radius:50%;background:#FDE68A;
           box-shadow:0 0 8px 2px rgba(253,230,138,.7);}
@keyframes moto{0%{translate:-120px 0;}100%{translate:100vw 0;}}

/* Predict page: best-model card + model switcher */
.bestm{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:16px 20px;border-radius:16px;
       margin:0 0 12px;background:linear-gradient(90deg,rgba(34,176,125,.20),rgba(34,176,125,.05));border:1px solid rgba(34,176,125,.5);}
.bestm .who{display:flex;align-items:center;gap:14px;}
.bestm .star{width:42px;height:42px;border-radius:12px;display:inline-flex;align-items:center;justify-content:center;font-size:1.3rem;
             color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 6px 16px rgba(46,155,214,.3);}
.bestm .nm{font-size:1.3rem;font-weight:800;line-height:1.2;letter-spacing:-.01em;}
.bestm .sub{font-size:.84rem;opacity:.72;margin-top:2px;}
.bestm .stats{display:flex;gap:26px;flex-wrap:wrap;}
.bestm .st b{display:block;font-size:1.35rem;font-weight:800;color:var(--accent);font-variant-numeric:tabular-nums;line-height:1.2;}
.bestm .st span{font-size:.78rem;opacity:.7;}

/* Page-in animation (each page has its own keyframe name so it replays when you switch pages) */
__ANIM__

@media(max-width:760px){
 .block-container{padding-left:1rem;padding-right:1rem;padding-top:4.6rem;}
 .hero{padding:22px 20px;border-radius:18px;}
 .hero .hero-title{font-size:1.65rem;}
 .hero p{font-size:.94rem;}
 .steps{flex-direction:column;}
 .arrow{transform:rotate(90deg);}
 .sev-row{grid-template-columns:1fr;padding:14px 16px 16px;}
 .scene-head{padding:16px 16px 0;}
 .scene-head .big{font-size:1.7rem;}
 .badge{bottom:116px;font-size:.8rem;}
 .tlight{left:84%;}
 .tree.big{left:3%;}
 .tree.sm{left:17%;}
 .bestm{padding:14px 16px;}
}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important;}
 .fill{width:var(--w) !important;}
 .veh.a{transform:translateX(-16px) rotate(-5deg);}
 .veh.b{transform:translateX(16px) rotate(5deg);}
 .badge.first{opacity:1;transform:translate(-50%,0);}}
</style>
"""


def page_anim_css():
    out = []
    for key, kf in (("overview", "riseA"), ("explore", "riseB"), ("model", "riseC"), ("predict", "riseE")):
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
    """Page header card (same on every page): small pill, big title, one-line explanation."""
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><div class="hero-title">{title}</div><p>{sub}</p></div>',
                unsafe_allow_html=True)


SCENERY = (
    '<div class="scenery"><div class="tree big"><div class="trunk"></div><div class="crown"></div></div>'
    '<div class="tree sm"><div class="trunk"></div><div class="crown"></div></div>'
    '<div class="tlight"><div class="pole"></div><div class="box"><i class="lamp r"></i><i class="lamp y"></i>'
    '<i class="lamp g"></i></div></div></div>')
MOTORCYCLE = ('<div class="mc"><div class="w w1"></div><div class="w w2"></div><div class="eng"></div><div class="fork"></div>'
              '<div class="tank"></div><div class="seat"></div><div class="rider"></div></div>')


def crash_scene(df):
    """Animated collision scene for the Overview page. The numbers on it come from the data (share of each severity)."""
    n = len(df)
    share = df["Severity"].value_counts(normalize=True).reindex([3, 2, 1]).fillna(0)      # Slight, Serious, Fatal
    big_n, big_unit = (round(n / 1000), "K") if n >= 10000 else (n, "")
    sevs = []
    for k, code in enumerate([3, 2, 1]):
        v = round(float(share[code]) * 100, 1)
        sevs.append(dict(label=SEV_LABEL[code], plain=SEV_PLAIN[code], color=SEV_COLOR[SEV_LABEL[code]],
                         w=int(v), t=int(round((v - int(v)) * 10)), val=v, delay=f"{k * 9}s"))
    badges = "".join(
        f'<div class="badge{" first" if k == 0 else ""}" style="--bc:{x["color"]};--dl:{x["delay"]}"><i></i>{x["label"]}'
        f'<span>{x["val"]:.1f}% of collisions</span></div>' for k, x in enumerate(sevs))
    bursts = "".join(f'<div class="burst" style="--bc:{x["color"]};--dl:{x["delay"]}"></div>' for x in sevs)
    sparks = "".join(f'<i class="spark" style="--dx:{dx}px;--dy:{dy}px"></i>'
                     for dx, dy in [(-70, -50), (-46, -78), (-14, -92), (18, -88), (50, -74), (76, -46), (-88, -18), (90, -14)])
    rows = "".join(
        f'<div class="sev" style="--bc:{x["color"]};--dl:{x["delay"]}"><div class="top">'
        f'<span class="nm"><i></i>{x["label"]}</span><span class="pc cnt dec" style="--tw:{x["w"]};--tt:{x["t"]}"></span>'
        f'</div><div class="ds">{x["plain"]}</div>'
        f'<div class="track"><div class="fill" style="--w:{min(x["val"], 100):.1f}%;--d:.3s;background:{x["color"]}"></div></div></div>'
        for x in sevs)
    st.markdown(
        '<div class="scene">'
        f'<div class="scene-head"><span class="big"><span class="cnt" style="--tw:{big_n}"></span>{big_unit}</span>'
        '<span class="txt">real collisions analysed. Every one ends as Slight, Serious or Fatal.</span></div>'
        f'<div class="stage">{SCENERY}<div class="layer">{sparks}'
        '<div class="veh a" style="--c:#2E9BD6"><div class="car"><div class="cab"></div><div class="body"></div>'
        '<div class="wh w1"></div><div class="wh w2"></div></div></div>'
        '<div class="veh b" style="--c:#6366F1"><div class="car flip"><div class="cab"></div><div class="body"></div>'
        '<div class="wh w1"></div><div class="wh w2"></div></div></div></div>'
        f'{bursts}{badges}<div class="road"></div>{MOTORCYCLE}</div>'
        f'<div class="sev-row">{rows}</div></div>', unsafe_allow_html=True)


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
                if f in cat_opts or (f in acc.columns and f not in INT_WIDGETS and f != "speed_limit" and f not in binary
                                     and f in CODE_LABELS):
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


# ================================================================= pages (4 only: Overview, Explore, Predict, Model)
def header(title, sub):
    st.markdown(f"## {title}")
    st.caption(sub)


def risk_table(df, col, min_n=100):
    """Share of Fatal + Serious collisions for every value of `col` (values with at least min_n collisions)."""
    d = df[df[col] != "Unknown"]
    g = d.groupby(col).agg(n=("Severity", "size"), risk=("Severity", lambda s: (s <= 2).mean()))
    return g[g["n"] >= min_n].sort_values("risk", ascending=False)


GB_LAT, GB_LON = (49.8, 60.9), (-8.7, 1.9)          # Great Britain; anything outside is a data error


def map_view(d, width_px=1000, height_px=480):
    """Centre and zoom that fit the points shown, so the map opens on the data and not on the whole world."""
    if len(d) >= 200:
        lat0, lat1 = d["latitude"].quantile([0.01, 0.99])
        lon0, lon1 = d["longitude"].quantile([0.01, 0.99])
    else:
        lat0, lat1, lon0, lon1 = d["latitude"].min(), d["latitude"].max(), d["longitude"].min(), d["longitude"].max()
    lat_c, lon_c = (lat0 + lat1) / 2, (lon0 + lon1) / 2
    lat_span, lon_span = max(lat1 - lat0, 0.05) * 1.2, max(lon1 - lon0, 0.05) * 1.2
    cos = math.cos(math.radians(lat_c))
    z_lon = math.log2(width_px * 360 / (512 * lon_span))
    z_lat = math.log2(height_px * 360 * cos / (512 * lat_span))
    return dict(lat=lat_c, lon=lon_c), float(min(max(min(z_lon, z_lat), 4.2), 11.5))


def uk_map(df, mode="Points", height=480):
    """Map of Great Britain that opens fitted to the collisions shown (dots, or a density heat map)."""
    d = df.dropna(subset=["latitude", "longitude"])
    d = d[d["latitude"].between(*GB_LAT) & d["longitude"].between(*GB_LON)]
    if d.empty:
        st.info("No collisions with a map position match these filters.")
        return
    center, zoom = map_view(d)
    if mode == "Heat map":
        kw = dict(lat="latitude", lon="longitude", radius=9, center=center, zoom=zoom,
                  color_continuous_scale=[[0, "rgba(46,155,214,0)"], [0.4, CYAN], [0.75, ORANGE], [1, RED]])
        fn = getattr(px, "density_map", None)
        fig = (fn(d, map_style="carto-positron", **kw) if fn else px.density_mapbox(d, mapbox_style="carto-positron", **kw))
        fig.update_coloraxes(showscale=False)
    else:
        d = d.sample(min(len(d), 5000), random_state=1)
        kw = dict(lat="latitude", lon="longitude", color="Severity Label", color_discrete_map=SEV_COLOR,
                  category_orders={"Severity Label": SEV_ORDER[::-1]}, center=center, zoom=zoom, opacity=0.8,
                  hover_name="Severity Label", hover_data={"latitude": False, "longitude": False, "Severity Label": False})
        fn = getattr(px, "scatter_map", None)
        fig = (fn(d, map_style="carto-positron", **kw) if fn else px.scatter_mapbox(d, mapbox_style="carto-positron", **kw))
        fig.update_traces(marker=dict(size=6))
    style(fig, height)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.0, x=0, title=None,
                                                                    bgcolor="rgba(255,255,255,.75)", font=dict(color="#222")))
    show(fig)
    st.caption(f"Showing {min(len(d), 5000):,} of {len(d):,} collisions." if mode == "Points" else
               f"Heat map of {len(d):,} collisions: warmer colour = more collisions.")


def overview():
    with keyed("page_overview"):
        hero("The data", "What the collision data shows",
             "A quick look at the collision data. Use the map switches to see where collisions happen; "
             "the other pages let you filter, predict and check the model.")
        crash_scene(acc)
        sev_fs = (acc["Severity"] <= 2).mean()
        wx = risk_table(acc, "weather_conditions_label") if has("weather_conditions") else pd.DataFrame()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Collisions analysed", f"{len(acc):,}", help=f"Random sample of DfT STATS19 records, {YEARS[0]}–{YEARS[1]}.")
        k2.metric("Fatal or Serious", pct(sev_fs), help="Share of collisions recorded as Fatal or Serious.")
        k3.metric("Busiest hour", f"{int(acc['Hour'].value_counts().idxmax()):02d}:00")
        if len(wx):
            k4.metric("Highest-risk weather", str(wx.index[0]),
                      f"{pct(wx.iloc[0]['risk'])} Fatal or Serious", delta_color="off",
                      help=f"Weather types with at least 100 collisions. Overall: {pct(sev_fs)}.")

        section("Where do collisions happen?")
        m1, m2 = st.columns([3, 2])
        level = m1.radio("Severity shown", ["All"] + SEV_ORDER, horizontal=True)
        mode = m2.radio("Map style", ["Points", "Heat map"], horizontal=True)
        uk_map(acc if level == "All" else acc[acc["Severity Label"] == level], mode)

        left, right = st.columns(2)
        with left:
            section("When?", "Collisions by weekday and hour")
            heat = (acc.groupby(["Weekday", "Hour"]).size().unstack(fill_value=0)
                    .reindex(index=DAYS, columns=range(24), fill_value=0))
            show(style(px.imshow(heat, aspect="auto", color_continuous_scale=HEAT_SCALE,
                                 labels=dict(x="Hour (0 = midnight)", y="", color="Collisions")), 330))
        with right:
            if len(wx):
                section("In what weather?", "Share of collisions that were Fatal or Serious")
                wx8 = wx.head(8).iloc[::-1].reset_index()
                show(style(px.bar(wx8, x="risk", y="weather_conditions_label", orientation="h",
                                  color_discrete_sequence=[ORANGE], labels={"weather_conditions_label": ""})
                           .update_xaxes(tickformat=".0%", title=None), 330))


def explorer():
    with keyed("page_explore"):
        hero("Explore", "Find where and when collisions get serious",
             "Step 1: choose filters. Step 2: the map zooms to the matching collisions and the numbers update. "
             "Leave a filter empty to include everything.")
        c1, c2, c3, c4 = st.columns(4)
        forces_sel, weather_sel = [], []
        if has("police_force"):
            forces_sel = c1.multiselect("Police force area", sorted(acc["police_force_label"].unique()), placeholder="All areas")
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
            st.warning("No collisions match these filters. Try removing one.")
            return
        if len(f) < 100:
            st.warning(f"Only {len(f):,} matching collisions, so treat the percentages as rough.")

        overall, scen = (acc["Severity"] <= 2).mean(), (f["Severity"] <= 2).mean()
        fat_all, fat_scen = (acc["Severity"] == 1).mean(), (f["Severity"] == 1).mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Matching collisions", f"{len(f):,}", f"{len(f) / len(acc):.1%} of all", delta_color="off")
        m2.metric("Fatal or Serious", pct(scen), f"{(scen - overall) * 100:+.1f} pts vs all", delta_color="inverse",
                  help="Red = higher than average.")
        m3.metric("Fatal", f"{fat_scen:.1%}", f"{(fat_scen - fat_all) * 100:+.2f} pts vs all", delta_color="inverse")

        mode = st.radio("Map style", ["Points", "Heat map"], horizontal=True)
        uk_map(f, mode)

        left, right = st.columns(2)

        def share(d):
            return d["Severity Label"].value_counts(normalize=True).reindex(SEV_ORDER).fillna(0).values

        mix = pd.DataFrame({"Severity": SEV_ORDER, "These filters": share(f), "All collisions": share(acc)}).melt(
            id_vars="Severity", var_name="Group", value_name="Share")
        left.markdown("**Severity mix**")
        show(style(px.bar(mix, x="Severity", y="Share", color="Group", barmode="group",
                          color_discrete_sequence=[ORANGE, GREY], category_orders={"Severity": SEV_ORDER})
                   .update_yaxes(tickformat=".0%", title=None).update_xaxes(title=None), 320), left)
        hr = f.groupby("Hour").size().reindex(range(24), fill_value=0).reset_index(name="Collisions")
        right.markdown("**Collisions by hour**")
        show(style(px.area(hr, x="Hour", y="Collisions", color_discrete_sequence=[CYAN])
                   .update_xaxes(title="Hour (0 = midnight)"), 320), right)


# ---------------------------------------------------------------- model switcher (Predict page)
def model_file(name):
    return f"STATS19_Model_{name.replace(' ', '_')}.joblib"


def available_models():
    """{model: file}. The best model comes from STATS19_Best_Model.joblib; the others from the files written by notebook Cell E."""
    ok = {}
    for n in MODELS:
        if n == best_model and (Path(folder) / MODEL_FILE).exists():
            ok[n] = MODEL_FILE
        elif (Path(folder) / model_file(n)).exists():
            ok[n] = model_file(n)
    return ok


@st.cache_resource(show_spinner=False)
def load_model_file(folder, file, stamp):
    import joblib
    for d in (Path(folder), HERE):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    pipe = joblib.load(Path(folder) / file)
    _patch_old_imputers(pipe)
    return pipe


def method_of(name):
    return best_method if name == best_model else BESTM.get(name, "")


def model_stats(name):
    """Test-set scores of a model (its best balancing option, tuned decision rule)."""
    return pick_row(T, name, method_of(name))


def stats_html(r):
    items = [("Balanced score (F1)", pct(r["Macro_F1"])), ("Fatal caught", pct(r["Fatal_recall"])),
             ("Accuracy", pct(r["Accuracy"]))]
    return '<div class="stats">' + "".join(f'<div class="st"><b>{v}</b><span>{k}</span></div>' for k, v in items) + "</div>"


def choose_model(best_pipe):
    """Best-model card, a selector right below it, and the model object to use. Returns (name, pipe)."""
    st.markdown(
        '<div class="bestm"><div class="who"><span class="star">★</span><div>'
        f'<div class="nm">{html.escape(best_model)}</div>'
        f'<div class="sub">Best model · {html.escape(best_method)} + decision rule · scores on unseen test data</div></div></div>'
        f'{stats_html(pb)}</div>', unsafe_allow_html=True)
    avail = available_models()
    options = [m for m in MODELS if m in avail] or [best_model]
    pick = st.radio("Model used for the prediction", options, horizontal=True, key="pred_model",
                    index=options.index(best_model) if best_model in options else 0,
                    format_func=lambda n: f"{n}  ★ best" if n == best_model else n,
                    help="All four models learned from the same training data. Change the model to see how the result changes.")
    missing = [m for m in MODELS if m not in avail]
    if missing:
        st.caption(f"Only the best model is saved so far. To switch to {', '.join(missing)}, run Cell E in the notebook "
                   "(it writes one .joblib file per model) and copy those files into the data folder.")
    if pick == best_model or pick not in avail:
        return best_model, best_pipe
    try:
        with loading(f"Loading {pick}…", "Switching the prediction engine"):
            stamp = (Path(folder) / avail[pick]).stat().st_mtime
            pipe = load_model_file(folder, avail[pick], stamp)
    except Exception as e:
        st.error(f"{pick} could not be loaded ({type(e).__name__}: {e}). Showing the best model instead.")
        return best_model, best_pipe
    r = model_stats(pick)
    callout(f"You are viewing <b>{html.escape(pick)}</b> ({html.escape(method_of(pick))}), not the best model. Its scores on "
            f"unseen test data: balanced score {pct(r['Macro_F1'])}, Fatal caught {pct(r['Fatal_recall'])}, accuracy "
            f"{pct(r['Accuracy'])}. The best model is <b>{html.escape(best_model)}</b>.", warn=True)
    return pick, pipe


# ---------------------------------------------------------------- predict (single collision + future what-if)
def predict_tab(pipe, settings, cols, model_name=None):
    st.caption("Step 1: set the date, hour and details on the left. Step 2: read the result on the right; it updates as you change them.")
    left, right = st.columns([2, 3], gap="large")
    with left:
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
        a, b = st.columns(2)
        insight(a, f"Predicted level · {html.escape(model_name or best_model)}", SEV_LABEL[top], SEV_PLAIN[top].capitalize())
        insight(b, "Leaning to Fatal or Serious", pct(hi_score),
                f"{'Above' if hi_score > base_fs else 'Below'} the usual {pct(base_fs)}")
        score_bars(classes, proba, base, top)
        st.caption("Bar = the model's score. Thin mark = how common that level is in the data. These are scores, not "
                   f"real-world chances. Fatal is the hardest level: only {pct(model_stats(model_name or best_model)['Fatal_precision'])} of the model's "
                   "Fatal alerts were real on the test data.")


def scenario_figure(x, y, base, title, xtitle, xticks=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Fatal + Serious score",
                             line=dict(color=ORANGE, width=3), marker=dict(size=7),
                             hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_hline(y=base, line_dash="dash", line_color="#8892a6",
                  annotation_text=f"Usual share ({base:.0%})", annotation_position="bottom right")
    fig.update_yaxes(tickformat=".0%", title=None, rangemode="tozero")
    fig.update_xaxes(title=xtitle, **({"tickmode": "array", "tickvals": xticks[0], "ticktext": xticks[1]} if xticks else {}))
    fig.update_layout(title=title, showlegend=False)
    return style(fig, 320)


def whatif_tab(pipe, settings, cols):
    st.caption("Choose a future date and the conditions you expect. These are your own assumptions, not a forecast: "
               "the model learned from past collisions and does not know the future weather.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        when = st.date_input("Future date", value=date.today() + timedelta(days=365), min_value=date.today(), key="sc_date")
        hour = st.slider("Hour used for the year chart", 0, 23, 17, key="sc_hour", help="0 = midnight, 17 = 5 pm")
        vals = feature_widgets("sc", cols, settings, skip={"light_conditions"})
        if "light_conditions" in cols:
            st.caption("Light is set from the date and hour (roughly the daylight in Great Britain).")
    classes = [int(c) for c in pipe.classes_]
    hi_idx = [i for i, c in enumerate(classes) if c <= 2]
    base, base_fs = base_rates(classes)

    def over(d, h):
        return {"light_conditions": light_code(d, h)} if "light_conditions" in cols else {}

    Xd = build_frame(cols, vals, [(when, h, over(when, h)) for h in range(24)])
    day_hi = pipe.predict_proba(Xd)[:, hi_idx].sum(axis=1)
    peak = int(np.argmax(day_hi))
    month_dates = [date(when.year, m, 15) for m in range(1, 13)]
    Xy = build_frame(cols, vals, [(d, hour, over(d, hour)) for d in month_dates])
    yr_hi = pipe.predict_proba(Xy)[:, hi_idx].sum(axis=1)
    with right:
        a, b = st.columns(2)
        insight(a, "Day average", pct(float(day_hi.mean())),
                f"Fatal or Serious score · {'above' if day_hi.mean() > base_fs else 'below'} the usual {pct(base_fs)}")
        insight(b, "Highest-risk hour", f"{peak:02d}:00", f"Score {pct(float(day_hi[peak]))}")
        show(scenario_figure(list(range(24)), day_hi, base_fs, f"Across {when:%d %B %Y}", "Hour (0 = midnight)",
                             xticks=(list(range(0, 24, 3)), [f"{h:02d}" for h in range(0, 24, 3)])))
        show(scenario_figure([d.strftime("%b") for d in month_dates], yr_hi, base_fs,
                             f"Across {when.year} (15th of each month, {hour:02d}:00)", "Month"))


def predictor():
    with keyed("page_predict"):
        hero("New accident", "Predict the severity of a new accident",
             "Describe an accident: where, when, the weather and the road. The best model, trained on thousands of "
             "past accidents, shows which severity level the details point to.")
        loaded = load_for_page()
        if loaded is None:
            return
        best_pipe, settings = loaded
        chosen, pipe = choose_model(best_pipe)
        cols = model_columns(pipe, settings)
        t1, t2 = st.tabs(["Predict a collision", "What if: a future date"])
        with t1:
            predict_tab(pipe, settings, cols, chosen)
        with t2:
            whatif_tab(pipe, settings, cols)
        with st.expander("What the model uses"):
            st.write(", ".join(fname(c) for c in cols) + ".")
        st.caption(f"Model used: {chosen} with {method_of(chosen)}." + ("" if chosen != best_model else " This is the best model."))


# ---------------------------------------------------------------- model (test results + how it was built)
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
    st.caption(f"20% of the collisions were hidden from the models. The final model ({best_model}, {best_method}) guessed "
               "their severity and the guesses were compared with what really happened.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Balanced score (F1)", pct(pb["Macro_F1"]), f"{(pb['Macro_F1'] - BASE_F1) * 100:+.0f} pts vs always Slight",
              help=HELP["f1"])
    k2.metric("Fatal caught", pct(pb["Fatal_recall"]), f"{pct(pb['Fatal_precision'])} of alerts real", delta_color="off",
              help="Share of real Fatal collisions the model spotted, and how often a Fatal alert was right.")
    k3.metric("Serious caught", pct(pb["Serious_recall"]), help=HELP["recall"])
    k4.metric("Overall accuracy", pct(pb["Accuracy"]), f"{(pb['Accuracy'] - BASE_ACC) * 100:+.0f} pts vs always Slight",
              delta_color="off", help=HELP["acc"])
    st.caption(f"'Always Slight' means guessing Slight every time: {pct(BASE_ACC)} accurate, but it never finds a Fatal or "
               "Serious collision. The final model gives up some accuracy to find them.")

    left, right = st.columns(2)
    cmp_ = pd.concat([pick_row(T, n, BESTM[n]).to_frame().T for n in MODELS], ignore_index=True)
    cmp_["Option"] = cmp_["Model"]
    for c in ("Macro_recall", "Macro_F1", "ROC_AUC"):
        cmp_[c] = pd.to_numeric(cmp_[c])
    pl = cmp_.rename(columns={"Macro_recall": "Catch rate (recall)", "Macro_F1": "Balanced score (F1)",
                              "ROC_AUC": "Ranking quality (AUC)"})
    pl = pl.melt(id_vars="Option", value_vars=["Catch rate (recall)", "Balanced score (F1)", "Ranking quality (AUC)"],
                 var_name="Score", value_name="Value")
    left.markdown("**The four models compared** (best balancing option of each)")
    show(style(px.bar(pl, x="Option", y="Value", color="Score", barmode="group",
                      color_discrete_sequence=[ORANGE, GREEN, CYAN])
               .update_yaxes(range=[0, 1], tickformat=".0%", title=None).update_xaxes(title=None), 340), left)

    model_pick = right.selectbox("Model shown on the right and below", MODELS,
                                 index=MODELS.index(best_model) if best_model in MODELS else 0)
    pcol = model_pick.replace(" ", "_") + "_Predicted"
    if pcol not in pred.columns:
        right.warning("This model's predictions are not in the exported file.")
        return
    mat = pd.crosstab(pred["Actual_Severity"], pred[pcol]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0)
    m_pct = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
    m_pct.index = [SEV_LABEL[i] for i in m_pct.index]
    m_pct.columns = [SEV_LABEL[i] for i in m_pct.columns]
    show(style(px.imshow(m_pct, text_auto=".0%", color_continuous_scale=ACCENT_SCALE, zmin=0, zmax=1,
                         labels=dict(x="Model said", y="What really happened"))
               .update_coloraxes(showscale=False), 290), right)
    right.caption("Each row adds up to 100%. A strong diagonal means the model is right.")

    detail = class_table(pred, pcol).set_index("Severity")
    detail = detail.rename(columns={"Recall": "Caught (recall)", "Support": "Real cases"})
    html_table(detail, {"Precision": "{:.1%}", "Caught (recall)": "{:.1%}", "F1": "{:.1%}", "Real cases": "{:,.0f}"})
    st.caption("Precision = when the model says a level, how often it is right. Fatal is rare, so it is the hardest.")


def build_tab():
    fat_share = (acc["Severity"] == 1).mean()
    if best_method == "Class weights":
        how = "rare levels count more when the model learns, with no records added or removed"
    elif best_method == "No balancing":
        how = "no balancing; the decision rule does the work of favouring rare levels"
    else:
        how = f"{best_method} creates synthetic examples of the rare levels in the training data only"
    st.caption(f"Fatal collisions are only {fat_share:.1%} of the records, so a model can ignore them and still look accurate. "
               f"Four models were each tried with five ways of handling this, scored on training data only (out-of-fold), "
               f"and a decision rule was tuned. The final model uses {how}.")

    board = CT[CT["Model"].isin(MODELS)].copy()
    ranked = board.sort_values("Selection", ascending=False).reset_index(drop=True)
    rank = int(ranked.index[(ranked["Model"] == best_model) & (ranked["Method"] == best_method)][0]) + 1
    board = pd.concat([pick_row(board, n, BESTM[n]).to_frame().T for n in MODELS], ignore_index=True)
    board["Model"] = board["Model"] + " · " + board["Method"]
    board.loc[board["Model"].str.startswith(best_model + " · " + best_method), "Model"] += "  ★"
    board = board.set_index("Model")[["Accuracy", "Macro_recall", "Macro_F1", "MCC", "Selection"]].astype(float)
    board.columns = ["Accuracy", "Recall", "F1", "MCC", "Overall score"]
    st.markdown("**Scoreboard** (training data, best option of each model)")
    html_table(board, {"MCC": "{:.3f}", "*": "{:.1%}"}, highlight_max=True)
    st.caption(f"Overall score = average of recall and F1. ★ = the dashboard model, #{rank} of {len(ranked)} option "
               "combinations on this score; differences of about 0.002 are ties.")

    dr = SETTINGS.get("decision_rule", {})
    w = dr.get("weights_fatal_serious_slight") or [pcv["Wf"], pcv["Ws"], 1.0]
    st.markdown(f"**Decision rule:** the score for Fatal is multiplied by **{w[0]:.2f}** and Serious by **{w[1]:.2f}** "
                f"(Slight stays 1.00) before the level is chosen. Weights were tuned on training data to keep accuracy at "
                f"or above {dr.get('accuracy_floor', 0.75):.0%}.")

    if imp is not None and (imp["Model"] == best_model).any():
        top = imp[imp["Model"] == best_model].sort_values("Importance", ascending=False).head(8).iloc[::-1].copy()
        top["Feature"] = top["Feature"].map(fname)
        st.markdown("**What the model relies on most**")
        show(style(px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[CYAN])
                   .update_xaxes(tickformat=".0%", title=None).update_yaxes(title=None), 320))
        st.caption("This shows what the model uses, not what causes a severe collision.")


def model_page():
    with keyed("page_model"):
        hero("The model", "How well does the model work?",
             "How well the final model works on collisions it has never seen, and how it was built.")
        t1, t2 = st.tabs(["How accurate is it?", "How was it built?"])
        with t1:
            test_tab()
        with t2:
            build_tab()
        with st.expander("What do these words mean?"):
            st.markdown(
                "- **Severity**: the most serious injury recorded in the collision: Fatal, Serious or Slight.\n"
                "- **Recall (caught)**: of the real collisions at a level, how many the model spotted.\n"
                "- **Precision**: when the model says a level, how often it is right.\n"
                "- **F1**: one score balancing precision and recall, averaged over the three levels.\n"
                "- **AUC**: how well the model ranks riskier collisions above safer ones (0.5 = guessing, 1 = perfect).\n"
                "- **MCC**: one score for all three levels (0 = guessing, 1 = perfect).\n"
                "- **Out-of-fold**: the model is checked on data left out while it learned, so the test is fair.")


# ================================================================= navigation (4 pages only)
brand_bar()
PAGES = [
    st.Page(overview, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(explorer, title="Explore", icon="🔎", url_path="explore"),
    st.Page(predictor, title="Predict", icon="🔮", url_path="predict"),
    st.Page(model_page, title="Model", icon="🎯", url_path="model"),
]
try:
    nav = st.navigation(PAGES, position="top")
except TypeError:  # Streamlit 1.36 - 1.45: menu goes to the sidebar (hamburger button on phones)
    nav = st.navigation(PAGES)
nav.run()

st.caption("Data: DfT road safety data (STATS19), Great Britain, random sample. Severity = Fatal, Serious or Slight as recorded by police.")
data_settings()
