"""
AccidentIQ - Road Collision Severity Dashboard (Streamlit), STATS19 edition
4 pages: Dashboard, Predict, Policy, Model

FYP: collision-severity prediction to support road-safety policy and SDG 3.6 / SDG 11.2.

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
    STATS19_Balancing_Summary.csv             optional (Model page)
    STATS19_Feature_Importance.csv            optional (Model page)
    STATS19_Best_Model.joblib                 } needed by Predict
    STATS19_Streamlit_Model_Settings.json     }   (both re-exported by Cell D)
    STATS19_Model_<Name>.joblib               optional, one per model (notebook Cell F): lets the Predict page switch models

The dashboard follows the FINAL model chosen at the end of the notebook (Cell D). Nothing about the model is
hard-coded: name, balancing option, decision-rule weights and the list of predictors are read from the exported files.

THEME: there is ONE theme control - Streamlit's own  (top-right menu) > Settings > Theme.
The dashboard follows it automatically. Do NOT add a [theme] section to .streamlit/config.toml.
"""
import html
import inspect
import json
import math
import random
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
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ================================================================= setup
try:
    st.set_page_config(page_title="AccidentIQ - Collision Severity Prediction", page_icon=":material/traffic:",
                       layout="wide", initial_sidebar_state="auto")
except Exception:  # older Streamlit without material page icons
    st.set_page_config(page_title="AccidentIQ - Collision Severity Prediction", layout="wide",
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

# Road-marking amber is the brand colour; blue is the secondary chart colour. Mid-tones read on light AND dark.
ACCENT, GREEN, ORANGE, RED, GREY, BLUE = "#F2A900", "#22B07D", "#F59E0B", "#EF4444", "#8A94A6", "#4F6BED"
CYAN = "#38A3D8"
SEV_COLOR = {"Fatal": RED, "Serious": ORANGE, "Slight": GREEN}
METHOD_COLOR = {"No balancing": GREY, "Class weights": ORANGE, "SMOTE (simple)": CYAN, "SMOTENC": BLUE,
                "Borderline-SMOTE": GREEN}
NEUTRAL = "rgba(128,128,128,.18)"       # tracks / land / grid: a translucent grey works on any background
ACCENT_SCALE = [[0, "rgba(242,169,0,.08)"], [1, ACCENT]]                       # low = almost transparent
HEAT_SCALE = [[0, "rgba(245,158,11,.08)"], [0.55, ORANGE], [1, RED]]

MODEL_ORDER = ["Random Forest", "XGBoost", "LightGBM"]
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

# What a responder could do for each predicted level (decision support only, shown on the Predict page)
RESPONSE = {
    1: "Treat as a possible fatality: full emergency response (ambulance and rescue), alert traffic control and enforcement.",
    2: "Likely serious injury: priority ambulance dispatch and a trauma-capable hospital on standby.",
    3: "Likely slight injury: standard response; focus on clearing the scene and keeping traffic moving.",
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
# Visual language: road signage. Hazard-stripe bars, lane-marking dividers, condensed sign lettering, mono labels,
# square corners. Every colour is derived from the CURRENT text colour (currentColor) or is a translucent tint,
# so the same CSS looks right on Streamlit's light and dark themes.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --accent:#F2A900; --accent2:#38A3D8; --warn:#F59E0B;
  --card:rgba(128,128,128,.07); --line:rgba(128,128,128,.30); --tint:rgba(242,169,0,.15);
  --shadow:rgba(0,0,0,.12);
  --road:rgba(128,128,128,.32); --amber-ink:#D99A00;
  --disp:'Barlow Condensed','Arial Narrow','Helvetica Neue',Arial,sans-serif;
  --mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@supports (color: color-mix(in srgb, red 50%, blue)){
  :root{
    --card:color-mix(in srgb, currentColor 5%, transparent);
    --line:color-mix(in srgb, currentColor 18%, transparent);
    --tint:color-mix(in srgb, var(--accent) 16%, transparent);
    --road:color-mix(in srgb, currentColor 17%, transparent);
    --amber-ink:color-mix(in srgb, #F2A900 74%, currentColor);
  }
}
.stApp{background-image:radial-gradient(900px 420px at 100% -10%, rgba(242,169,0,.10), transparent 62%);
       background-attachment:fixed;}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stAppDeployButton,footer{display:none !important;}
.block-container{padding-top:5.2rem;padding-bottom:3rem;max-width:1440px;}
html{scroll-behavior:smooth;}
h1,h2,h3,h4{font-family:var(--disp);letter-spacing:.01em;}
.muted{opacity:.72;}

/* Hero: dark asphalt panel, hazard stripe on top, lane marking along the bottom */
.hero{position:relative;overflow:hidden;padding:36px 38px 30px;border-radius:6px;margin-bottom:22px;
      background:linear-gradient(120deg,rgba(128,128,128,.14),rgba(128,128,128,.05));
      border:1px solid rgba(242,169,0,.55);box-shadow:0 14px 36px var(--shadow);}
@supports (color: color-mix(in srgb, red 50%, blue)){
  .hero{background:linear-gradient(120deg,color-mix(in srgb,currentColor 10%,transparent),
                                     color-mix(in srgb,currentColor 3%,transparent));}
}
.hero::before{content:"";position:absolute;left:0;right:0;top:0;height:8px;
              background:repeating-linear-gradient(-45deg,#F2A900 0 12px,#0B1220 12px 24px);}
.hero .hero-title{font-family:var(--disp);font-size:clamp(2rem,3.6vw,3.2rem);text-transform:uppercase;
                  letter-spacing:.01em;line-height:1.02;font-weight:800;margin:16px 0 10px;padding:0;}
.hero p{font-size:1.02rem;margin:0;max-width:880px;line-height:1.6;opacity:.82;}
.tag{display:inline-block;font-family:var(--mono);font-size:.7rem;letter-spacing:.14em;font-weight:600;color:#111;
     text-transform:uppercase;background:var(--accent);padding:4px 10px;border-radius:2px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px;}
.hchip{font-family:var(--mono);font-size:.72rem;padding:5px 10px;border:1px solid rgba(242,169,0,.7);color:var(--amber-ink);
       border-radius:3px;}

/* Section headings: numbered road-sign plate + dashed lane line */
.sect{display:flex;align-items:center;gap:12px;margin:30px 0 4px;}
.sect .n{font-family:var(--mono);font-size:.78rem;font-weight:700;background:var(--accent);color:#111;
         padding:5px 8px;border-radius:2px;line-height:1;}
.sect h3{margin:0;padding:0;font-family:var(--disp);font-size:1.6rem;font-weight:700;text-transform:uppercase;
         letter-spacing:.02em;}
.sect::after{content:"";flex:1;height:2px;background:repeating-linear-gradient(90deg,var(--line) 0 10px,transparent 10px 18px);}

/* Panels and metric blocks (square, lane-marked on the left) */
[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stAlert"],.glass,[data-testid="stExpander"]{
  background:var(--card);border:1px solid var(--line);border-radius:4px;
  transition:border-color .2s ease,background .2s ease;}
[data-testid="stMetric"]{padding:16px 18px;border-left:4px solid var(--accent);}
[data-testid="stMetricLabel"] p{font-family:var(--mono);font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;opacity:.75;}
[data-testid="stMetricValue"]{font-family:var(--disp);font-size:2.3rem;font-weight:700;}
[data-testid="stPlotlyChart"]{padding:8px;}
[data-testid="stMetric"]:hover,.glass:hover{border-color:var(--accent);background:var(--tint);}
.glass{padding:18px 20px;height:100%;margin-bottom:1rem;border-left:4px solid var(--accent);}
.glass h4{margin:0 0 8px;font-family:var(--disp);font-size:1.15rem;text-transform:uppercase;letter-spacing:.03em;padding:0;}
.glass p{margin:0;font-size:.92rem;line-height:1.55;opacity:.9;}
.insight .lbl{font-family:var(--mono);font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;opacity:.7;font-weight:600;}
.insight .big{font-family:var(--disp);font-size:2.6rem;font-weight:800;line-height:1.1;margin:6px 0 8px;
              display:inline-block;border-bottom:4px solid var(--accent);}
.callout{padding:14px 18px;border-radius:4px;margin:8px 0 18px;font-size:.98rem;line-height:1.55;
         background:linear-gradient(90deg,rgba(34,176,125,.16),rgba(34,176,125,.04));border:1px solid rgba(34,176,125,.45);
         border-left:5px solid #22B07D;}
.callout.warn{background:linear-gradient(90deg,rgba(245,158,11,.18),rgba(245,158,11,.04));border-color:rgba(245,158,11,.5);
              border-left-color:#F59E0B;}
.brief{white-space:pre-wrap;font-family:var(--mono);font-size:.84rem;line-height:1.65;padding:18px 20px;
       border:1px dashed var(--line);border-radius:4px;background:var(--card);}

/* Tables */
.tbl-wrap{overflow-x:auto;border-radius:4px;background:var(--card);border:1px solid var(--line);margin-bottom:8px;}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;}
.tbl th,.tbl td{padding:11px 14px;text-align:right;white-space:nowrap;}
.tbl th:first-child,.tbl td:first-child{text-align:left;}
.tbl thead th{background:var(--tint);font-family:var(--mono);font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;}
.tbl tbody th{font-weight:600;}
.tbl tbody tr + tr th,.tbl tbody tr + tr td{border-top:1px solid var(--line);}
.tbl td.best{background:var(--tint);font-weight:700;box-shadow:inset 0 -2px 0 var(--accent);}
hr{border-color:var(--line);}
button:active{transform:scale(.98);}
[data-baseweb="select"] > div:hover{border-color:var(--accent) !important;}
button[data-baseweb="tab"] p{font-family:var(--mono);font-size:.8rem;letter-spacing:.05em;text-transform:uppercase;}
[data-baseweb="tab-highlight"]{background:var(--accent) !important;}

/* Loading (own class names so they do not clash with the collision scene) */
.loader{max-width:480px;margin:32px auto;padding:24px;border-radius:6px;text-align:center;background:var(--card);border:1px solid var(--line);}
.lroad{position:relative;height:36px;overflow:hidden;border-bottom:2px dashed var(--line);}
.lcar{position:absolute;bottom:2px;font-size:1.6rem;animation:drive 1.7s linear infinite;}
@keyframes drive{0%{left:-12%;}100%{left:104%;}}
.loader-title{margin-top:12px;font-weight:700;animation:pulse 1.6s ease-in-out infinite;}
.loader-sub{opacity:.65;font-size:.84rem;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
[data-testid="stProgress"] [role="progressbar"] > div{background:linear-gradient(90deg,#F2A900,#F59E0B) !important;}

/* Animated score bars */
.bars{display:flex;flex-direction:column;gap:16px;margin:10px 0 8px;}
.bar-top{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:.96rem;}
.bar-row .name{font-family:var(--disp);font-size:1.2rem;font-weight:700;text-transform:uppercase;letter-spacing:.03em;}
.bar-row .desc{opacity:.65;font-size:.82rem;margin-left:8px;}
.bar-row .val{font-family:var(--mono);font-weight:600;font-variant-numeric:tabular-nums;}
.track{position:relative;height:14px;border-radius:2px;background:var(--card);border:1px solid var(--line);margin-top:6px;}
.fill{height:100%;width:0;border-radius:1px;animation:grow 1s cubic-bezier(.2,.75,.25,1) forwards;animation-delay:var(--d,0s);}
@keyframes grow{from{width:0}to{width:var(--w)}}
.mark{position:absolute;top:-5px;bottom:-5px;width:3px;margin-left:-1px;border-radius:1px;background:currentColor;opacity:.55;}
.insight .big{animation:pop .65s cubic-bezier(.2,.9,.3,1.25) backwards;}
@keyframes pop{from{opacity:0;transform:scale(.7)}to{opacity:1;transform:none}}

/* Equal-height cards */
[data-testid="stHorizontalBlock"]{align-items:stretch !important;}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"]{height:100%;}
[data-testid="stElementContainer"]:has(.glass),
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]){flex:1 1 auto;}
[data-testid="stElementContainer"]:has(.glass){display:flex;flex-direction:column;}
[data-testid="stElementContainer"]:has(.glass) > *,
[data-testid="stElementContainer"]:has(.glass) > * > *,
[data-testid="stElementContainer"]:has(.glass) > * > * > *{flex:1 1 auto;display:flex;flex-direction:column;}
[data-testid="stMetric"]{height:100%;}

/* Top navigation bar */
[data-testid="stHeader"]{border-bottom:1px solid var(--line);box-shadow:0 2px 14px var(--shadow);}
[data-testid="stToolbar"]{padding:0 .5rem;}
[data-testid="stHeaderLogo"]{height:2rem;width:auto;}
[data-testid="stTopNavLinkContainer"]{gap:2px;}
[data-testid="stTopNavLink"]{
  background:transparent !important;border-radius:0 !important;font-family:var(--mono) !important;
  font-size:.76rem !important;font-weight:600 !important;letter-spacing:.07em;text-transform:uppercase;
  padding:.5rem .9rem !important;opacity:.7;transition:opacity .15s ease, background .15s ease !important;}
[data-testid="stTopNavLink"]:hover{opacity:1;background:var(--tint) !important;}
[data-testid="stTopNavLink"][aria-current="page"]{opacity:1;color:inherit !important;
  box-shadow:inset 0 -3px 0 var(--accent) !important;}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:var(--tint) !important;}

/* Overview: clickable collision scene. One 9 s loop = one collision; 27 s loop = Slight, Serious, Fatal. */
@property --nw{syntax:'<integer>';initial-value:0;inherits:false;}
@property --nt{syntax:'<integer>';initial-value:0;inherits:false;}
.cnt{animation:countup 1.8s cubic-bezier(.2,.8,.2,1) .25s backwards;counter-reset:cw var(--nw) ct var(--nt);}
.cnt::after{content:counter(cw);}
.cnt.dec::after{content:counter(cw) "." counter(ct) "%";}
.cnt{--nw:var(--tw,0);--nt:var(--tt,0);}
@keyframes countup{from{--nw:0;--nt:0;}to{--nw:var(--tw,0);--nt:var(--tt,0);}}

.scene{border-radius:6px;overflow:hidden;margin:6px 0 22px;border:1px solid rgba(242,169,0,.4);box-shadow:0 12px 34px var(--shadow);
       background:var(--card);cursor:grab;
       user-select:none;-webkit-user-select:none;}
.scene:active{cursor:grabbing;}
.scene:active *{animation-play-state:paused !important;}          /* hold the scene = freeze the frame */
.scene-head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;padding:18px 24px 0;}
.scene-head .big{font-family:var(--disp);font-size:2.4rem;font-weight:800;color:var(--amber-ink);line-height:1;}
.scene-head .txt{font-size:.95rem;opacity:.8;line-height:1.5;}
.hero .scene{margin:22px 0 0;border:1px solid var(--line);box-shadow:none;border-radius:4px;background:rgba(128,128,128,.05);}
.hero .scene-foot{padding:8px 12px;}
.scene-foot{padding:0 24px 14px;font-family:var(--mono);font-size:.72rem;opacity:.55;letter-spacing:.04em;}
.stage{position:relative;height:236px;overflow:hidden;
       background-image:radial-gradient(rgba(128,128,128,.30) 1px,transparent 1.2px);background-size:22px 22px;}
.layer{position:absolute;inset:0;animation:shake 9s linear infinite;}
.road{position:absolute;left:0;right:0;bottom:0;height:44px;background:var(--road);border-top:2px solid rgba(128,128,128,.55);}
.road::after{content:"";position:absolute;left:0;right:0;top:20px;height:3px;
             background:repeating-linear-gradient(90deg,rgba(242,169,0,.7) 0 26px,transparent 26px 50px);}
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
.badge{position:absolute;left:50%;bottom:134px;display:inline-flex;align-items:center;gap:8px;white-space:nowrap;
       padding:7px 14px;border-radius:3px;font-size:.88rem;font-weight:700;opacity:0;transform:translate(-50%,10px);
       background:rgba(15,23,42,.93);color:#F8FAFC;
       border:1px solid var(--bc);box-shadow:0 0 22px -4px var(--bc);
       animation:badge 27s infinite;animation-delay:var(--dl);}
.badge i{width:9px;height:9px;border-radius:50%;background:var(--bc);}
.badge span{font-weight:500;opacity:.75;}
@keyframes badge{0%,14%{opacity:0;transform:translate(-50%,10px) scale(.85);}16%{opacity:1;transform:translate(-50%,0) scale(1.06);}
                 17.5%{transform:translate(-50%,0) scale(1);}29%{opacity:1;transform:translate(-50%,0);}
                 31%,100%{opacity:0;transform:translate(-50%,-8px);}}
.sev-row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:16px 24px 12px;}
.sev{padding:12px 14px;border-radius:4px;border:1px solid rgba(148,163,184,.25);background:rgba(148,163,184,.06);
     animation:sevon 27s infinite;animation-delay:var(--dl);}
.sev.off{animation:none !important;}
.sev .top{display:flex;justify-content:space-between;align-items:baseline;gap:8px;}
.sev .nm{display:flex;align-items:center;gap:8px;font-family:var(--disp);font-weight:700;font-size:1.1rem;text-transform:uppercase;letter-spacing:.03em;}
.sev .nm i{width:10px;height:10px;border-radius:50%;background:var(--bc);}
.sev .pc{font-family:var(--disp);font-size:1.6rem;font-weight:800;font-variant-numeric:tabular-nums;}
.sev .ds{font-size:.8rem;opacity:.65;margin-top:2px;}
.sev .track{height:8px;background:rgba(148,163,184,.16);border-color:rgba(148,163,184,.25);margin-top:10px;}
@keyframes sevon{0%,13%{border-color:rgba(148,163,184,.25);background:rgba(148,163,184,.06);}
                 15%,29%{border-color:var(--bc);background:rgba(148,163,184,.14);}
                 31%,100%{border-color:rgba(148,163,184,.25);background:rgba(148,163,184,.06);}}
/* Single replay (clicked severity): everything plays once and stays out of the way afterwards */
.scene.once .veh,.scene.once .spark,.scene.once .burst,.scene.once .badge,.scene.once .sev,.scene.once .lamp,
.scene.once .layer,.scene.once .mc,.scene.once .amb{animation-iteration-count:1 !important;animation-fill-mode:forwards !important;}
.scene.once .layer{animation-fill-mode:none !important;}

/* Scene extras: trees, traffic light, motorcycle */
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
.mc .w{position:absolute;bottom:0;width:24px;height:24px;box-sizing:border-box;border-radius:50%;border:4px solid currentColor;background:#0F172A;}
.mc .w1{left:0;}.mc .w2{right:0;}
.mc .eng{position:absolute;left:24px;bottom:9px;width:26px;height:11px;border-radius:3px;background:#475569;}
.mc .tank{position:absolute;left:24px;bottom:20px;width:28px;height:13px;border-radius:9px 11px 3px 3px;background:#F59E0B;}
.mc .seat{position:absolute;left:8px;bottom:22px;width:22px;height:5px;border-radius:3px;background:#475569;}
.mc .fork{position:absolute;right:11px;bottom:11px;width:4px;height:28px;border-radius:2px;background:currentColor;
          transform:rotate(-22deg);transform-origin:50% 100%;}
.mc .rider{position:absolute;left:16px;bottom:27px;width:16px;height:21px;border-radius:7px;background:currentColor;
           transform:rotate(18deg);transform-origin:50% 100%;}
.mc .rider::before{content:"";position:absolute;left:4px;top:-12px;width:13px;height:13px;border-radius:50%;background:#EF4444;}
.mc .rider::after{content:"";position:absolute;left:11px;top:6px;width:22px;height:5px;border-radius:3px;background:currentColor;
                  transform:rotate(24deg);transform-origin:0 50%;}
.mc::after{content:"";position:absolute;right:3px;bottom:36px;width:6px;height:6px;border-radius:50%;background:#FDE68A;
           box-shadow:0 0 8px 2px rgba(253,230,138,.7);}
@keyframes moto{0%{translate:-120px 0;}100%{translate:100vw 0;}}
/* Ambulance: arrives after the collision, parks behind the wrecks with its siren flashing, then clears with the scene */
.veh.amb{width:124px;height:50px;margin-left:-262px;opacity:0;animation:ambA 9s infinite;filter:drop-shadow(0 1px 2px rgba(0,0,0,.28));}
.amb-box{position:absolute;left:0;bottom:8px;width:84px;height:34px;box-sizing:border-box;border-radius:5px 2px 2px 5px;
         background:#F8FAFC;border:1px solid rgba(100,116,139,.55);}
.amb-box::before{content:"";position:absolute;left:0;right:0;bottom:5px;height:4px;background:#DC2626;}
.amb-cab{position:absolute;right:0;bottom:8px;width:40px;height:26px;box-sizing:border-box;border-radius:2px 14px 4px 2px;
         background:#F1F5F9;border:1px solid rgba(100,116,139,.55);}
.amb-cab::after{content:"";position:absolute;right:5px;top:4px;width:18px;height:9px;border-radius:2px 8px 0 0;background:rgba(15,23,42,.65);}
.amb-cab::before{content:"";position:absolute;right:1px;bottom:7px;width:6px;height:6px;border-radius:2px;background:#FDE68A;
                 box-shadow:0 0 10px 2px rgba(253,230,138,.65);}
.amb-cross{position:absolute;left:35px;bottom:19px;width:14px;height:14px;}
.amb-cross::before{content:"";position:absolute;left:5px;top:0;width:4px;height:14px;border-radius:1px;background:#DC2626;}
.amb-cross::after{content:"";position:absolute;left:0;top:5px;width:14px;height:4px;border-radius:1px;background:#DC2626;}
.amb-sl{position:absolute;bottom:42px;width:12px;height:7px;border-radius:3px 3px 0 0;}
.amb-sl.r{left:32px;background:#EF4444;animation:sirR .5s steps(1) infinite;}
.amb-sl.b{left:46px;background:#3B82F6;animation:sirB .5s steps(1) infinite;}
.amb-wh{position:absolute;bottom:0;width:20px;height:20px;box-sizing:border-box;border-radius:50%;background:#0F172A;border:4px solid #64748B;}
.amb-wh.w1{left:12px;}.amb-wh.w2{right:14px;}
.amb-glow{position:absolute;left:-20px;right:-20px;bottom:-7px;height:12px;border-radius:50%;filter:blur(4px);
          animation:sirGlow .5s steps(1) infinite;}
@keyframes ambA{
  0%,51%{transform:translateX(-62vw);opacity:0;}
  52%{transform:translateX(-62vw);opacity:1;animation-timing-function:cubic-bezier(.2,.7,.3,1);}
  66%{transform:translateX(0);opacity:1;}
  90%{transform:translateX(0);opacity:1;}
  97%,100%{transform:translateX(0);opacity:0;}}
@keyframes sirR{0%{opacity:1;box-shadow:0 0 12px 4px rgba(239,68,68,.85);}50%{opacity:.2;box-shadow:none;}}
@keyframes sirB{0%{opacity:.2;box-shadow:none;}50%{opacity:1;box-shadow:0 0 12px 4px rgba(59,130,246,.85);}}
@keyframes sirGlow{0%{background:rgba(239,68,68,.55);}50%{background:rgba(59,130,246,.55);}}
@media(max-width:600px){.veh.amb{scale:.72;transform-origin:100% 100%;margin-left:-190px;}.veh.a,.veh.b{z-index:1;}}

/* Scene: sky, skyline, street lamps, pedestrians */
.sky{position:absolute;inset:0;overflow:hidden;pointer-events:none;}
.sun{position:absolute;right:6%;top:14px;width:46px;height:46px;border-radius:50%;
     background:radial-gradient(circle,rgba(253,230,138,.95) 0 36%,rgba(242,169,0,.32) 38% 60%,transparent 70%);
     animation:pulse 6s ease-in-out infinite;}
.cloud{position:absolute;left:var(--x,10%);height:14px;width:56px;border-radius:14px;background:rgba(128,128,128,.17);
       animation:drift var(--t,90s) linear infinite;animation-delay:var(--dl,0s);}
.cloud::before,.cloud::after{content:"";position:absolute;background:inherit;border-radius:50%;}
.cloud::before{width:26px;height:26px;left:9px;top:-13px;}
.cloud::after{width:19px;height:19px;left:30px;top:-8px;}
@keyframes drift{from{left:-100px;}to{left:100%;}}
.far{position:absolute;left:0;right:0;bottom:50px;height:150px;
     background:linear-gradient(180deg,rgba(128,128,128,.08),rgba(128,128,128,.22));
     clip-path:polygon(0 100%,0 62%,3% 62%,3% 48%,6% 48%,6% 70%,9% 70%,9% 40%,12% 40%,12% 56%,16% 56%,16% 34%,19% 34%,19% 60%,23% 60%,23% 50%,27% 50%,27% 72%,31% 72%,31% 44%,34% 44%,34% 28%,37% 28%,37% 58%,41% 58%,41% 66%,45% 66%,45% 38%,49% 38%,49% 54%,53% 54%,53% 30%,56% 30%,56% 62%,60% 62%,60% 46%,64% 46%,64% 70%,68% 70%,68% 36%,72% 36%,72% 56%,76% 56%,76% 42%,80% 42%,80% 64%,84% 64%,84% 32%,87% 32%,87% 58%,91% 58%,91% 48%,95% 48%,95% 68%,100% 68%,100% 100%);}
.pave{position:absolute;left:0;right:0;bottom:44px;height:7px;background:rgba(128,128,128,.24);border-top:1px solid rgba(128,128,128,.42);}
.bld{position:absolute;bottom:51px;left:var(--x);width:var(--w);height:var(--h);box-sizing:border-box;border-radius:3px 3px 0 0;
     background:linear-gradient(180deg,var(--bt,rgba(128,128,128,.30)),rgba(128,128,128,.13));
     border:1px solid rgba(128,128,128,.5);border-bottom:0;}
.bld .win{position:absolute;left:8px;right:8px;top:var(--pt);bottom:var(--pb);display:grid;
          grid-template-columns:repeat(var(--c),1fr);gap:4px;align-content:start;}
.bld .win i{display:block;height:8px;border-radius:1px;background:rgba(128,128,128,.26);}
.bld .win i.on{background:#FDE68A;box-shadow:0 0 5px rgba(253,230,138,.55);}
.bld .win i.tw{animation:twk var(--d,5s) ease-in-out infinite;animation-delay:var(--s,0s);}
@keyframes twk{0%,100%{opacity:1;}50%{opacity:.15;}}
.bld b{position:absolute;display:block;}
.bld .door{left:50%;bottom:0;width:14px;height:18px;margin-left:-7px;border-radius:2px 2px 0 0;background:rgba(15,23,42,.5);}
.bld .ant{left:50%;top:-24px;width:2px;height:24px;margin-left:-1px;background:rgba(128,128,128,.7);}
.bld .ant.tall{top:-34px;height:34px;}
.bld .ant::after{content:"";position:absolute;left:-2px;top:-5px;width:6px;height:6px;border-radius:50%;background:#EF4444;
                 box-shadow:0 0 8px 3px rgba(239,68,68,.7);animation:beacon 1.6s steps(1) infinite;}
@keyframes beacon{0%{opacity:1;}50%{opacity:.15;}}
.bld .hsign{left:50%;top:8px;width:22px;height:22px;margin-left:-11px;border-radius:3px;background:#F8FAFC;border:1px solid rgba(100,116,139,.55);}
.bld .hsign::before{content:"";position:absolute;left:8px;top:3px;width:4px;height:14px;background:#DC2626;border-radius:1px;}
.bld .hsign::after{content:"";position:absolute;left:3px;top:8px;width:14px;height:4px;background:#DC2626;border-radius:1px;}
.bld .awn{left:-3px;right:-3px;bottom:20px;height:9px;border-radius:0 0 4px 4px;
          background:repeating-linear-gradient(90deg,#EF4444 0 9px,#F8FAFC 9px 18px);}
.bld .sfront{left:8px;right:8px;bottom:0;height:20px;border-radius:2px 2px 0 0;background:rgba(253,230,138,.6);}
.bld .roof{left:-6px;right:-6px;top:-22px;height:22px;background:#C2410C;clip-path:polygon(50% 0,100% 100%,0 100%);}
.slp{position:absolute;bottom:50px;width:3px;height:52px;margin-left:-1px;background:#64748B;border-radius:1px;}
.slp::before{content:"";position:absolute;left:-9px;top:-3px;width:14px;height:5px;border-radius:3px;background:#FDE68A;
             box-shadow:0 0 8px 2px rgba(253,230,138,.7);}
.slp::after{content:"";position:absolute;left:-22px;top:-17px;width:40px;height:40px;border-radius:50%;
            background:radial-gradient(circle,rgba(253,230,138,.5),transparent 70%);animation:pulse 4s ease-in-out infinite;}
/* Pedestrians walk on the pavement behind the road; one waits at the traffic light and reacts to the crash */
.ped{position:absolute;bottom:47px;left:var(--x,0%);width:21px;height:38px;
     animation:strollR var(--dur,36s) linear infinite;animation-delay:var(--dl,0s);}
.ped.rev{animation-name:strollL;}
.ped.kid{scale:.72;transform-origin:50% 100%;}
.ped.stand{animation:none;}
@keyframes strollR{from{left:-5%;}to{left:105%;}}
@keyframes strollL{from{left:105%;}to{left:-5%;}}
.pv{position:absolute;inset:0;}
.ped.rev .pv{transform:scaleX(-1);}
.pf{position:absolute;inset:0;animation:bob calc(var(--st,.8s) / 2) ease-in-out infinite alternate;}
.pf i{position:absolute;display:block;}
.pf .hd{left:6px;top:0;width:9px;height:9px;border-radius:50%;background:#F1C27D;}
.pf .hd::before{content:"";position:absolute;left:-1px;top:-1px;width:11px;height:5px;border-radius:6px 6px 1px 1px;background:var(--hr,#1F2937);}
.pf .bd{left:4px;top:9px;width:13px;height:16px;border-radius:5px 5px 3px 3px;background:var(--c);}
.pf .lg{top:24px;width:5px;height:14px;border-radius:2px 2px 1px 1px;background:#475569;transform-origin:50% 0;
        animation:swing var(--st,.8s) ease-in-out infinite alternate;}
.pf .lg::after{content:"";position:absolute;left:0;bottom:-1px;width:8px;height:3px;border-radius:2px;background:#0F172A;}
.pf .l1{left:4px;}
.pf .l2{left:11px;animation-direction:alternate-reverse;}
.pf .arm{top:10px;left:8px;width:4px;height:12px;border-radius:2px;background:var(--c);filter:brightness(.8);transform-origin:50% 0;
         animation:swing var(--st,.8s) ease-in-out infinite alternate-reverse;}
.pf .a2{animation-direction:alternate;}
.pf .bag{left:14px;top:19px;width:7px;height:9px;border-radius:2px;background:#F2A900;}
.pf .phone{left:13px;top:15px;width:4px;height:7px;border-radius:1px;background:#0F172A;}
.ped.stand .lg,.ped.stand .arm{animation:none;}
.ped.stand .pf{animation-duration:2.4s;}
.ped .alert{position:absolute;left:3px;top:-18px;width:15px;height:15px;border-radius:50%;background:#EF4444;color:#fff;
            font:700 11px/15px var(--mono);text-align:center;opacity:0;animation:react 9s infinite;}
@keyframes react{0%,41%{opacity:0;transform:translateY(4px) scale(.6);}43%{opacity:1;transform:none;}70%{opacity:1;}74%,100%{opacity:0;}}
@keyframes swing{from{transform:rotate(-28deg);}to{transform:rotate(28deg);}}
@keyframes bob{from{transform:translateY(0);}to{transform:translateY(-1.5px);}}
@media(max-width:760px){.bld.hm{display:none;}}
@media(max-width:520px){.bld.hs{display:none;}}

/* "How to read" and "What it says" notes under every chart */
.howto,.takeaway{display:flex;gap:12px;align-items:baseline;padding:9px 14px;margin:6px 0 0;font-size:.9rem;line-height:1.5;
                 border-radius:4px;border:1px solid var(--line);background:var(--card);}
.howto b,.takeaway b{font-family:var(--mono);font-size:.66rem;letter-spacing:.1em;text-transform:uppercase;white-space:nowrap;
                     padding:2px 7px;border-radius:2px;background:var(--line);font-weight:600;}
.takeaway{border-left:4px solid var(--accent);background:var(--tint);}
.takeaway b{background:var(--accent);color:#111;}
.howto span b,.takeaway span b{font-family:inherit;font-size:inherit;letter-spacing:0;text-transform:none;white-space:normal;
                               padding:0;background:none;color:inherit;font-weight:700;}
@media(max-width:760px){.howto,.takeaway{flex-direction:column;gap:6px;}}

/* Predict page: best-model card */
.bestm{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:16px 20px;border-radius:4px;
       margin:0 0 12px;background:linear-gradient(90deg,var(--tint),transparent);border:1px solid var(--line);border-left:5px solid var(--accent);}
.bestm .who{display:flex;align-items:center;gap:14px;}
.bestm .star{width:42px;height:42px;border-radius:4px;display:inline-flex;align-items:center;justify-content:center;font-size:1.3rem;
             color:#111;background:var(--accent);}
.bestm .nm{font-family:var(--disp);font-size:1.6rem;font-weight:800;line-height:1.1;text-transform:uppercase;letter-spacing:.02em;}
.bestm .sub{font-size:.84rem;opacity:.72;margin-top:2px;}
.bestm .stats{display:flex;gap:26px;flex-wrap:wrap;}
.bestm .st b{display:block;font-family:var(--disp);font-size:1.7rem;font-weight:800;font-variant-numeric:tabular-nums;line-height:1.1;}
.bestm .st span{font-family:var(--mono);font-size:.68rem;letter-spacing:.06em;text-transform:uppercase;opacity:.7;}

/* Predict page: panel title, verdict card */
.pn-title{font-family:var(--mono);font-size:.74rem;letter-spacing:.12em;text-transform:uppercase;font-weight:600;
          margin:2px 0 8px;display:flex;align-items:center;gap:8px;}
.pn-title::before{content:"";width:10px;height:10px;border-radius:2px;background:var(--accent);}
.verdict{display:grid;grid-template-columns:1.15fr 1fr;border:1px solid var(--line);border-left:6px solid var(--vc);
         border-radius:4px;background:var(--card);margin:0 0 14px;overflow:hidden;}
.verdict > div{padding:16px 20px;display:flex;flex-direction:column;gap:3px;}
.verdict > div + div{border-left:2px dashed var(--line);}
.v-lbl{font-family:var(--mono);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;opacity:.7;font-weight:600;}
.v-big{font-family:var(--disp);font-size:3rem;font-weight:800;line-height:1;text-transform:uppercase;color:var(--vc);}
.v-num{font-family:var(--disp);font-size:3rem;font-weight:800;line-height:1;color:var(--lc);}
.v-sub{font-size:.88rem;opacity:.78;}
.bestm.alt{border-left-color:var(--line);background:var(--card);}
.bestm.alt .star{background:var(--line);color:inherit;}
.bestm .nm small{font-family:var(--mono);font-size:.62rem;letter-spacing:.1em;font-weight:600;margin-left:8px;padding:2px 6px;
                 border-radius:2px;vertical-align:middle;background:var(--accent);color:#111;}
.bestm.alt .nm small{background:var(--line);color:inherit;}

/* Page-in animation (each page has its own keyframe name so it replays when you switch pages) */
__ANIM__

@media(max-width:760px){
 .verdict{grid-template-columns:1fr;}
 .verdict > div + div{border-left:none;border-top:2px dashed var(--line);}
 .block-container{padding-left:1rem;padding-right:1rem;padding-top:4.6rem;}
 .hero{padding:24px 20px 36px;}
 .hero .hero-title{font-size:1.9rem;}
 .hero p{font-size:.94rem;}
 .sev-row{grid-template-columns:1fr;padding:14px 16px 12px;}
 .scene-head{padding:16px 16px 0;}
 .scene-foot{padding:0 16px 14px;}
 .scene-head .big{font-size:1.9rem;}
 .badge{bottom:128px;font-size:.8rem;}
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
    for key, kf in (("overview", "riseA"), ("explore", "riseB"), ("model", "riseC"), ("predict", "riseE"),
                    ("policy", "riseF")):
        out.append(f"@keyframes {kf}{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:none}}}}")
        out.append(f".st-key-page_{key}>*{{animation:{kf} .6s cubic-bezier(.2,.75,.25,1) backwards}}")
        for i in range(2, 21):
            out.append(f".st-key-page_{key}>*:nth-child({i}){{animation-delay:{min((i - 1) * 60, 800)}ms}}")
    return "".join(out)


st.markdown(CSS.replace("__ANIM__", page_anim_css()), unsafe_allow_html=True)

LOADER_SECONDS = 1.6      # how long the first-load animation plays at least (set to 0 to skip the pause)


def loader_html(title, sub=""):
    return ('<div class="loader"><div class="lroad"><span class="lcar">🚗</span></div>'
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


def hero(tag, title, sub, chips=None, extra=""):
    """Page header (same on every page): amber tag, big sign-style title, one-line explanation, optional chips."""
    ch = "".join(f'<span class="hchip">{html.escape(c)}</span>' for c in (chips or []))
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><div class="hero-title">{title}</div><p>{sub}</p>'
                + (f'<div class="chips">{ch}</div>' if ch else "") + extra + "</div>", unsafe_allow_html=True)


# ---- scene dressing: sky, skyline, street lamps, pedestrians (pure HTML + CSS, no images)
_T_BLUE, _T_CYAN, _T_AMB = "rgba(79,107,237,.30)", "rgba(56,163,216,.28)", "rgba(242,169,0,.26)"
_T_GREEN, _T_RED, _T_GREY = "rgba(34,176,125,.24)", "rgba(239,68,68,.22)", "rgba(128,128,128,.30)"


def _windows(cols, rows, seed):
    """Lit / unlit / flickering windows, random but the same on every run."""
    rnd = random.Random(seed)
    out = []
    for _ in range(cols * rows):
        r = rnd.random()
        if r < .16:
            out.append(f'<i class="on tw" style="--s:{rnd.uniform(0, 6):.1f}s;--d:{rnd.uniform(3, 7):.1f}s"></i>')
        elif r < .58:
            out.append('<i class="on"></i>')
        else:
            out.append("<i></i>")
    return "".join(out)


def building(x, w, h, tint, kind="", seed=1, hide=""):
    pad_t = 36 if kind == "hospital" else 10
    pad_b = 34 if kind == "shop" else 24
    cols = max(2, (w - 16 + 4) // 11)
    rows = max(1, (h - pad_t - pad_b + 4) // 12)
    extra = {"tower": '<b class="ant"></b>', "sky": '<b class="ant tall"></b>', "hospital": '<b class="hsign"></b>',
             "shop": '<b class="awn"></b><b class="sfront"></b>', "house": '<b class="roof"></b>'}.get(kind, "")
    door = "" if kind == "shop" else '<b class="door"></b>'
    return (f'<div class="bld {hide}" style="--x:{x}%;--w:{w}px;--h:{h}px;--bt:{tint};--pt:{pad_t}px;--pb:{pad_b}px;--c:{cols}">'
            f'{extra}<div class="win">{_windows(cols, rows, seed)}</div>{door}</div>')


# x %, width, height, tint, kind, hide-on-small-screens class. Low buildings in the middle keep the severity badge clear.
_SKYLINE = [(0.8, 58, 98, _T_BLUE, "", 1, "hm"), (9, 46, 134, _T_CYAN, "tower", 2, ""), (16.5, 74, 66, _T_AMB, "shop", 3, "hs"),
            (28.5, 90, 110, _T_GREY, "hospital", 4, ""), (41, 60, 74, _T_GREEN, "", 5, "hm"),
            (49.5, 66, 52, _T_RED, "house", 6, "hs"), (58, 56, 76, _T_AMB, "", 7, "hm"),
            (65, 52, 138, _T_BLUE, "sky", 8, ""), (74.5, 64, 104, _T_CYAN, "tower", 9, "hm"),
            (84, 56, 92, _T_AMB, "", 10, ""), (92.5, 48, 68, _T_GREY, "shop", 11, "hm")]
SKY = ('<div class="sky"><i class="sun"></i>'
       '<i class="cloud" style="top:20px;--x:12%;--t:90s;--dl:-20s"></i>'
       '<i class="cloud" style="top:52px;--x:46%;--t:120s;--dl:-70s"></i>'
       '<i class="cloud" style="top:30px;--x:78%;--t:100s;--dl:-45s"></i><div class="far"></div></div>'
       '<div class="pave"></div>')
SKYLINE = "".join(building(*b[:6], hide=b[6]) for b in _SKYLINE)
LAMPS = "".join(f'<i class="slp" style="left:{x}%"></i>' for x in (14, 37, 60, 88))


def ped_html(color, dur, dl, kind="", rev=False, st_="0.8s", hair="#1F2937", x=0):
    """One pedestrian: head, body, swinging arms and legs. kind: bag, kid, stand (waits at the lights and reacts)."""
    cls = "ped" + (" rev" if rev else "") + (f" {kind}" if kind else "")
    extra = ('<i class="bag"></i>' if "bag" in kind else "") + ('<i class="phone"></i>' if "stand" in kind else "")
    alert = '<i class="alert">!</i>' if "stand" in kind else ""
    return (f'<div class="{cls}" style="--c:{color};--dur:{dur}s;--dl:{dl}s;--x:{x}%;--st:{st_};--hr:{hair}">{alert}'
            f'<div class="pv"><div class="pf"><i class="hd"></i><i class="arm a1"></i><i class="bd"></i>'
            f'<i class="lg l1"></i><i class="lg l2"></i><i class="arm a2"></i>{extra}</div></div></div>')


PEDS = "".join([
    ped_html("#14B8A6", 36, -4, "bag", x=20),                        # walker with a bag
    ped_html("#EC4899", 40, -22, x=45),                              # parent ...
    ped_html("#FACC15", 40, -21.3, "kid", st_="0.55s", hair="#7C2D12", x=43),  # ... and child
    ped_html("#F97316", 16, -9, rev=True, st_="0.45s", x=70),        # jogger
    ped_html("#8B5CF6", 44, -30, rev=True, hair="#78350F", x=88),    # walker going the other way
    ped_html("#3B82F6", 0, 0, "stand", x=67),                        # waits at the traffic light
])

SCENERY = (
    '<div class="scenery">' + LAMPS + '<div class="tree big"><div class="trunk"></div><div class="crown"></div></div>'
    '<div class="tree sm"><div class="trunk"></div><div class="crown"></div></div>'
    '<div class="tlight"><div class="pole"></div><div class="box"><i class="lamp r"></i><i class="lamp y"></i>'
    '<i class="lamp g"></i></div></div></div>')
MOTORCYCLE = ('<div class="mc"><div class="w w1"></div><div class="w w2"></div><div class="eng"></div><div class="fork"></div>'
              '<div class="tank"></div><div class="seat"></div><div class="rider"></div></div>')


def scene_html():
    """Collision animation for inside the hero card. Loops Slight, Serious, Fatal; only the severity name is shown."""
    sevs = [dict(label=SEV_LABEL[c], color=SEV_COLOR[SEV_LABEL[c]], delay=f"{k * 9}s") for k, c in enumerate([3, 2, 1])]
    badges = "".join(
        f'<div class="badge{" first" if k == 0 else ""}" style="--bc:{x["color"]};--dl:{x["delay"]}"><i></i>{x["label"]}</div>'
        for k, x in enumerate(sevs))
    bursts = "".join(f'<div class="burst" style="--bc:{x["color"]};--dl:{x["delay"]}"></div>' for x in sevs)
    sparks = "".join(f'<i class="spark" style="--dx:{dx}px;--dy:{dy}px"></i>'
                     for dx, dy in [(-70, -50), (-46, -78), (-14, -92), (18, -88), (50, -74), (76, -46), (-88, -18), (90, -14)])
    return (
        '<div class="scene"><div class="stage">' + SKY + SKYLINE + SCENERY + PEDS + f'<div class="layer">{sparks}'
        '<div class="veh a" style="--c:#F2A900"><div class="car"><div class="cab"></div><div class="body"></div>'
        '<div class="wh w1"></div><div class="wh w2"></div></div></div>'
        '<div class="veh b" style="--c:#6366F1"><div class="car flip"><div class="cab"></div><div class="body"></div>'
        '<div class="wh w1"></div><div class="wh w2"></div></div></div>'
        '<div class="veh amb"><i class="amb-glow"></i><div class="amb-box"></div><i class="amb-cross"></i>'
        '<i class="amb-sl r"></i><i class="amb-sl b"></i><div class="amb-cab"></div>'
        '<div class="amb-wh w1"></div><div class="amb-wh w2"></div></div></div>'
        f'{bursts}{badges}<div class="road"></div>{MOTORCYCLE}</div>'
        '<div class="scene-foot">WATCH: TWO VEHICLES COLLIDE, AN AMBULANCE ARRIVES AND THE BADGE SHOWS HOW SEVERE IT WAS. CLICK AND HOLD TO FREEZE THE FRAME.</div></div>')


def section(title, sub=None, n=None):
    tag = f'<span class="n">{n}</span>' if n else '<span class="n">■</span>'
    st.markdown(f'<div class="sect">{tag}<h3>{html.escape(title)}</h3></div>', unsafe_allow_html=True)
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


def pick_one(label, options, key, default):
    """Clickable single choice: segmented control on new Streamlit, radio buttons on older versions."""
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, default=default, key=key, label_visibility="collapsed")
        return v or default
    return st.radio(label, options, index=options.index(default), horizontal=True, key=key,
                    label_visibility="collapsed")


def logo_svg(light):
    """Badge logo. Light variant on a light theme, dark variant otherwise. textLength fixes the wordmark width, so it
    cannot overlap when the browser falls back to another font inside an <img>."""
    plate, ink = ("#FFFFFF", "#111827") if light else ("#0B1220", "#F1F5F9")
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='200' height='40' viewBox='0 0 200 40'>"
        f"<rect x='1' y='1' width='198' height='38' rx='8' fill='{plate}' stroke='#F2A900' stroke-width='1.5'/>"
        "<g transform='translate(24 20)'>"
        "<rect x='-12' y='-12' width='24' height='24' rx='4' transform='rotate(45)' fill='#F2A900'/>"
        "<rect x='-1.6' y='-7' width='3.2' height='8' rx='1.2' fill='#0B1220'/>"
        "<circle cx='0' cy='5.2' r='1.9' fill='#0B1220'/></g>"
        "<text x='46' y='27' font-family='Arial Narrow,Arial,Helvetica,sans-serif' font-size='20' font-weight='800' "
        f"fill='{ink}' textLength='100' lengthAdjust='spacingAndGlyphs'>ACCIDENT</text>"
        "<rect x='152' y='9' width='38' height='22' rx='4' fill='#F2A900'/>"
        "<text x='171' y='26' text-anchor='middle' font-family='Arial Narrow,Arial,Helvetica,sans-serif' font-size='19' "
        "font-weight='800' fill='#0B1220' textLength='24' lengthAdjust='spacingAndGlyphs'>IQ</text></svg>")


def theme_is_light():
    try:                                     # Streamlit >= 1.46; reruns when the user switches theme
        return st.context.theme.type == "light"
    except Exception:
        return False


def brand_bar():
    """Put the brand (logo + name) into the top navigation bar itself instead of a second bar in the page."""
    from urllib.parse import quote
    uri = "data:image/svg+xml;utf8," + quote(logo_svg(theme_is_light()))
    try:
        st.logo(uri, icon_image=uri, size="large", link=None)
    except Exception:  # very old Streamlit: no st.logo -> skip, the page still works
        pass


def data_settings():
    with st.expander("Data settings"):
        st.text_input("Folder with the CSV files exported from the notebook", key="folder")


# ================================================================= data
FILE_ACC = "STATS19_Streamlit_Cleaned_150K.csv"
FILE_PRED = "STATS19_Streamlit_Test_Predictions.csv"
FILE_RES = "STATS19_v6_All_Results.csv"
FILE_BAL = "STATS19_Balancing_Summary.csv"
FILE_IMP = "STATS19_Feature_Importance.csv"
FILE_CI = "STATS19_Final_Bootstrap_CI.csv"            # optional extras exported by the notebook (Cell D / section 14)
FILE_PC = "STATS19_Final_Per_Class.csv"
FILE_FLOOR = "STATS19_Final_Model_Floors.csv"
FILE_GAP = "STATS19_CV_vs_Test_Gap.csv"
FILE_FS = "STATS19_Feature_Selection.csv"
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
OPTIONAL = [("bal", FILE_BAL), ("imp", FILE_IMP), ("ci", FILE_CI), ("pc", FILE_PC), ("floor", FILE_FLOOR),
            ("gap", FILE_GAP), ("fs", FILE_FS)]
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

# ---- model scores: 3 models x 5 balancing options x (cross-validation, test) x (default, tuned decision rule)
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
GROUP_TAB = {"Where": "Where", "The road": "Road", "Conditions": "Weather", "Who is involved": "Involved",
             "Other details": "Other"}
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
    groups = [(t, [f for f in fs if f in todo]) for t, fs in GROUPS]
    groups.append(("Other details", [f for f in todo if all(f not in fs for _, fs in GROUPS)]))
    shown = [(t_, fs) for t_, fs in groups if fs]
    if not shown:
        return vals
    tab_boxes = st.tabs([GROUP_TAB.get(t_, t_) for t_, _ in shown])
    for tab_box, (title, feats) in zip(tab_boxes, shown):
        with tab_box:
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


# ================================================================= pages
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
                  color_continuous_scale=[[0, "rgba(242,169,0,0)"], [0.4, ACCENT], [0.75, ORANGE], [1, RED]])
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
    how = ("Each dot is one collision. <b>Red</b> = Fatal, <b>orange</b> = Serious, <b>green</b> = Slight. Zoom with the mouse "
           "wheel and hover a dot to see its level." if mode == "Points" else
           "The warmer the colour (amber to red), the more collisions happened in that spot. Bright patches are usually "
           "cities and busy roads. Zoom with the mouse wheel.")
    take = None
    if "police_force_label" in d.columns:
        vc = d["police_force_label"].value_counts()
        vc = vc[vc.index != "Unknown"]
        if len(vc) >= 2:
            tops = ", ".join(f"<b>{html.escape(str(k))}</b> ({v / len(d):.0%})" for k, v in vc.head(3).items())
            take = f"The police force areas with the most collisions in this view are {tops}."
    howto(how, take)


SEV_CODE = {v: k for k, v in SEV_LABEL.items()}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Bar chart dimensions named in Chapter 3 (road type, light conditions, speed limit) plus weather
BAR_DIMS = {"Road type": "road_type_label", "Light conditions": "light_conditions_label",
            "Speed limit": "speed_limit", "Weather": "weather_conditions_label"}


def howto(text, takeaway=None, box=st):
    """Two short notes under a chart: how to read it (plain words) and what it says for the current filters."""
    out = f'<div class="howto"><b>How to read</b><span>{text}</span></div>'
    if takeaway:
        out += f'<div class="takeaway"><b>What it says</b><span>{takeaway}</span></div>'
    box.markdown(out, unsafe_allow_html=True)


def pie_takeaway(df):
    cnt = df["Severity Label"].value_counts()
    sh = {k: cnt.get(k, 0) / len(df) for k in SEV_ORDER}
    s = (f"Out of every 100 collisions here, about <b>{sh['Slight'] * 100:.0f}</b> are Slight, "
         f"<b>{sh['Serious'] * 100:.0f}</b> are Serious and <b>{sh['Fatal'] * 100:.1f}</b> are Fatal.")
    if sh["Fatal"] > 0:
        s += f" Roughly 1 in <b>{round(1 / sh['Fatal']):,}</b> collisions is Fatal."
    return s


def severity_pie(df, height=320):
    """Pie chart: proportion of each severity class. The legend says what each level means."""
    cnt = df["Severity Label"].value_counts().reindex(SEV_ORDER).fillna(0)
    names = [f"{k} ({SEV_PLAIN[SEV_CODE[k]]}) {v / max(cnt.sum(), 1):.1%}" for k, v in cnt.items()]
    fig = px.pie(names=names, values=cnt.values, hole=0.55, color=names,
                 color_discrete_map={n: SEV_COLOR[k] for n, k in zip(names, cnt.index)})
    fig.update_traces(textinfo="none", sort=False, direction="clockwise",
                      hovertemplate="%{label}<br>%{value:,.0f} collisions<extra></extra>")
    fig.add_annotation(text=f"<b>{int(cnt.sum()):,}</b><br>collisions", showarrow=False, font=dict(size=14))
    fig = style(fig, height)
    fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5, xanchor="left", title=None),
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def category_table(df, label, min_n=100):
    """Fatal share, Serious share, number of collisions and their sum for every group of one condition."""
    col = BAR_DIMS[label]
    d = df[[col, "Severity"]].dropna().copy()
    if col == "speed_limit":
        d = d[d[col] > 0]
        d["Group"] = d[col].astype(int).astype(str) + " mph"
    else:
        d["Group"] = d[col].astype(str)
        d = d[d["Group"] != "Unknown"]
    d["Fatal"] = (d["Severity"] == 1).astype(float)
    d["Serious"] = (d["Severity"] == 2).astype(float)
    tab = d.groupby("Group").agg(Fatal=("Fatal", "mean"), Serious=("Serious", "mean"), n=("Fatal", "size"))
    tab = tab[tab["n"] >= min_n]
    if tab.empty:
        return None
    tab["tot"] = tab["Fatal"] + tab["Serious"]
    if col == "speed_limit":                                   # 20 mph at the top, in natural order
        return tab.loc[sorted(tab.index, key=lambda x: int(x.split()[0]))]
    return tab.sort_values("tot", ascending=False)             # highest-risk group at the top


def severity_by_category(df, label, min_n=100, height=None, avg=None):
    """Bar chart: Serious and Fatal share of collisions in each category (Slight is the remainder).
    Returns (figure, table), or (None, None) when no group is big enough. Each bar ends with its total %,
    and a dashed line marks the average so 'riskier than usual' can be seen at a glance."""
    tab = category_table(df, label, min_n)
    if tab is None:
        return None, None
    long = tab.reset_index().melt(id_vars=["Group", "n"], value_vars=["Serious", "Fatal"],
                                  var_name="Severity", value_name="Share")
    fig = px.bar(long, x="Share", y="Group", color="Severity", orientation="h", barmode="stack",
                 color_discrete_map={"Fatal": RED, "Serious": ORANGE}, custom_data=["n"],
                 category_orders={"Group": list(tab.index), "Severity": ["Serious", "Fatal"]}, labels={"Group": ""})
    fig.update_traces(hovertemplate="%{y}<br>%{fullData.name}: %{x:.1%}<br>%{customdata[0]:,} collisions<extra></extra>")
    fig.add_trace(go.Scatter(x=tab["tot"], y=list(tab.index), mode="text", text=[f"{v:.0%}" for v in tab["tot"]],
                             textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False))
    top = float(tab["tot"].max())
    if avg is not None:
        top = max(top, avg)
        fig.add_vline(x=avg, line_dash="dash", line_color=GREY)
        fig.add_annotation(x=avg, y=1, yref="paper", text=f"Average {avg:.0%}", showarrow=False, xanchor="left",
                           yanchor="bottom", xshift=4, font=dict(size=11))
    fig.update_xaxes(tickformat=".0%", title=None, range=[0, top * 1.18])
    fig = style(fig, height or max(300, 110 + 34 * len(tab)))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom", title=None),
                      margin=dict(l=14, r=14, t=40, b=14))
    return fig, tab


def bar_takeaway(tab, label):
    if tab is None or len(tab) < 2:
        return None
    top, low, fat = tab["tot"].idxmax(), tab["tot"].idxmin(), tab["Fatal"].idxmax()
    s = (f"<b>{html.escape(str(top))}</b> is the riskiest {label.lower()} here: <b>{tab.loc[top, 'tot']:.0%}</b> of its "
         f"collisions were Serious or Fatal. The lowest is <b>{html.escape(str(low))}</b> ({tab.loc[low, 'tot']:.0%}).")
    if fat != top:
        s += f" For Fatal collisions alone the highest share is <b>{html.escape(str(fat))}</b> ({tab.loc[fat, 'Fatal']:.1%})."
    return s


def _period_label(by, v):
    v = int(v)
    if by == "Month":
        return MONTHS[v - 1]
    if by == "Hour":
        return f"{v:02d}:00-{v:02d}:59"
    return str(v)


def _peak(fig, x, y, text, row=None):
    kw = dict(row=row, col=1) if row else {}
    fig.add_annotation(x=x, y=y, text=text, showarrow=True, arrowhead=2, ax=0, ay=-30, font=dict(size=12), **kw)


def _rush_bands(fig, rows):
    for x0, x1, name in ((6.5, 9.5, "Morning rush"), (15.5, 19.5, "Evening rush")):
        for r in range(1, rows + 1):
            kw = dict(row=r, col=1) if rows > 1 else {}
            if r == 1:
                kw.update(annotation_text=name, annotation_position="bottom left", annotation_font_size=11)
            fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(242,169,0,.13)", line_width=0, layer="below", **kw)


def trend_chart(df, by, measure, height=330):
    """Line chart: collisions, or the Serious share (top) and Fatal share (bottom), by year, month or hour.
    Serious and Fatal get their own panel and scale, because Fatal is so rare it would look flat on one scale.
    The peak is marked, and for hours the rush-hour periods are shaded."""
    d = df.dropna(subset=[by])
    g = d.groupby(by)["Severity"]
    if measure == "Collisions":
        t = g.size().rename("Collisions").reset_index()
        fig = px.line(t, x=by, y="Collisions", markers=True, color_discrete_sequence=[CYAN])
        pk = t.loc[t["Collisions"].idxmax()]
        fig.update_yaxes(title=None, range=[0, float(pk["Collisions"]) * 1.3])
        _peak(fig, pk[by], pk["Collisions"], f"Busiest: {_period_label(by, pk[by])}")
        rows = 1
    else:
        t = pd.DataFrame({"n": g.size(), "Fatal": g.apply(lambda s: (s == 1).mean()),
                          "Serious": g.apply(lambda s: (s == 2).mean())}).reset_index()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
                            subplot_titles=("Serious share of collisions", "Fatal share of collisions"))
        ok = t[t["n"] >= 30]
        for r, name in ((1, "Serious"), (2, "Fatal")):
            fig.add_trace(go.Scatter(x=t[by], y=t[name], mode="lines+markers", name=name, showlegend=False,
                                     line=dict(color=SEV_COLOR[name]), marker=dict(color=SEV_COLOR[name]),
                                     customdata=t[["n"]].values,
                                     hovertemplate=f"%{{x}}<br>{name}: %{{y:.1%}}<br>%{{customdata[0]:,}} collisions<extra></extra>"),
                          row=r, col=1)
            ymax = float(t[name].max()) or 0.01
            fig.update_yaxes(tickformat=".0%", range=[0, ymax * 1.35], row=r, col=1)
            if len(ok):
                pk = ok.loc[ok[name].idxmax()]
                _peak(fig, pk[by], pk[name], f"Highest: {_period_label(by, pk[by])}", row=r)
        rows = 2
        height = max(height, 440)
    if by == "Month":
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS, title=None)
    elif by == "Hour":
        fig.update_xaxes(dtick=3, title=None)
        fig.update_xaxes(title="Hour (0 = midnight)", row=rows, col=1)
        _rush_bands(fig, rows)
    else:
        years = sorted(df[by].dropna().unique())
        fig.update_xaxes(title=None, tickmode="array", tickvals=years[::2])
    return style(fig, height)


def trend_takeaway(df, by, measure):
    d = df.dropna(subset=[by])
    n = d.groupby(by).size()
    if len(n) < 2:
        return None
    unit, lab = by.lower(), (lambda v: _period_label(by, v))
    if measure == "Collisions":
        hi, lo = n.idxmax(), n.idxmin()
        s = (f"The busiest {unit} is <b>{lab(hi)}</b> ({n[hi]:,} collisions) and the quietest is <b>{lab(lo)}</b> ({n[lo]:,}).")
        if by == "Hour" and int(hi) in RUSH_HOURS:
            s += " The peak falls in rush hour."
        if by == "Year":
            first, last = n.index.min(), n.index.max()
            ch = n[last] / n[first] - 1
            s += f" From {lab(first)} to {lab(last)} the collisions in this sample {'fell' if ch < 0 else 'rose'} by <b>{abs(ch):.0%}</b>."
        return s
    ok = n[n >= 30].index
    if len(ok) < 2:
        return None
    dd = d[d[by].isin(ok)]
    fat = (dd["Severity"] == 1).groupby(dd[by]).mean()
    ser = (dd["Severity"] == 2).groupby(dd[by]).mean()
    return (f"The Fatal share is highest in <b>{lab(fat.idxmax())}</b> ({fat.max():.1%}) and the Serious share in "
            f"<b>{lab(ser.idxmax())}</b> ({ser.max():.0%}). Periods with few collisions swing more, so ignore small differences.")


def trend_howto(by, measure):
    unit = by.lower()
    if measure == "Collisions":
        s = f"Each point is the number of collisions recorded in that {unit}. A higher point means a busier {unit}."
    else:
        s = (f"Each point is the share of that {unit}'s collisions that ended Serious (top chart) or Fatal (bottom chart). "
             "Higher means more severe. The two charts use different scales on purpose: Fatal is so rare it would look flat on one.")
    if by == "Hour":
        s += " The shaded bands mark the morning and evening rush hours."
    return s


def trend_controls(box, key, default="Year"):
    """Two small radios (period, measure) shown above a trend chart. Returns (period, measure) or (None, None)."""
    opts = [b for b in ("Year", "Month", "Hour") if has(b)]
    if not opts:
        return None, None
    c1, c2 = box.columns(2)
    by = c1.radio("Trend by", opts, index=opts.index(default) if default in opts else 0, horizontal=True, key=key + "_by")
    measure = c2.radio("Measure", ["Severity share", "Collisions"], horizontal=True, key=key + "_measure")
    return by, measure


def dashboard_filters():
    """One filter row for the whole dashboard. Returns the matching collisions, or None when nothing matches."""
    with st.container(border=True):
        st.markdown('<div class="pn-title">Filters</div>', unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        forces_sel, weather_sel, yrs = [], [], None
        if has("police_force"):
            forces_sel = c1.multiselect("Police force area", sorted(acc["police_force_label"].unique()), placeholder="All areas")
        if has("weather_conditions"):
            weather_opts = (acc.loc[acc["weather_conditions_label"] != "Unknown", "weather_conditions_label"]
                            .value_counts().index.tolist())
            weather_sel = c2.multiselect("Weather", weather_opts, placeholder="All weather")
        hours = c3.slider("Hour of day", 0, 23, (0, 23), help="0 = midnight, 17 = 5 pm")
        days = c4.selectbox("Days", ["All days", "Weekdays", "Weekends"])
        if has("Year") and YEARS[0] < YEARS[1]:
            yrs = c5.slider("Year", YEARS[0], YEARS[1], (YEARS[0], YEARS[1]))
        st.caption("Leave a filter empty to include everything. Every number, chart and the map below follow these filters.")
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
    if yrs:
        f = f[f["Year"].between(yrs[0], yrs[1])]
    if f.empty:
        st.warning("No collisions match these filters. Try removing one.")
        return None
    if len(f) < 100:
        st.warning(f"Only {len(f):,} matching collisions, so treat the percentages as rough.")
    return f


def overview():
    with keyed("page_overview"):
        hero("Dashboard", "What the collision data shows",
             "Every collision ends as Slight, Serious or Fatal. Choose filters, then read the summary, the charts and the map.",
             chips=[f"DfT STATS19 · Great Britain", f"{YEARS[0]}–{YEARS[1]}"], extra=scene_html())
        f = dashboard_filters()
        if f is None:
            return
        filtered = len(f) < len(acc)

        # ---- KPI cards (collisions, Fatal+Serious share, final model's test performance)
        overall, scen = (acc["Severity"] <= 2).mean(), (f["Severity"] <= 2).mean()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Collisions", f"{len(f):,}", f"{len(f) / len(acc):.1%} of all" if filtered else None, delta_color="off",
                  help=f"Random sample of DfT STATS19 records, {YEARS[0]}–{YEARS[1]}.")
        k2.metric("Fatal or Serious", pct(scen), f"{(scen - overall) * 100:+.1f} pts vs all" if filtered else None,
                  delta_color="inverse", help="Share of collisions recorded as Fatal or Serious. Red = higher than average.")
        k3.metric("Model balanced score (F1)", pct(pb["Macro_F1"]), f"{(pb['Macro_F1'] - BASE_F1) * 100:+.0f} pts vs always Slight",
                  help=f"{best_model} on the unseen test set. " + HELP["f1"])
        k4.metric("Fatal collisions caught", pct(pb["Fatal_recall"]), f"{pct(pb['Fatal_precision'])} of alerts real",
                  delta_color="off", help="Share of real Fatal collisions in the test set that the model flagged.")
        howto("<b>Collisions</b> = records that match your filters. <b>Fatal or Serious</b> = the share of them where someone "
              "died or was seriously hurt. The two model cards show how well the prediction model did on collisions it never "
              "saw while learning (the test set). Hover the ? on a card for more.")

        # ---- pie + bar: same heading row, same height
        section("Severity and conditions", "How serious are the collisions, and which conditions are the most dangerous?")
        dims = [d_ for d_, c_ in BAR_DIMS.items() if has(c_.replace("_label", ""))]
        dim = st.radio("Compare by", dims, horizontal=True, key="ov_dim") if dims else None
        pie_box, bar_box = st.columns([2, 3])
        pie_box.markdown("**How severe are the collisions?**")
        show(severity_pie(f, 340), pie_box)
        howto("Each slice is one severity level and a bigger slice means more collisions ended that way. "
              "The number in the middle is the total.", pie_takeaway(f), pie_box)
        if dim:
            bar_box.markdown(f"**Which {dim.lower()} is the riskiest?**")
            fig_bar, tab_bar = severity_by_category(f, dim, height=340, avg=scen)
            if fig_bar is not None:
                show(fig_bar, bar_box)
                howto(f"One bar per {dim.lower()}. The longer the bar, the more of its collisions were Serious (orange) or "
                      "Fatal (red); the number at the end is the total. The dashed line is the average of all collisions "
                      "shown, so a bar past the line is riskier than usual. Groups with fewer than 100 collisions are left out.",
                      bar_takeaway(tab_bar, dim), bar_box)
            else:
                bar_box.info("Too few collisions in each group to compare. Widen the filters.")

        # ---- map
        section("Where do collisions happen?", "Each dot or glow is a place where the police recorded a collision.")
        m1, m2 = st.columns([3, 2])
        level = m1.radio("Severity shown", ["All"] + SEV_ORDER, horizontal=True)
        mode = m2.radio("Map style", ["Points", "Heat map"], horizontal=True)
        uk_map(f if level == "All" else f[f["Severity Label"] == level], mode)

        # ---- line chart
        section("Trends over time", "Is it getting busier or more dangerous, and at what time?")
        by, measure = trend_controls(st, "ov_trend")
        if by:
            show(trend_chart(f, by, measure))
            howto(trend_howto(by, measure), trend_takeaway(f, by, measure))
            if by == "Year" and measure == "Severity share" and not filtered:
                st.caption("The Serious share rises over the years while the Fatal share stays flat. This probably reflects "
                           "changes in how injuries are recorded, not only a change on the road.")

        keep = [c for c in ("collision_index", "Year", "police_force_label", "weather_conditions_label",
                            "light_conditions_label", "speed_limit", "Hour", "Weekday", "Severity Label",
                            "latitude", "longitude") if c in f.columns]
        st.download_button("Download the matching collisions (CSV)", f[keep].to_csv(index=False).encode("utf-8"),
                           "accidentiq_filtered_collisions.csv", "text/csv")


# ---------------------------------------------------------------- model switcher (Predict page)
def model_file(name):
    return f"STATS19_Model_{name.replace(' ', '_')}.joblib"


def available_models():
    """{model: file}. The best model comes from STATS19_Best_Model.joblib; the others from the files written by notebook Cell F."""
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


def choose_model(best_pipe):
    """Model picker + ONE card describing the model in use (name, balancing, test scores). Returns (name, pipe)."""
    card = st.empty()                                   # filled below, once the choice is known (shown above the picker)
    avail = available_models()
    options = [m for m in MODELS if m in avail] or [best_model]
    pick = st.radio("Model used for the prediction", options, horizontal=True, key="pred_model",
                    index=options.index(best_model) if best_model in options else 0,
                    format_func=lambda n: f"{n}  ★ best" if n == best_model else n,
                    help="All three models learned from the same training data. Change the model to see how the result changes.")
    missing = [m for m in MODELS if m not in avail]
    if missing:
        st.caption(f"Only the best model is saved so far. To switch to {', '.join(missing)}, run Cell F in the notebook "
                   "(it writes one .joblib file per model) and copy those files into the data folder.")
    name, pipe = best_model, best_pipe
    if pick != best_model and pick in avail:
        try:
            with loading(f"Loading {pick}…", "Switching the prediction engine"):
                stamp = (Path(folder) / avail[pick]).stat().st_mtime
                pipe = load_model_file(folder, avail[pick], stamp)
            name = pick
        except Exception as e:
            pipe = best_pipe
            st.error(f"{pick} could not be loaded ({type(e).__name__}: {e}). Showing the best model instead.")
    is_best = name == best_model
    badge = "Best model" if is_best else "Not the best model"
    sub = (f"{html.escape(method_of(name))} + decision rule"
           + ("" if is_best else f" · best is {html.escape(best_model)}"))
    card.markdown(
        f'<div class="bestm{"" if is_best else " alt"}"><div class="who"><span class="star">{"★" if is_best else "◆"}</span><div>'
        f'<div class="nm">{html.escape(name)}<small>{badge}</small></div><div class="sub">{sub}</div></div></div>'
        '</div>', unsafe_allow_html=True)
    return name, pipe


def verdict_card(top, hi_score, base_fs):
    """One card: predicted level + how far the Fatal/Serious score is from the usual share."""
    above = hi_score > base_fs
    st.markdown(
        f'<div class="verdict" style="--vc:{SEV_COLOR[SEV_LABEL[top]]};--lc:{ORANGE if above else GREEN}">'
        f'<div><span class="v-lbl">Predicted severity</span><span class="v-big">{SEV_LABEL[top]}</span>'
        f'<span class="v-sub">{SEV_PLAIN[top].capitalize()}</span></div>'
        f'<div><span class="v-lbl">Fatal or Serious score</span><span class="v-num">{pct(hi_score)}</span>'
        f'<span class="v-sub">{"Above" if above else "Below"} the usual {pct(base_fs)}</span></div></div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------- result views (both read the same inputs)
def predict_tab(pipe, cols, vals, when, hour, model_name):
    X = build_frame(cols, vals, [(when, hour, {})])
    proba = pipe.predict_proba(X)[0]
    classes = [int(c) for c in pipe.classes_]
    top = int(pipe.predict(X)[0])                      # the decision rule is applied inside predict()
    base, base_fs = base_rates(classes)
    hi_score = float(sum(p_ for c, p_ in zip(classes, proba) if c <= 2))
    verdict_card(top, hi_score, base_fs)
    st.markdown('<div class="pn-title">Score for each level</div>', unsafe_allow_html=True)
    score_bars(classes, proba, base, top)
    st.caption("Bar = the model's score. Thin mark = how common that level is in the data. These are scores, not real-world "
               f"chances. On the test data only {pct(model_stats(model_name)['Fatal_precision'])} of the model's Fatal alerts were real.")
    callout(f"<b>Suggested response (decision support only):</b> {RESPONSE[top]}", warn=top <= 2)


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


def whatif_tab(pipe, cols, vals, when, hour):
    st.caption("Same details as on the left, tested across a whole day and a whole year. These are your own assumptions, not a "
               "forecast: the model learned from past collisions and does not know future weather."
               + (" Light is set from the date and hour here." if "light_conditions" in cols else ""))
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
             "Describe a collision on the left. The model shows which severity level the details point to "
             "and a suggested response.")
        loaded = load_for_page()
        if loaded is None:
            return
        best_pipe, settings = loaded
        chosen, pipe = choose_model(best_pipe)
        cols = model_columns(pipe, settings)
        left, right = st.columns([2, 3], gap="large")
        with left:
            with st.container(border=True):
                st.markdown('<div class="pn-title">1 · Describe the collision</div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                when = c1.date_input("Date", value=date.today(), key="pr_date")
                hour = c2.slider("Hour of day", 0, 23, 17, help="0 = midnight, 17 = 5 pm", key="pr_hour")
                vals = feature_widgets("pr", cols, settings)
        with right:
            st.markdown('<div class="pn-title">2 · Read the result</div>', unsafe_allow_html=True)
            t1, t2 = st.tabs(["Prediction", "What if: day and year"])
            with t1:
                predict_tab(pipe, cols, vals, when, hour, chosen)
            with t2:
                whatif_tab(pipe, cols, vals, when, hour)


# ---------------------------------------------------------------- policy (turns the data into decisions)
BLOCKS = [("Night 00-05", 0, 5), ("Morning 06-09", 6, 9), ("Midday 10-15", 10, 15), ("Evening 16-19", 16, 19),
          ("Late 20-23", 20, 23)]


def block_of(h):
    for name, a, b in BLOCKS:
        if a <= h <= b:
            return name
    return BLOCKS[0][0]


def factor_masks(d):
    """Yes/no risk factors that can be built from the columns that exist in the data."""
    m = {}

    def add(name, col, fn):
        if col in d.columns:
            m[name] = fn(d[col]).fillna(False).astype(bool)

    add("Motorcycle involved", "n_motorcycles", lambda s: s.fillna(0) > 0)
    add("Pedal cycle involved", "n_pedal_cycles", lambda s: s.fillna(0) > 0)
    add("Pedestrian involved", "pedestrian_involved", lambda s: s.fillna(0) > 0)
    add("Goods vehicle involved", "n_goods_vehicles", lambda s: s.fillna(0) > 0)
    add("Bus or coach involved", "n_bus_coach", lambda s: s.fillna(0) > 0)
    add("Darkness", "light_conditions", lambda s: s.isin([4, 5, 6, 7]))
    add("Speed limit 60 mph or more", "speed_limit", lambda s: s >= 60)
    add("Rural road", "urban_or_rural_area", lambda s: s == 2)
    add("Wet, snow, ice or flood", "road_surface_conditions", lambda s: s.isin([2, 3, 4, 5]))
    add("Rain, snow or fog", "weather_conditions", lambda s: s.isin([2, 3, 5, 6, 7]))
    add("Weekend", "Weekend", lambda s: s == 1)
    add("Night (22:00 to 05:59)", "Hour", lambda s: (s >= 22) | (s < 6))
    add("Young driver (under 25)", "youngest_driver_age", lambda s: s.between(16, 24))
    add("Older driver (70 or more)", "oldest_driver_age", lambda s: s.between(70, 110))
    return m


def factor_table(d):
    """For every factor: how much more often collisions with it end Fatal or Serious than collisions without it."""
    hs = d["Severity"] <= 2
    total_fs = int(hs.sum())
    rows = []
    for name, m in factor_masks(d).items():
        n1 = int(m.sum())
        n0 = len(d) - n1
        if n1 < 50 or n0 < 50:
            continue
        r1, r0 = float(hs[m].mean()), float(hs[~m].mean())
        rows.append({"Factor": name, "Collisions": n1, "Rate": r1, "Others": r0,
                     "Relative": r1 / r0 if r0 > 0 else np.nan,
                     "Fatal": float((d.loc[m, "Severity"] == 1).mean()),
                     "Share": float(hs[m].sum() / total_fs) if total_fs else np.nan})
    return pd.DataFrame(rows).sort_values("Relative", ascending=False) if rows else pd.DataFrame()


def hotspot_table(d, min_n):
    """Police force areas ranked by where Fatal + Serious collisions are most frequent and most likely."""
    x = d[d["police_force_label"] != "Unknown"]
    g = x.groupby("police_force_label").agg(Collisions=("Severity", "size"),
                                            FatalSerious=("Severity", lambda s: int((s <= 2).sum())),
                                            Fatal=("Severity", lambda s: int((s == 1).sum())))
    g = g[g["Collisions"] >= min_n].copy()
    if g.empty:
        return g
    g["Rate"] = g["FatalSerious"] / g["Collisions"]
    g["Priority"] = (g["Rate"].rank(pct=True) + g["FatalSerious"].rank(pct=True)) / 2
    g.index.name = "Police force area"
    return g.sort_values("Priority", ascending=False)


def time_window_tables(d):
    x = d.assign(Block=d["Hour"].map(block_of))
    order = [b[0] for b in BLOCKS]
    n_fs = (x[x["Severity"] <= 2].groupby(["Weekday", "Block"]).size().unstack(fill_value=0)
            .reindex(index=DAYS, columns=order, fill_value=0))
    rate = (x.groupby(["Weekday", "Block"])["Severity"].apply(lambda s: (s <= 2).mean()).unstack()
            .reindex(index=DAYS, columns=order))
    return n_fs, rate


def _ci_text():
    """' (95% interval for Fatal caught: a-b)' when the bootstrap file is available, else an empty string."""
    ci = data.get("ci")
    if ci is None or not (ci["Metric"] == "fatal_recall").any():
        return ""
    r = ci[ci["Metric"] == "fatal_recall"].iloc[0]
    return f" (95% interval for Fatal caught: {r['95% CI low']:.0%} to {r['95% CI high']:.0%})"


def trend_table(d):
    """Yearly share of Fatal+Serious and of Fatal collisions (shares, because the data is a random sample)."""
    if "Year" not in d.columns:
        return None
    t = d.groupby("Year").agg(Collisions=("Severity", "size"), FS=("Severity", lambda s: float((s <= 2).mean())),
                              Fatal=("Severity", lambda s: float((s == 1).mean()))).reset_index()
    return t if len(t) >= 4 else None


def trend_change(t):
    """Change in the Fatal+Serious share between the first and last three years (percentage points)."""
    a, b = t.head(3)["FS"].mean(), t.tail(3)["FS"].mean()
    return a, b, (b - a) * 100


def build_brief(hot, n_fs, fac):
    lines = [f"ACCIDENTIQ POLICY BRIEF  |  DfT STATS19, {YEARS[0]}-{YEARS[1]}, {len(acc):,} collisions",
             "",
             f"1. OVERALL: {pct((acc['Severity'] <= 2).mean())} of collisions were Fatal or Serious "
             f"({(acc['Severity'] == 1).mean():.1%} Fatal)."]
    if len(hot):
        top3 = ", ".join(hot.index[:3])
        lines.append(f"2. WHERE: highest-priority police force areas are {top3} "
                     f"(combined weight of Fatal+Serious volume and rate).")
    if n_fs.values.size:
        st_ = n_fs.stack()
        day, blk = st_.idxmax()
        lines.append(f"3. WHEN: the busiest window for Fatal+Serious collisions is {day} {blk} "
                     f"({int(st_.max()):,} collisions in the sample).")
    if len(fac):
        top_f = fac.head(3)
        lines.append("4. WHAT: collisions are most likely to end Fatal or Serious when these are involved: "
                     + "; ".join(f"{r.Factor} ({r.Relative:.1f}x as likely as without)" for r in top_f.itertuples()) + ".")
    tt = trend_table(acc)
    if tt is not None:
        a, b, ch = trend_change(tt)
        lines.append(f"5. TREND: the Fatal+Serious share of collisions went from {a:.1%} (first three years) to {b:.1%} "
                     f"(last three years), {ch:+.1f} pts. This is a share of recorded collisions in a random sample, "
                     "not a count of deaths.")
    lines += ["",
              "SUGGESTED USE (evidence-informed, for discussion):",
              "- JPJ: consider focusing enforcement and awareness campaigns on the areas and time windows above.",
              "- MIROS: consider prioritising studies and interventions around the factors with the highest relative risk.",
              "- Emergency services: use the Predict page as decision support to prepare the response level.",
              "",
              f"MODEL: {best_model} ({best_method}) catches {pct(pb['Fatal_recall'])} of Fatal collisions on unseen data "
              f"with a balanced F1 of {pct(pb['Macro_F1'])}" + _ci_text() + ". Only a small share of its Fatal alerts are "
              f"real ({pct(pb['Fatal_precision'])}), so use it to prioritise, not to decide alone.",
              "",
              "LIMITATION: data are from Great Britain. Malaysian roads differ (e.g. motorcycle share, speed zones, "
              "junction design). Re-run the same pipeline on local MIROS/PDRM data before drawing local conclusions."]
    return "\n".join(lines)


def policy_page():
    with keyed("page_policy"):
        hero("Policy", "From accident data to road-safety action",
             "Where to act first, when to deploy resources, which factors drive severity, and how far a targeted "
             "intervention would move the world toward halving road deaths.")

        section("Purpose", "Why the model matters beyond accuracy", n="00")
        a, b, c = st.columns(3)
        insight(a, "SDG 3 · Target 3.6", "3.6", "Halve the global number of road traffic deaths and injuries.")
        insight(b, "SDG 11 · Target 11.2", "11.2", "Safe and sustainable transport access for all.")
        insight(c, "Users", "MIROS · JPJ",
                "MIROS gets evidence for studies; JPJ gets guidance for enforcement and where to send resources.")
        callout("<b>Data caveat:</b> the model and every number below come from UK STATS19 records. They show the "
                "method, not Malaysian results. Run the same pipeline on MIROS or PDRM collision data before using "
                "the findings for local policy.", warn=True)

        # ---- 01 where
        section("Where to act first", "Police force areas ranked by Fatal + Serious volume and rate", n="01")
        hot = pd.DataFrame()
        if has("police_force"):
            c1, c2 = st.columns([1, 1])
            min_n = c1.slider("Minimum collisions per area", 20, 1000, 100, step=10,
                              help="Areas with fewer collisions are left out so one bad week does not rank an area first.")
            rank_by = c2.radio("Rank by", ["Priority score", "Fatal + Serious rate", "Fatal + Serious count"],
                               horizontal=True)
            hot = hotspot_table(acc, min_n)
            if hot.empty:
                st.info("No area has that many collisions. Lower the minimum.")
            else:
                key = {"Priority score": "Priority", "Fatal + Serious rate": "Rate",
                       "Fatal + Serious count": "FatalSerious"}[rank_by]
                top = hot.sort_values(key, ascending=False).head(10)
                l, r = st.columns([3, 2])
                l.markdown("**Top 10 areas**")
                r.markdown("**The numbers behind the chart**")
                fig = px.bar(top.iloc[::-1].reset_index(), x=key, y="Police force area", orientation="h",
                             color_discrete_sequence=[ACCENT])
                fig.update_yaxes(title=None).update_xaxes(title=None)
                if key == "Rate":
                    fig.update_xaxes(tickformat=".0%")
                show(style(fig, 400), l)
                with r:
                    shown = top.rename(columns={"FatalSerious": "Fatal+Serious", "Rate": "F+S rate",
                                                "Priority": "Priority"})
                    html_table(shown[["Collisions", "Fatal+Serious", "Fatal", "F+S rate", "Priority"]],
                               {"Collisions": "{:,.0f}", "Fatal+Serious": "{:,.0f}", "Fatal": "{:,.0f}",
                                "F+S rate": "{:.1%}", "Priority": "{:.2f}"})
                st.caption("Priority score = average of the area's rank on volume (how many Fatal+Serious) and on rate "
                           "(how likely a collision is Fatal or Serious). It is a screening aid, not a verdict.")
                st.download_button("Download the area ranking (CSV)", hot.reset_index().to_csv(index=False).encode("utf-8"),
                                   "accidentiq_area_ranking.csv", "text/csv")
        else:
            st.info("The data has no police force column, so area ranking is not available.")

        # ---- 02 when
        section("When to deploy", "Weekday and time of day", n="02")
        n_fs, rate = time_window_tables(acc)
        view = st.radio("Show", ["Fatal + Serious collisions (workload)", "Share Fatal or Serious (risk)"], horizontal=True)
        if view.startswith("Fatal"):
            fig = px.imshow(n_fs, text_auto=",d", aspect="auto", color_continuous_scale=HEAT_SCALE,
                            labels=dict(x="", y="", color="Collisions"))
        else:
            fig = px.imshow(rate, text_auto=".0%", aspect="auto", color_continuous_scale=HEAT_SCALE,
                            labels=dict(x="", y="", color="Share"))
        fig.update_coloraxes(showscale=False)
        show(style(fig, 340))
        st_ = n_fs.stack()
        rs_ = rate.stack()
        callout(f"Busiest window for Fatal+Serious collisions: <b>{st_.idxmax()[0]} {st_.idxmax()[1]}</b> "
                f"({int(st_.max()):,} in the sample). Highest chance a collision is Fatal or Serious: "
                f"<b>{rs_.idxmax()[0]} {rs_.idxmax()[1]}</b> ({pct(rs_.max())}). Volume tells you where the workload is; "
                "rate tells you where each collision is most dangerous.")

        # ---- 03 factors
        section("What makes collisions severe", "How much more often a collision ends Fatal or Serious when the factor is present",
                n="03")
        fac = factor_table(acc)
        if fac.empty:
            st.info("None of the factor columns are in the data.")
        else:
            base_rate = float((acc["Severity"] <= 2).mean())
            fig = px.bar(fac.iloc[::-1], x="Relative", y="Factor", orientation="h", color_discrete_sequence=[ORANGE],
                         hover_data={"Relative": ":.2f", "Collisions": ":,", "Rate": ":.1%", "Others": ":.1%"})
            fig.add_vline(x=1, line_dash="dash", line_color="#8892a6", annotation_text="Same as without",
                          annotation_position="top")
            fig.update_xaxes(title="Times as likely to be Fatal or Serious").update_yaxes(title=None)
            show(style(fig, 90 + 34 * len(fac)))
            t = fac.rename(columns={"Rate": "With factor", "Others": "Without", "Relative": "Times as likely",
                                    "Fatal": "Fatal share", "Share": "Share of all F+S"}).set_index("Factor")
            html_table(t[["Collisions", "With factor", "Without", "Times as likely", "Fatal share", "Share of all F+S"]],
                       {"Collisions": "{:,.0f}", "Times as likely": "{:.2f}x", "*": "{:.1%}"})
            st.caption(f"Overall, {pct(base_rate)} of collisions are Fatal or Serious. 'Share of all F+S' = how much of the "
                       "Fatal+Serious total involves the factor. Factors overlap and this shows association, not cause.")

        # ---- 06 target 3.6 calculator
        section("Target 3.6 scenario", "How far could one targeted intervention go toward halving deaths?", n="04")
        masks = factor_masks(acc)
        p1, p2 = st.columns(2)
        target = p1.selectbox("Target group", ["All collisions"] + list(masks))
        cut = p2.slider("Reduction in Fatal and Serious collisions in this group", 0, 100, 25, format="%d%%")
        mask = pd.Series(True, index=acc.index) if target == "All collisions" else masks[target]
        tot_fs, tot_fat = int((acc["Severity"] <= 2).sum()), int((acc["Severity"] == 1).sum())
        grp_fs = int(((acc["Severity"] <= 2) & mask).sum())
        grp_fat = int(((acc["Severity"] == 1) & mask).sum())
        av_fs, av_fat = grp_fs * cut / 100, grp_fat * cut / 100
        s1, s2, s3 = st.columns(3)
        s1.metric("Fatal + Serious avoided", f"{av_fs:,.0f}", f"{av_fs / tot_fs:.1%} of all" if tot_fs else None,
                  delta_color="off")
        s2.metric("Fatal avoided", f"{av_fat:,.0f}", f"{av_fat / tot_fat:.1%} of all" if tot_fat else None,
                  delta_color="off")
        goal = 0.5 * tot_fat
        prog = min(av_fat / goal, 1.0) if goal else 0.0
        s3.metric("Progress to halving Fatal", f"{prog:.0%}", help="Target 3.6 asks for 50% fewer deaths.")
        st.progress(prog, text=f"{av_fat:,.0f} of {goal:,.0f} Fatal collisions that must be avoided to halve them in this sample")
        if grp_fat > 0 and goal:
            need = goal / grp_fat
            if need > 1:
                st.caption(f"Even removing every Fatal collision in this group ({grp_fat:,}) would not reach half of all "
                           "Fatal collisions, so this group alone cannot deliver the target. A package of measures is needed.")
            else:
                st.caption(f"To halve Fatal collisions using this group alone, Fatal collisions in it would have to fall by "
                           f"{need:.0%}.")
        st.caption("This is simple arithmetic on the sample, not a causal estimate of what an intervention would achieve.")

        # ---- 05 brief
        section("Policy brief", "Auto-written from the numbers above, ready to copy or download", n="05")
        brief = build_brief(hot, n_fs, fac)
        st.markdown(f'<div class="brief">{html.escape(brief)}</div>', unsafe_allow_html=True)
        st.download_button("Download the brief (TXT)", brief.encode("utf-8"), "accidentiq_policy_brief.txt", "text/plain")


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
               "their severity and the guesses were compared with what really happened. The headline scores are on the Dashboard.")
    pick_col = st.columns([1, 2])[0]
    model_pick = pick_col.selectbox("Model shown in the matrix and the table", MODELS,
                                    index=MODELS.index(best_model) if best_model in MODELS else 0)
    pcol = model_pick.replace(" ", "_") + "_Predicted"
    if pcol not in pred.columns:
        st.warning("This model's predictions are not in the exported file.")
        return

    # ---- row 1: confusion matrix | result for each severity level (both follow the selected model)
    a, b = st.columns(2)
    a.markdown("**Confusion matrix** (actual vs predicted)")
    b.markdown("**Result for each severity level**")
    mat = pd.crosstab(pred["Actual_Severity"], pred[pcol]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0)
    m_pct = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0)
    m_pct.index = [SEV_LABEL[i] for i in m_pct.index]
    m_pct.columns = [SEV_LABEL[i] for i in m_pct.columns]
    show(style(px.imshow(m_pct, text_auto=".0%", color_continuous_scale=ACCENT_SCALE, zmin=0, zmax=1,
                         labels=dict(x="Model said", y="What really happened"))
               .update_coloraxes(showscale=False), 320), a)
    detail = class_table(pred, pcol)
    detail["Level"] = detail["Severity"] + "<br>(" + detail["Support"].map(lambda v: f"{v:,.0f}") + " real)"
    long = detail.rename(columns={"Recall": "Caught (recall)"}).melt(
        id_vars="Level", value_vars=["Precision", "Caught (recall)", "F1"], var_name="Score", value_name="Value")
    show(style(px.bar(long, x="Level", y="Value", color="Score", barmode="group",
                      category_orders={"Level": list(detail["Level"])},
                      color_discrete_sequence=[ORANGE, GREEN, CYAN])
               .update_yaxes(range=[0, 1], tickformat=".0%", title=None).update_xaxes(title=None), 320), b)
    st.caption(f"Matrix: each row adds up to 100%, a strong diagonal means the model is right. Precision = when the model "
               f"says a level, how often it is right. Caught = share of real cases found. 'Always Slight' would be "
               f"{pct(BASE_ACC)} accurate but would never find a Fatal or Serious collision.")

    # ---- row 2: feature importance | three models compared (neither changes with the selector)
    c, d = st.columns(2)
    c.markdown("**Feature importance** (final model)")
    d.markdown("**Three models compared** (best option of each)")
    if imp is not None and (imp["Model"] == best_model).any():
        top = imp[imp["Model"] == best_model].sort_values("Importance", ascending=False).head(8).iloc[::-1].copy()
        top["Feature"] = top["Feature"].map(fname)
        show(style(px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[CYAN])
                   .update_xaxes(tickformat=".0%", title=None).update_yaxes(title=None), 320), c)
    else:
        c.info("The feature-importance file is not in the data folder.")
    cmp_ = pd.concat([pick_row(T, n, BESTM[n]).to_frame().T for n in MODELS], ignore_index=True)
    cmp_["Option"] = cmp_["Model"]
    for col in ("Macro_recall", "Macro_F1", "ROC_AUC"):
        cmp_[col] = pd.to_numeric(cmp_[col])
    pl = cmp_.rename(columns={"Macro_recall": "Catch rate (recall)", "Macro_F1": "Balanced score (F1)",
                              "ROC_AUC": "Ranking quality (AUC)"})
    pl = pl.melt(id_vars="Option", value_vars=["Catch rate (recall)", "Balanced score (F1)", "Ranking quality (AUC)"],
                 var_name="Score", value_name="Value")
    show(style(px.bar(pl, x="Option", y="Value", color="Score", barmode="group",
                      color_discrete_sequence=[ORANGE, GREEN, CYAN])
               .update_yaxes(range=[0, 1], tickformat=".0%", title=None).update_xaxes(title=None), 320), d)
    st.caption("Importance shows what the model uses, not what causes a severe collision.")


def build_tab():
    fat_share = (acc["Severity"] == 1).mean()
    if best_method == "Class weights":
        how = "rare levels count more when the model learns, with no records added or removed"
    elif best_method == "No balancing":
        how = "no balancing; the decision rule does the work of favouring rare levels"
    else:
        how = f"{best_method} creates synthetic examples of the rare levels in the training data only"
    st.caption(f"Fatal collisions are only {fat_share:.1%} of the records, so a model can ignore them and still look accurate. "
               f"Three models were each tried with five ways of handling this, scored on training data only (out-of-fold), "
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

    fs_ = data.get("fs")
    if fs_ is not None and {"Feature", "RF_Importance", "Selected"} <= set(fs_.columns):
        with st.expander("How the predictors were chosen (feature selection)"):
            d = fs_.sort_values("RF_Importance", ascending=False).head(15).iloc[::-1].copy()
            d["Name"] = d["Feature"].map(fname)
            d["Kept"] = d["Selected"].map({True: "Kept", False: "Dropped", "True": "Kept", "False": "Dropped"}).fillna("Dropped")
            fig = px.bar(d, x="RF_Importance", y="Name", color="Kept", orientation="h",
                         color_discrete_map={"Kept": ACCENT, "Dropped": GREY})
            fig.update_xaxes(tickformat=".0%", title=None).update_yaxes(title=None)
            show(style(fig, 420))
            st.caption(f"{int(fs_['Selected'].astype(str).eq('True').sum())} of {len(fs_)} candidate details were kept, "
                       "by combining a Random Forest ranking with recursive feature elimination (training data only).")


CI_LABEL = {"accuracy": "Accuracy", "f1_macro": "Balanced score (F1)", "recall_macro": "Catch rate (recall)",
            "fatal_recall": "Fatal caught", "serious_recall": "Serious caught", "mcc": "MCC"}


def reliability_tab():
    """How much can the headline scores be trusted: intervals, per-level results, trade-off, over-fitting, balancing."""
    st.caption("A single test score is one draw. This tab shows how far each score could move, what the decision rule "
               "trades away, and whether balancing the classes really helped.")
    ci, pc, fl, gap = data.get("ci"), data.get("pc"), data.get("floor"), data.get("gap")

    if ci is not None and len(ci):
        d = ci.copy()
        d["Label"] = d["Metric"].map(CI_LABEL).fillna(d["Metric"])
        d = d.iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=d["Test value"], y=d["Label"], mode="markers", marker=dict(size=11, color=ACCENT, line=dict(width=1, color="#111")),
            error_x=dict(type="data", symmetric=False, array=(d["95% CI high"] - d["Test value"]).tolist(),
                         arrayminus=(d["Test value"] - d["95% CI low"]).tolist(), color=GREY, thickness=2.5, width=8),
            hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", rangemode="tozero", title=None).update_yaxes(title=None)
        fig.update_layout(showlegend=False)
        l, r = st.columns([3, 2])
        l.markdown("**Test score and its 95% interval**")
        r.markdown("**The same numbers**")
        show(style(fig, 330), l)
        with r:
            def fmtv(m, v):
                return f"{v:.3f}" if m == "mcc" else f"{v:.1%}"
            t = pd.DataFrame({"Test": [fmtv(m, v) for m, v in zip(d["Metric"], d["Test value"])],
                              "Low": [fmtv(m, v) for m, v in zip(d["Metric"], d["95% CI low"])],
                              "High": [fmtv(m, v) for m, v in zip(d["Metric"], d["95% CI high"])]}, index=d["Label"].values)
            t.index.name = "Score"
            html_table(t.iloc[::-1])
        n_fatal = int(pc.loc[pc["Class"] == "Fatal", "Support"].iloc[0]) if pc is not None and (pc["Class"] == "Fatal").any() else None
        st.caption("The bar shows the range the score would likely stay in if the test were repeated on similar collisions "
                   "(bootstrap, model not refitted). "
                   + (f"Fatal is the widest because only {n_fatal:,} Fatal collisions were in the test set." if n_fatal else
                      "Fatal is the widest because Fatal collisions are rare."))

    if fl is not None and len(fl):
        section("What the decision rule trades away", "Out-of-fold results at different accuracy floors")
        f = fl.copy()
        f["Floor"] = f["Accuracy floor"].astype(float).map(lambda v: f"{v:.0%}")
        m = f.melt(id_vars="Floor", value_vars=["OOF accuracy", "OOF Fatal recall", "OOF Serious recall"],
                   var_name="Score", value_name="Value")
        m["Score"] = m["Score"].map({"OOF accuracy": "Accuracy", "OOF Fatal recall": "Fatal caught",
                                     "OOF Serious recall": "Serious caught"})
        show(style(px.bar(m, x="Floor", y="Value", color="Score", barmode="group",
                          color_discrete_sequence=[GREY, RED, ORANGE]).update_yaxes(tickformat=".0%", title=None)
                   .update_xaxes(title="Minimum overall accuracy the rule must keep"), 320))
        st.caption("A lower floor lets the rule flag more collisions as Fatal or Serious, so more severe ones are caught "
                   "but more alerts are false. The dashboard model uses the floor shown in the decision rule above.")

    if gap is not None and len(gap):
        section("Over-fitting check", "Cross-validation versus the unseen test set (default rule)")
        g = gap.set_index("Model")
        cols_ = [c for c in ("CV F1 (macro)", "Test F1 (macro, default rule)", "F1 gap (CV - test)") if c in g.columns]
        html_table(g[cols_], {"F1 gap (CV - test)": "{:+.3f}", "*": "{:.1%}"})
        st.caption("A gap close to 0 means the model did about as well on new collisions as on the data it was tuned on.")

    section("Does balancing help?", f"{best_model}, five ways of handling the rare levels, unseen test set, tuned rule")
    mm = T[T["Model"] == best_model].copy()
    if len(mm):
        long = mm.melt(id_vars="Method", value_vars=["Accuracy", "Macro_F1", "Fatal_recall"], var_name="Score", value_name="Value")
        long["Score"] = long["Score"].map({"Accuracy": "Accuracy", "Macro_F1": "Balanced score (F1)", "Fatal_recall": "Fatal caught"})
        show(style(px.bar(long, x="Method", y="Value", color="Score", barmode="group",
                          color_discrete_sequence=[GREY, GREEN, RED]).update_yaxes(tickformat=".0%", title=None)
                   .update_xaxes(title=None), 340))
        st.caption("If the bars are similar, simpler balancing is enough: it matches resampling without adding or removing records.")
    default_rows = res[(res["Set"] == TES) & (res["Rule"] != "Tuned") & (res["Model"] == best_model) & (res["Method"] == best_method)]
    if len(default_rows):
        dr_ = default_rows.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Fatal caught: default rule", pct(dr_["Fatal_recall"]), f"{(pb['Fatal_recall'] - dr_['Fatal_recall']) * 100:+.0f} pts with tuned rule",
                 delta_color="off")
        b.metric("Balanced score: default rule", pct(dr_["Macro_F1"]), f"{(pb['Macro_F1'] - dr_['Macro_F1']) * 100:+.1f} pts with tuned rule",
                 delta_color="off")
        c.metric("Accuracy: default rule", pct(dr_["Accuracy"]), f"{(pb['Accuracy'] - dr_['Accuracy']) * 100:+.0f} pts with tuned rule",
                 delta_color="off")
        st.caption(f"What the tuned decision rule changed for {best_model} + {best_method} on the test set.")

    if all(x is None for x in (ci, pc, fl, gap)):
        callout("<b>More detail is available.</b> Copy " + ", ".join(f"<code>{n}</code>" for n in
                (FILE_CI, FILE_PC, FILE_FLOOR, FILE_GAP)) + " into the data folder (the notebook writes them in section 14 "
                "and Cell D) to see the confidence intervals, per-level results, accuracy-floor trade-off and over-fitting check.",
                warn=True)


def model_page():
    with keyed("page_model"):
        hero("The model", "How well does the model work?",
             "How well the final model works on collisions it has never seen, how far the scores can be trusted, "
             "and how it was built.")
        t1, t3, t2 = st.tabs(["How accurate is it?", "How sure are we?", "How was it built?"])
        with t1:
            test_tab()
        with t3:
            reliability_tab()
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


# ================================================================= navigation (4 pages)
brand_bar()
PAGES = [
    st.Page(overview, title="Dashboard", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(predictor, title="Predict", icon=":material/online_prediction:", url_path="predict"),
    st.Page(policy_page, title="Policy", icon=":material/account_balance:", url_path="policy"),
    st.Page(model_page, title="Model", icon=":material/model_training:", url_path="model"),
]
try:
    nav = st.navigation(PAGES, position="top")
except TypeError:  # Streamlit 1.36 - 1.45: menu goes to the sidebar (hamburger button on phones)
    nav = st.navigation(PAGES)
nav.run()

st.caption("Data: DfT road safety data (STATS19), Great Britain, random sample. Severity = Fatal, Serious or Slight as recorded by police.")
data_settings()
