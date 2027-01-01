"""
AccidentIQ — FYP presentation edition v8.3 (app-wide light/dark switch and severity-coloured badges).
Navigation: Dashboard → Model → Predict.
Reported figures are from the supplied FYP thesis (Chapters 3–4, Tables 4.5–4.8)
and A2 exhibition poster, not recomputed results or simulated records.
The Dashboard opens the interactive charts automatically when a valid collision CSV is present.
It falls back to clearly labelled reported summary figures if no usable export is present.
The Model summary opens without CSVs. Real CatBoost prediction requires matching notebook exports.
Run: streamlit run app.py
Keep stats19_models.py and requirements.txt from the training environment.
Put notebook exports in data/ beside app.py (or STATS19_DIR).
CSV and gzip-compressed CSV (.csv.gz) are supported.
The prediction engine uses only the actual fitted final CatBoost model.
"""
import html
import gc
import threading
import inspect
import json
import math
import random
import os
import sys
import urllib.parse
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
                "RUS + SMOTENC (hybrid)": BLUE, "Borderline-SMOTE": GREEN}
NEUTRAL = "rgba(128,128,128,.18)"       # tracks / land / grid: a translucent grey works on any background
ACCENT_SCALE = [[0, "rgba(242,169,0,.08)"], [1, ACCENT]]                       # low = almost transparent
HEAT_SCALE = [[0, "rgba(245,158,11,.08)"], [0.55, ORANGE], [1, RED]]

# The three models evaluated in the project. Other exported models are excluded.
MODEL_ORDER = ["Random Forest", "LightGBM", "CatBoost"]
CVS, TES = "CV (out-of-fold)", "Test"            # values of the "Set" column in STATS19_v6_All_Results.csv

# Reported FYP results (thesis Table 4.2/4.5/4.6/4.7/4.8 and exhibition poster).
# These are summaries of the study; they are not a substitute dataset for prediction.
REPORT_COUNTS = {"Fatal": 6632, "Serious": 82020, "Slight": 411348}
REPORT_TOP_UTILITY = [
    ("CatBoost", "No balancing", 0.312),
    ("CatBoost", "SMOTE", 0.306),
    ("Random Forest", "Class weights", 0.301),
]
REPORT_TEST_ROWS = [
    ("Random Forest", "No balancing", .422, .426),
    ("Random Forest", "Class weights", .420, .424),
    ("Random Forest", "RUS + SMOTENC", .413, .414),
    ("Random Forest", "SMOTE", .408, .397),
    ("Random Forest", "Borderline-SMOTE", .408, .396),
    ("LightGBM", "No balancing", .408, .409),
    ("LightGBM", "Class weights", .417, .377),
    ("LightGBM", "RUS + SMOTENC", .419, .423),
    ("LightGBM", "SMOTE", .411, .398),
    ("LightGBM", "Borderline-SMOTE", .413, .402),
    ("CatBoost", "No balancing", .432, .440),
    ("CatBoost", "Class weights", .422, .382),
    ("CatBoost", "RUS + SMOTENC", .415, .426),
    ("CatBoost", "SMOTE", .428, .430),
    ("CatBoost", "Borderline-SMOTE", .420, .421),
]
REPORT_RECALL_ROWS = [
    ("Random Forest","No balancing",.304,.297),
    ("Random Forest","Class weights",.269,.339),
    ("Random Forest","RUS + SMOTENC",.263,.394),
    ("Random Forest","SMOTE",.454,.258),
    ("Random Forest","Borderline-SMOTE",.475,.349),
    ("LightGBM","No balancing",.465,.238),
    ("LightGBM","Class weights",.624,.190),
    ("LightGBM","RUS + SMOTENC",.257,.339),
    ("LightGBM","SMOTE",.413,.348),
    ("LightGBM","Borderline-SMOTE",.411,.353),
    ("CatBoost","No balancing",.330,.372),
    ("CatBoost","Class weights",.641,.248),
    ("CatBoost","RUS + SMOTENC",.316,.324),
    ("CatBoost","SMOTE",.233,.281),
    ("CatBoost","Borderline-SMOTE",.317,.344),
]
# Held-out test accuracy for the same tuned-rule experiments (thesis Table 4.6).
REPORT_ACCURACY_ROWS = [
    ("Random Forest","No balancing",.740),
    ("Random Forest","Class weights",.728),
    ("Random Forest","RUS + SMOTENC",.695),
    ("Random Forest","SMOTE",.692),
    ("Random Forest","Borderline-SMOTE",.652),
    ("LightGBM","No balancing",.723),
    ("LightGBM","Class weights",.660),
    ("LightGBM","RUS + SMOTENC",.730),
    ("LightGBM","SMOTE",.663),
    ("LightGBM","Borderline-SMOTE",.668),
    ("CatBoost","No balancing",.731),
    ("CatBoost","Class weights",.640),
    ("CatBoost","RUS + SMOTENC",.731),
    ("CatBoost","SMOTE",.757),
    ("CatBoost","Borderline-SMOTE",.709),
]
REPORT_FACTORS = [
    ("Pedestrian involvement", .045),
    ("Motorcycles involved", .040),
    ("Number of vehicles", .029),
]
REPORT_WEIGHTS = (20.38, 3.25, 1.00)
REPORT_CONFUSION = [[33, 31, 36], [9, 37, 53], [4, 15, 81]]

# Short plain-language explanations shown as "?" tooltips
HELP = {
    "recall": "Out of all REAL collisions of a severity level, the share the model correctly spotted. "
              "Averaged over the three levels, so the rare Fatal level counts as much as the common Slight one.",
    "f1": "One balanced score that treats Slight, Serious and Fatal equally, so the rare levels count as much "
          "as the common one. Higher is better.",
    "acc": "Share of all predictions that were exactly right. It can look high simply because most collisions "
           "are Slight.",
    "within": "Share of predictions that were exactly right or only one severity level away "
              "(e.g. said 'Serious', was 'Slight').",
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
    "Speed_x_Light": "Speed limit and light (combined)", "Surface_x_Weather": "Road surface and weather (combined)",
    "Hotspot_Cluster": "Location cluster",
}
# Predictors the notebook builds from other columns (Chapter 3.6.2). The Predict page does not ask for them: it computes them.
ENGINEERED_RAW = {"Speed_x_Light": ("speed_limit", "light_conditions"),
                  "Surface_x_Weather": ("road_surface_conditions", "weather_conditions"),
                  "Hotspot_Cluster": ("police_force", "urban_or_rural_area")}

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
# Visual language: road signage. Hazard-stripe bars, lane-marking dividers, modern geometric lettering, clear labels,
# square corners. Every colour is derived from the CURRENT text colour (currentColor) or is a translucent tint,
# so the same CSS looks right on Streamlit's light and dark themes.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');
:root{
  --accent:#F2A900; --accent2:#38A3D8; --warn:#F59E0B;
  --card:rgba(128,128,128,.07); --line:rgba(128,128,128,.30); --tint:rgba(242,169,0,.15);
  --shadow:rgba(0,0,0,.12);
  --road:rgba(128,128,128,.32); --amber-ink:#D99A00;
  --disp:'Sora','Segoe UI',Arial,sans-serif;
  --body:'Inter','Segoe UI',Arial,sans-serif;
  --label:'Inter','Segoe UI',Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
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
/* Background: soft amber / blue glows that drift, a fine grain and a dot grid that slide very slowly (70 s loop).
   Neutral grey dots + low-alpha grain, so it reads on both light and dark themes. Switched off by prefers-reduced-motion. */
.stApp{background-image:
         radial-gradient(closest-side, rgba(242,169,0,.16), transparent),
         radial-gradient(closest-side, rgba(56,163,216,.13), transparent),
         url("__NOISE__"),
         radial-gradient(rgba(128,128,128,.22) 1px, transparent 1.5px);
       background-size:980px 560px, 820px 520px, 160px 160px, 30px 30px;
       background-repeat:no-repeat, no-repeat, repeat, repeat;
       background-position:100% 0%, 0% 100%, 0 0, 0 0;
       background-attachment:fixed;
       animation:__BGANIM__;}
@keyframes bgdrift{
  0%  {background-position:100% 0%, 0% 100%, 0 0, 0 0;}
  50% {background-position:86% 14%, 12% 84%, 80px 80px, 15px 15px;}
  100%{background-position:100% 0%, 0% 100%, 160px 160px, 30px 30px;}}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stAppDeployButton,footer{display:none !important;}
.block-container{padding-top:5.2rem;padding-bottom:3rem;max-width:1440px;}
html{scroll-behavior:smooth;}
/* Two coordinated browser fonts, with local fallbacks if web fonts are blocked. */
html,body,.stApp{font-family:var(--body);}
[data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"] p,[data-testid="stRadio"] label,[data-testid="stCheckbox"] label,
[data-testid="stSelectbox"] input,[data-testid="stMultiSelect"] input,
[data-testid="stButton"] button p,[data-testid="stFormSubmitButton"] button p,
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stExpander"] summary p,[data-testid="stSidebarNavLink"]{
  font-family:var(--body);
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li{font-family:var(--body);line-height:1.62;}
[data-testid="stMarkdownContainer"] p>strong:only-child{
  font-family:var(--disp);font-size:1.05rem;font-weight:650;letter-spacing:-.018em;
}
[data-testid="stWidgetLabel"] p,[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{
  font-size:.93rem;font-weight:500;line-height:1.4;
}
[data-testid="stCaptionContainer"] p{font-family:var(--body);font-size:.86rem;line-height:1.45;}
[data-testid="stSelectbox"] [data-baseweb="select"] div,
[data-testid="stMultiSelect"] [data-baseweb="select"] div{font-family:var(--body);}
[data-testid="stMarkdownContainer"] code,[data-testid="stCode"]{font-family:var(--mono);}

h1,h2,h3,h4,[data-testid="stHeading"] h1,[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3,[data-testid="stHeading"] h4{
  font-family:var(--disp);font-weight:750;letter-spacing:-.035em;
}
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
.hero .hero-title{font-family:var(--disp);font-size:clamp(1.95rem,3.6vw,3.35rem);text-transform:none;
                  letter-spacing:-.045em;line-height:1.15;font-weight:800;text-wrap:balance;margin:16px 0 10px;padding:0;}
.hero p{font-size:1.05rem;margin:0;max-width:880px;line-height:1.65;opacity:.9;}
.tag{display:inline-block;font-family:var(--label);font-size:.7rem;letter-spacing:.14em;font-weight:600;color:#111;
     text-transform:uppercase;background:var(--accent);padding:4px 10px;border-radius:2px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px;}
.hchip{font-family:var(--label);font-size:.72rem;padding:5px 10px;border:1px solid rgba(242,169,0,.7);color:var(--amber-ink);
       border-radius:3px;}

/* Section headings: numbered road-sign plate + dashed lane line */
.sect{display:flex;align-items:center;gap:12px;margin:30px 0 4px;}
.sect .n{font-family:var(--label);font-size:.78rem;font-weight:700;background:var(--accent);color:#111;
         padding:5px 8px;border-radius:2px;line-height:1;}
.sect h3{margin:0;padding:0;font-family:var(--disp);font-size:clamp(1.25rem,2vw,1.65rem);font-weight:750;text-transform:none;
         letter-spacing:-.03em;line-height:1.25;}
.sect::after{content:"";flex:1;height:2px;background:repeating-linear-gradient(90deg,var(--line) 0 10px,transparent 10px 18px);}

/* Panels and metric blocks (square, lane-marked on the left) */
[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stAlert"],.glass,[data-testid="stExpander"]{
  background:var(--card);border:1px solid var(--line);border-radius:4px;
  transition:border-color .2s ease,background .2s ease;}
[data-testid="stMetric"]{padding:16px 18px;border-left:4px solid var(--accent);}
[data-testid="stMetricLabel"] p{font-family:var(--label);font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;opacity:.75;}
[data-testid="stMetricValue"]{font-family:var(--disp);font-size:2.3rem;font-weight:700;}
[data-testid="stPlotlyChart"]{padding:8px;}
[data-testid="stMetric"]:hover,.glass:hover{border-color:var(--accent);background:var(--tint);}
.glass{padding:18px 20px;height:100%;margin-bottom:1rem;border-left:4px solid var(--accent);}
.glass h4{margin:0 0 8px;font-family:var(--disp);font-size:1.15rem;text-transform:uppercase;letter-spacing:.03em;padding:0;}
.glass p{margin:0;font-size:.92rem;line-height:1.55;opacity:.9;}
.insight .lbl{font-family:var(--label);font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;opacity:.7;font-weight:600;}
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
.tbl thead th{background:var(--tint);font-family:var(--label);font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;}
.tbl tbody th{font-weight:600;}
.tbl tbody tr + tr th,.tbl tbody tr + tr td{border-top:1px solid var(--line);}
.tbl td.best{background:var(--tint);font-weight:700;box-shadow:inset 0 -2px 0 var(--accent);}
hr{border-color:var(--line);}
button:active{transform:scale(.98);}
[data-baseweb="select"] > div:hover{border-color:var(--accent) !important;}
button[data-baseweb="tab"] p{font-family:var(--label);font-size:.8rem;letter-spacing:.05em;text-transform:uppercase;}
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
.bar-row .val{font-family:var(--label);font-weight:600;font-variant-numeric:tabular-nums;}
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
[data-testid="stHeaderLogo"]{height:2.35rem;width:auto;max-width:210px;object-fit:contain;}
[data-testid="stTopNavLinkContainer"]{gap:2px;}
[data-testid="stTopNavLink"]{
  background:transparent !important;border-radius:0 !important;font-family:var(--label) !important;
  font-size:.9rem !important;font-weight:650 !important;letter-spacing:0;text-transform:none;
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
.scene-foot{padding:0 24px 14px;font-family:var(--label);font-size:.72rem;opacity:.55;letter-spacing:.04em;}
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
            font:700 11px/15px var(--label);text-align:center;opacity:0;animation:react 9s infinite;}
@keyframes react{0%,41%{opacity:0;transform:translateY(4px) scale(.6);}43%{opacity:1;transform:none;}70%{opacity:1;}74%,100%{opacity:0;}}
@keyframes swing{from{transform:rotate(-28deg);}to{transform:rotate(28deg);}}
@keyframes bob{from{transform:translateY(0);}to{transform:translateY(-1.5px);}}
@media(max-width:760px){.bld.hm{display:none;}}
@media(max-width:520px){.bld.hs{display:none;}}

/* "How to read" and "What it says" notes under every chart */
.howto,.takeaway{display:flex;gap:12px;align-items:baseline;padding:9px 14px;margin:6px 0 0;font-size:.9rem;line-height:1.5;
                 border-radius:4px;border:1px solid var(--line);background:var(--card);}
.howto b,.takeaway b{font-family:var(--label);font-size:.66rem;letter-spacing:.1em;text-transform:uppercase;white-space:nowrap;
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
.bestm .st span{font-family:var(--label);font-size:.68rem;letter-spacing:.06em;text-transform:uppercase;opacity:.7;}

/* Predict page: panel title, verdict card */
.pn-title{font-family:var(--label);font-size:.74rem;letter-spacing:.12em;text-transform:uppercase;font-weight:600;
          margin:2px 0 8px;display:flex;align-items:center;gap:8px;}
.pn-title::before{content:"";width:10px;height:10px;border-radius:2px;background:var(--accent);}
.verdict{display:grid;grid-template-columns:1.15fr 1fr;border:1px solid var(--line);border-left:6px solid var(--vc);
         border-radius:4px;background:var(--card);margin:0 0 14px;overflow:hidden;}
.verdict > div{padding:16px 20px;display:flex;flex-direction:column;gap:3px;}
.verdict > div + div{border-left:2px dashed var(--line);}
.v-lbl{font-family:var(--label);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;opacity:.7;font-weight:600;}
.v-big{font-family:var(--disp);font-size:3rem;font-weight:800;line-height:1;text-transform:uppercase;color:var(--vc);}
.v-num{font-family:var(--disp);font-size:3rem;font-weight:800;line-height:1;color:var(--lc);}
.v-sub{font-size:.88rem;opacity:.78;}
.bestm.alt{border-left-color:var(--line);background:var(--card);}
.bestm.alt .star{background:var(--line);color:inherit;}
.bestm .nm small{font-family:var(--label);font-size:.62rem;letter-spacing:.1em;font-weight:600;margin-left:8px;padding:2px 6px;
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

/* v5: key-point line (what to say), method flow strip (Chapter 3), compact tables */
.say{display:flex;gap:10px;align-items:flex-start;margin:4px 0 12px;padding:10px 14px;border-radius:4px;
     border:1px dashed var(--line);background:var(--card);font-size:.97rem;line-height:1.5;}
.say .ch{font-family:var(--label);font-size:.66rem;font-weight:700;letter-spacing:.08em;background:var(--accent);color:#111;
         padding:3px 7px;border-radius:2px;white-space:nowrap;margin-top:2px;}
.flow{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:6px 0 6px;}
.flow .st{position:relative;padding:12px 14px 12px;border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:4px;
          background:var(--card);animation:pop .65s cubic-bezier(.2,.9,.3,1.25) backwards;animation-delay:calc(var(--i) * .09s);}
.flow .st .ch{font-family:var(--label);font-size:.66rem;letter-spacing:.08em;font-weight:700;color:var(--amber-ink);display:block;margin-bottom:2px;}
.flow .st b{display:block;font-family:var(--disp);text-transform:uppercase;font-size:1.1rem;letter-spacing:.02em;margin-bottom:3px;}
.flow .st .t{font-size:.8rem;line-height:1.4;opacity:.86;display:block;}
.flow .st:not(:last-child)::after{content:"▶";position:absolute;right:-11px;top:50%;transform:translateY(-50%);font-size:.65rem;
          color:var(--accent);z-index:2;}
@media(max-width:1000px){.flow{grid-template-columns:repeat(2,1fr);}.flow .st::after{display:none;}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important;}
 .fill{width:var(--w) !important;}
 .veh.a{transform:translateX(-16px) rotate(-5deg);}
 .veh.b{transform:translateX(16px) rotate(5deg);}
 .badge.first{opacity:1;transform:translate(-50%,0);}}

/* Equal-size responsive metric cards. Deltas are semantic, not severity shares. */
.ai-kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:8px 0 18px;}
.ai-kpi{min-width:0;min-height:140px;display:flex;flex-direction:column;align-items:flex-start;justify-content:space-between;
        padding:14px 16px;border:1px solid var(--line);border-top:4px solid var(--kpi-accent,var(--accent));border-radius:6px;background:var(--card);
        box-shadow:0 3px 12px rgba(0,0,0,.045);}
.ai-kpi-label{font-family:var(--label);font-weight:600;font-size:.83rem;letter-spacing:0;text-transform:none;line-height:1.35;}
.ai-kpi-value{font-family:var(--disp);font-weight:800;font-size:clamp(1.45rem,2.3vw,2.3rem);letter-spacing:-.035em;line-height:1.15;margin:10px 0 9px;
              white-space:nowrap;font-variant-numeric:tabular-nums;}
.ai-kpi-bottom{min-height:45px;display:flex;flex-direction:column;align-items:flex-start;justify-content:flex-end;gap:6px;width:100%;}
.ai-kpi-note{font-size:.84rem;line-height:1.4;opacity:.86;}
.ai-delta{display:inline-flex;align-items:center;gap:4px;border-radius:999px;padding:4px 9px;font-size:.85rem;font-weight:700;
          line-height:1.15;font-variant-numeric:tabular-nums;white-space:nowrap;}
.ai-delta.up{background:#D1FAE5;color:#065F46;border:1px solid #6EE7B7;}
.ai-delta.down{background:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;}
.ai-delta.neutral{background:var(--card);color:inherit;border:1px solid var(--line);}
.ai-delta.fatal{background:#EF4444;color:#151515;border:1px solid #EF4444;}
.ai-delta.serious{background:#F59E0B;color:#151515;border:1px solid #F59E0B;}
.ai-delta.slight{background:#22B07D;color:#151515;border:1px solid #22B07D;}
/* Compact dashboard score strip, separate from filter-dependent collision KPIs. */
.ai-dash-model{display:grid;grid-template-columns:1.2fr 1fr 1fr;align-items:center;gap:16px;
  border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:6px;
  background:var(--card);padding:15px 18px;margin:0 0 18px;}
.ai-dash-model-stat{min-width:0;border-left:1px solid var(--line);padding-left:17px;}
.ai-dash-model-title{font:800 1.25rem var(--disp);margin-bottom:4px;}
.ai-dash-model-value{font:800 1.8rem var(--disp);font-variant-numeric:tabular-nums;line-height:1.1;}
.ai-dash-model-score{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:5px 0;}
@media(max-width:800px){.ai-dash-model{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;}
  .ai-dash-model-intro{grid-column:1/-1;}.ai-dash-model-stat{padding-left:0;border-left:0;}}
@media(max-width:420px){.ai-dash-model{grid-template-columns:1fr;}.ai-dash-model-stat{border-top:1px solid var(--line);padding-top:10px;}}
/* Dashboard risk chart legend is outside the Plotly canvas to avoid axis overlap. */
.ai-risk-legend{display:flex;justify-content:center;align-items:center;flex-wrap:wrap;gap:8px 20px;margin:6px 0 0;font-size:.85rem;}
.ai-risk-legend span{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;}
.ai-risk-legend i{display:inline-block;width:12px;height:12px;border-radius:2px;}
.ai-rule-strip{display:flex;flex-wrap:wrap;gap:7px;margin:.5rem 0 .65rem;align-items:center;}
.ai-rule-strip span{padding:6px 11px;border-radius:5px;border:1px solid var(--line);background:var(--card);font-size:.89rem;}
.ai-rule-strip b{font-variant-numeric:tabular-nums;}
@media(max-width:800px){.ai-kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;}.ai-kpi{min-height:132px;padding:12px;}}
@media(max-width:360px){.ai-kpi-grid{grid-template-columns:1fr;}.ai-kpi-value{font-size:2rem;}}

/* Model selection: one compact full-width score matrix, no nested chart cards. */
.ai-selection{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;padding:16px 18px;
              border:1px solid rgba(242,169,0,.55);border-left:5px solid var(--accent);border-radius:6px;background:var(--tint);margin:8px 0 12px;}
.ai-selection-name{font:700 clamp(1.4rem,2.4vw,1.95rem) var(--disp);letter-spacing:-.025em;line-height:1;}
.ai-selection-sub{font-size:.88rem;opacity:.82;margin-top:6px;}
.ai-selection-score{text-align:right;font:800 2rem var(--disp);color:var(--amber-ink);line-height:1;}
.ai-selection-score small{display:block;font:600 .72rem var(--label);letter-spacing:.02em;text-transform:uppercase;opacity:.8;margin-top:7px;}
.ai-selected-label{background:var(--accent);color:#111;border-radius:3px;font:.7rem var(--label);font-weight:700;letter-spacing:.07em;padding:4px 7px;vertical-align:middle;margin-left:10px;}
.ai-utility-top{display:flex;flex-wrap:wrap;align-items:center;gap:18px 26px;padding:10px 0 12px;font-size:.9rem;}
.ai-utility-top b{font-variant-numeric:tabular-nums;}
.ai-utility-top .ai-muted{opacity:.7;}
.ai-exp-wrap{width:100%;overflow-x:auto;margin:8px 0 10px;}
.ai-exp-table{width:100%;min-width:600px;border:1px solid var(--line);border-spacing:0;border-radius:6px;overflow:hidden;table-layout:fixed;
              font-variant-numeric:tabular-nums;}
.ai-exp-table th{font-family:var(--label);font-weight:700;text-align:left;font-size:.83rem;text-transform:none;letter-spacing:0;
                 padding:12px 14px;background:var(--card);line-height:1.3;}
.ai-exp-table th:first-child{width:28%;}
.ai-exp-table tbody th{font-family:var(--body);font-weight:600;font-size:.93rem;text-transform:none;letter-spacing:0;}
.ai-exp-table td{padding:9px 14px;border-top:1px solid var(--line);border-left:1px solid var(--line);vertical-align:middle;}
.ai-exp-table tbody th{border-top:1px solid var(--line);}
.ai-exp-table td.ai-winner{background:var(--tint);box-shadow:inset 0 0 0 2px var(--accent);}
.ai-exp-value{font-family:var(--disp);font-weight:700;display:flex;align-items:center;justify-content:space-between;font-size:1rem;line-height:1.3;}
.ai-exp-star{color:var(--amber-ink);font-size:1.05rem;}
.ai-exp-track{height:5px;border-radius:4px;background:var(--line);overflow:hidden;margin-top:7px;}
.ai-exp-fill{height:100%;border-radius:4px;background:var(--bar-color);}
/* Annotated heatmap: 90 small cells, no extra Plotly payloads or model loads. */
.ai-heat-wrap{width:100%;overflow-x:auto;margin:6px 0 10px;}
.ai-heat-table{width:100%;min-width:840px;border-spacing:0;border-collapse:separate;table-layout:fixed;
    border:1px solid var(--line);border-radius:6px;overflow:hidden;font-variant-numeric:tabular-nums;}
.ai-heat-table th,.ai-heat-table td{padding:10px 8px;text-align:center;line-height:1.25;}
.ai-heat-table thead th{background:var(--card);font-size:.82rem;font-weight:700;border-bottom:1px solid var(--line);}
.ai-heat-table thead .ai-heat-group{font-family:var(--label);font-size:.69rem;text-transform:uppercase;letter-spacing:.04em;}
.ai-heat-table .ai-heat-label{width:28%;text-align:left;padding-left:14px;}
.ai-heat-table tbody th{background:var(--card);font-size:.87rem;font-weight:600;white-space:nowrap;border-bottom:1px solid var(--line);}
.ai-heat-table tbody th small{display:block;font-size:.71rem;font-weight:500;opacity:.78;margin-top:3px;}
.ai-heat-table tbody td{font-family:var(--body);font-size:.93rem;font-weight:700;border:1px solid rgba(255,255,255,.12);}
.ai-heat-table .ai-heat-missing{background:var(--card);color:inherit;}
.ai-heat-table .ai-heat-start>*{border-top:3px solid var(--card);}
.ai-heat-table .ai-heat-selected>*{border-top:2px solid var(--accent)!important;border-bottom:2px solid var(--accent)!important;}
.ai-heat-table .ai-heat-selected th{background:var(--tint);border-left:3px solid var(--accent);color:var(--amber-ink);}
.ai-heat-table .ai-heat-selected td:last-child{border-right:3px solid var(--accent);}
.ai-heat-legend{display:flex;align-items:center;gap:6px 10px;flex-wrap:wrap;font-size:.78rem;margin:8px 0;}
.ai-heat-legend span{display:inline-flex;align-items:center;gap:5px;}
.ai-heat-legend i{display:inline-block;width:16px;height:13px;border-radius:2px;border:1px solid var(--line);}
.ai-method-note{padding:9px 12px;border-left:3px solid var(--accent);background:var(--card);font-size:.9rem;margin:8px 0;line-height:1.6;}
@media(max-width:650px){.ai-exp-table th,.ai-exp-table td{padding:8px 10px;}
.ai-selection-score{text-align:left;}.ai-selection{padding:12px;}.ai-utility-top{gap:7px 18px;}}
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


_NOISE_SVG = ("<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n' x='0' y='0' width='100%' height='100%'>"
              "<feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/>"
              "<feColorMatrix values='0 0 0 0 .5  0 0 0 0 .5  0 0 0 0 .5  0 0 0 .9 -.3'/></filter>"
              "<rect width='160' height='160' filter='url(#n)' opacity='.5'/></svg>")
_NOISE_URI = "data:image/svg+xml," + urllib.parse.quote(_NOISE_SVG)
BG_ANIMATE = os.getenv("ACCIDENTIQ_BG_ANIMATE", "1") != "0"  # Set to 0 on slower devices; collision animation stays.
st.markdown(CSS.replace("__ANIM__", page_anim_css()).replace("__NOISE__", _NOISE_URI)
            .replace("__BGANIM__", "bgdrift 70s linear infinite" if BG_ANIMATE else "none"), unsafe_allow_html=True)

def loader_html(title, sub=""):
    return ('<div class="loader"><div class="lroad"><span class="lcar">🚗</span></div>'
            f'<div class="loader-title">{html.escape(title)}</div><div class="loader-sub">{html.escape(sub)}</div></div>')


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
    """Transparent chart backgrounds and sizing; show() applies the selected app theme."""
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13),
        title=dict(text=fig.layout.title.text or "", font=dict(family="Sora, Segoe UI, Arial, sans-serif", size=16), x=0.02),
        margin=dict(l=14, r=14, t=56, b=14), legend=dict(orientation="h", y=-0.22, title=None),
    )
    fig.update_xaxes(gridcolor=NEUTRAL, zeroline=False)
    fig.update_yaxes(gridcolor=NEUTRAL, zeroline=False)
    fig.update_geos(bgcolor="rgba(0,0,0,0)", landcolor=NEUTRAL, showlakes=False, subunitcolor="rgba(128,128,128,.45)")
    return fig


_NEW_PLOTLY_API = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig, box=st):
    # Explicit chart template follows the app switch, independent of the deployment's native theme.
    light=theme_is_light()
    fg="#18202C" if light else "#F1F5F9"
    fig.update_layout(template="plotly_white" if light else "plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=fg), hoverlabel=dict(bgcolor="#FFFFFF" if light else "#20242B",font=dict(color=fg)))
    if _NEW_PLOTLY_API:
        box.plotly_chart(fig, width="stretch", theme=None)
    else:  # older Streamlit
        box.plotly_chart(fig, use_container_width=True, theme=None)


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
    """Poster-style wordmark: yellow Accident, black IQ in a yellow rounded badge."""
    # Use a small dark plate on either theme for the same contrast as the supplied poster.
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='374' height='82' viewBox='0 0 374 82' role='img' aria-label='AccidentIQ'>"
        "<rect width='374' height='82' rx='7' fill='#141414'/>"
        "<text x='9' y='61' font-family='Arial,Helvetica,sans-serif' font-size='59' font-weight='700' "
        "fill='#FFD43B' textLength='264' lengthAdjust='spacingAndGlyphs'>Accident</text>"
        "<rect x='281' y='6' width='84' height='70' rx='12' fill='#FFD43B'/>"
        "<text x='323' y='62' text-anchor='middle' font-family='Arial,Helvetica,sans-serif' font-size='55' "
        "font-weight='800' fill='#141414' textLength='61' lengthAdjust='spacingAndGlyphs'>IQ</text></svg>")


def logo_icon_svg():
    """Compact IQ mark when Streamlit collapses the wordmark on smaller screens."""
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='80' height='80' viewBox='0 0 80 80' role='img' aria-label='AccidentIQ'>"
        "<rect x='1' y='1' width='78' height='78' rx='13' fill='#FFD43B'/>"
        "<text x='40' y='61' text-anchor='middle' font-family='Arial,Helvetica,sans-serif' "
        "font-size='56' font-weight='800' fill='#141414' textLength='61' lengthAdjust='spacingAndGlyphs'>IQ</text></svg>")


def theme_is_light():
    """Custom appearance choice takes priority over the Streamlit/browser default."""
    mode=st.session_state.get("accidentiq_appearance")
    if mode in ("Light","Dark"):
        return mode=="Light"
    try:
        return st.context.theme.type == "light"
    except Exception:
        return False


def appearance_switch():
    """Page-independent switch; no changes to the server's global theme configuration."""
    st.session_state.setdefault("accidentiq_appearance","Light" if theme_is_light() else "Dark")
    left,right=st.columns([3,2],gap="small")
    with right:
        mode=st.radio("Appearance",["Light","Dark"],index=None,horizontal=True,
                      key="accidentiq_appearance")
    light=mode=="Light"
    # Explicit palettes ensure the app still switches when a deployment has a fixed native theme.
    bg,fg,surface,muted,line,amber=(
        ("#F8FAFC","#18202C","#FFFFFF","#EEF1F5","#CFD6DF","#8C5F00") if light else
        ("#141414","#F1F5F9","#20242B","#292E36","#424852","#FFD43B"))
    card="rgba(255,255,255,.80)" if light else "rgba(32,36,43,.76)"
    road="rgba(24,32,44,.20)" if light else "rgba(241,245,249,.17)"
    css=("""
    <style>
    :root{
      --ai-bg:BG;--ai-fg:FG;--ai-surface:SURFACE;--ai-muted:MUTED;--ai-line:LINE;
      --card:CARD;--line:LINE;--road:ROAD;--amber-ink:AMBER;
      --tint:rgba(242,169,0,.14);color-scheme:SCHEME;
    }
    .stApp{background-color:var(--ai-bg)!important;color:var(--ai-fg)!important;}
    [data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"]{
      background-color:transparent!important;color:var(--ai-fg)!important;
    }
    [data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stBottom"]{
      background-color:var(--ai-bg)!important;color:var(--ai-fg)!important;
    }
    [data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,[data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,[data-testid="stHeading"],
    [data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] p,
    [data-testid="stRadio"] label,[data-testid="stCheckbox"] label,
    [data-testid="stMetricLabel"],[data-testid="stMetricValue"],
    [data-testid="stExpander"] summary,[data-testid="stExpander"] summary p,
    [data-testid="stTopNavLink"],[data-testid="stSidebarNavLink"],
    [data-testid="stToolbar"] button,[data-testid="stHeader"] button{
      color:var(--ai-fg)!important;
    }
    [data-baseweb="select"] > div,[data-baseweb="input"] > div,
    [data-baseweb="textarea"],[data-baseweb="base-input"],[data-baseweb="input"] input,
    [data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,[data-testid="stTimeInput"] input,
    [data-testid="stTextArea"] textarea{
      background-color:var(--ai-surface)!important;color:var(--ai-fg)!important;
      border-color:var(--ai-line)!important;
    }
    [data-baseweb="select"] [data-testid="stMarkdownContainer"],
    [data-baseweb="select"] span,[data-baseweb="select"] svg,
    [data-baseweb="popover"] [role="option"]{
      color:var(--ai-fg)!important;
    }
    [data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"],
    [data-baseweb="popover"] [role="dialog"]{
      background-color:var(--ai-surface)!important;color:var(--ai-fg)!important;
    }
    [data-baseweb="popover"] [role="option"]:hover{background-color:var(--ai-muted)!important;}
    [data-testid="stButton"] button:not([kind="primary"]),
    [data-testid="stFormSubmitButton"] button:not([kind="primary"]),
    [data-testid="stDownloadButton"] button{
      background-color:var(--ai-surface)!important;color:var(--ai-fg)!important;border-color:var(--ai-line)!important;
    }
    [data-testid="stButton"] button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"]{
      background-color:#F2A900!important;color:#151515!important;border-color:#F2A900!important;
    }
    [data-testid="stButton"] button p,[data-testid="stFormSubmitButton"] button p{color:inherit!important;}
    [data-testid="stExpander"],[data-testid="stVerticalBlockBorderWrapper"] > div{
      border-color:var(--ai-line)!important;
    }
    </style>
    """.replace("BG",bg).replace("FG",fg).replace("SURFACE",surface).replace("MUTED",muted)
       .replace("LINE",line).replace("CARD",card).replace("ROAD",road).replace("AMBER",amber)
       .replace("SCHEME","light" if light else "dark"))
    st.markdown(css,unsafe_allow_html=True)


def brand_bar():
    """Put the brand (logo + name) into the top navigation bar itself instead of a second bar in the page."""
    from urllib.parse import quote
    uri = "data:image/svg+xml;utf8," + quote(logo_svg(theme_is_light()))
    icon_uri = "data:image/svg+xml;utf8," + quote(logo_icon_svg())
    try:
        st.logo(uri, icon_image=icon_uri, size="large", link=None)
    except Exception:  # very old Streamlit: no st.logo -> skip, the page still works
        pass


def data_settings():
    with st.expander("Data settings"):
        st.text_input("Folder with the CSV files exported from the notebook", key="folder")


# ================================================================= data
FILE_ACC = PRIMARY_ACC = "STATS19_Streamlit_Cleaned_500K.csv"
FILE_PRED = PRIMARY_PRED = "STATS19_Streamlit_Test_Predictions.csv"
FILE_RES = PRIMARY_RES = "STATS19_v6_All_Results.csv"
FILE_BAL = "STATS19_Balancing_Summary.csv"
FILE_IMP = "STATS19_Feature_Importance.csv"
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

# The published presentation summary works even without a data folder.
# Live features report missing exports only after the user opts in.


# The full dashboard frame is shared between sessions, not copied on every rerun.
# Treat all cache_resource frames as READ-ONLY; derived tables must be new objects.
LABEL_COLS = ("police_force", "weather_conditions", "light_conditions", "road_type",
              "urban_or_rural_area", "first_road_class", "road_surface_conditions")
DASH_COLS = ("collision_index", "collision_severity", "Hour", "day_of_week",
             "Year", "Month", "Weekend", "latitude", "longitude", "speed_limit") + LABEL_COLS
MAP_POINT_LIMIT = 2_000
MAP_HEAT_LIMIT = 10_000


@st.cache_data(max_entries=12, show_spinner=False)
def read(name, folder, stamp, clean=True):
    """Small notebook result tables only; large CSVs use projected reads below."""
    return csv_read(Path(folder) / name, low_memory=False,
                       usecols=(lambda c: not c.startswith("Unnamed")) if clean else None)


@st.cache_data(max_entries=4, show_spinner=False)
def read_json(name, folder, stamp):
    return json.loads((Path(folder) / name).read_text(encoding="utf-8"))


class ExportReadError(Exception):
    """Readable, file-specific notebook-export error."""


def csv_read(path, **kwargs):
    """Read CSV or gzip CSV, with a specific diagnostic rather than a redacted traceback."""
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ExportReadError(f"{Path(path).name}: empty CSV or no readable column header.") from exc
    except (pd.errors.ParserError, UnicodeError, OSError, EOFError, ValueError) as exc:
        raise ExportReadError(f"{Path(path).name}: could not read the CSV ({type(exc).__name__}). Re-export and replace the file.") from exc


@st.cache_data(max_entries=16, show_spinner=False)
def csv_export_issue(folder, name, version, required_columns=()):
    """Check a file signature, header and one row only; never load the full file here."""
    path = Path(folder) / name
    try:
        if path.stat().st_size == 0:
            return "is empty (0 bytes)"
        with path.open("rb") as file:
            prefix = file.read(256)
        if prefix.startswith(b"version https://git-lfs.github.com/spec/"):
            return "contains a Git LFS pointer instead of the actual CSV data"
        if not prefix.strip():
            # A whitespace-only prefix is not itself proof of an empty file.
            # Pandas below decides whether there is a real header and a data row.
            pass
        first = csv_read(path, nrows=1)
        missing = sorted(set(required_columns) - set(first.columns))
        if missing:
            return "has missing required column(s): " + ", ".join(missing)
        if first.empty:
            return "contains only a header and no data rows"
        if "Actual_Severity" in required_columns and not any(c.endswith("_Predicted") for c in first.columns):
            return "does not contain a predicted-severity column"
        return None
    except ExportReadError as exc:
        return str(exc).split(": ", 1)[-1]
    except OSError:
        return "cannot be opened"


def export_candidates(*names):
    """Prefer the original CSV, then the equivalent gzip-compressed export."""
    return tuple(candidate for name in names for candidate in (name, name + ".gz"))


def select_export(names, required_columns, description):
    """Find the first usable export, without masking missing or corrupt files."""
    problems = []
    for name in names:
        path = Path(folder) / name
        if not path.is_file():
            problems.append(f"{name}: not found")
            continue
        try:
            issue = csv_export_issue(folder, name, stamp(name), tuple(required_columns))
        except OSError:
            issue = "cannot be accessed"
        if issue:
            problems.append(f"{name}: {issue}")
            continue
        if problems and not name.endswith(".gz"):
            st.warning(f"Using {name} for {description} because the preferred export is unavailable. "
                       + ("The dashboard counts and predictor defaults reflect this alternative dataset; exported test metrics are unchanged."
                          if "150K" in name else "Verify it is the intended notebook export."))
        elif "150K" in name:
            st.warning(f"Using {name}, the older 150K collision export. Dashboard counts and predictor defaults reflect that dataset, not the 500K export.")
        return name
    st.error(f"Cannot load {description}. The application files exist in the repository, but the required CSV export is missing or invalid.")
    st.markdown("**Files checked:**")
    for problem in problems:
        st.markdown(f"- {problem}")
    st.info("Re-export the original file from your notebook, verify it has a header and data rows, then commit the actual CSV (or .csv.gz) to your GitHub data folder and reboot the app.")
    return None


OPTIONAL = [("bal", FILE_BAL), ("imp", FILE_IMP), ("floor", FILE_FLOOR),
            ("gap", FILE_GAP), ("fs", FILE_FS)]


def stamp(name):
    p = Path(folder) / name
    info = p.stat()
    return (info.st_mtime_ns, info.st_size)


def compact_csv(path, columns):
    """Project before parsing, narrow integer columns losslessly.
    Keep floating-point precision so prediction inputs, coordinates and metrics are unchanged.
    The string identifier is preserved exactly as written in the export.
    """
    df = csv_read(path, usecols=lambda c: c in columns, low_memory=False,
                     dtype={"collision_index": str} if "collision_index" in columns else None)
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def collision_frame(path, columns):
    df = compact_csv(path, set(columns) | {"collision_severity"})
    if "collision_severity" not in df or df.empty:
        raise ExportReadError(f"{Path(path).name}: no collision records or missing collision_severity.")
    severity = pd.to_numeric(df.pop("collision_severity"), errors="coerce")
    if not severity.isin([1, 2, 3]).all():
        raise ExportReadError(f"{Path(path).name}: invalid collision_severity values. Expected 1, 2 or 3.")
    df["Severity"] = severity.astype(int)
    df["Severity"] = pd.to_numeric(df["Severity"], downcast="integer")
    if "Hour" in df:
        df["Hour"] = pd.to_numeric(pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int), downcast="integer")
    return df


def compact_labels(series, col):
    # Map only unique codes, then retain categorical codes rather than one Python string per row.
    unique = series.dropna().unique()
    mapping = {v: code_label(col, v) for v in unique}
    return pd.Categorical(series.map(mapping).fillna("Unknown"))


@st.cache_resource(max_entries=1, show_spinner=False)
def dashboard_frame(folder, name, version):
    df = collision_frame(Path(folder) / name, DASH_COLS)
    df["collision_index"] = df["collision_index"].astype(str)
    df["Severity Label"] = pd.Categorical(df["Severity"].map(SEV_LABEL))
    df["Weekday"] = pd.Categorical(df["day_of_week"].map(DOW))
    for c in LABEL_COLS:
        if c in df:
            df[c + "_label"] = compact_labels(df[c], c)
    return df


@st.cache_resource(max_entries=1, show_spinner=False)
def prediction_records(folder, name, version):
    """Read only severity outcomes and the first-row model metadata.
    No timestamp parsing or collision-index merge: neither is used in the current pages.
    """
    path = Path(folder) / name
    header = csv_read(path, nrows=0).columns
    meta = csv_read(path, nrows=1, usecols=lambda c: c in {"Best_Model", "Best_Balancing"})
    cols = {c for c in header if c.endswith("_Predicted")} | {"Actual_Severity"}
    return compact_csv(path, cols), meta


@st.cache_data(max_entries=2, show_spinner=False)
def severity_distribution(folder, name, version):
    df = collision_frame(Path(folder) / name, ())
    return df["Severity"].value_counts(normalize=True)


@st.cache_data(max_entries=2, show_spinner=False)
def predictor_profile(folder, name, version, columns, categorical_columns=()):
    """Retain exact full-data widget defaults and cluster modes, not the feature dataframe."""
    fields = set(columns) | {"police_force", "urban_or_rural_area", "Hotspot_Cluster"}
    df = collision_frame(Path(folder) / name, fields)
    profile = {"features": {}, "rates": df["Severity"].value_counts(normalize=True),
               "clusters": {"area": {}, "force": {}, "all": float("nan")}}
    for c in fields:
        if c not in df:
            continue
        series = df[c].dropna()
        numeric = pd.api.types.is_numeric_dtype(series)
        categorical = c in CODE_LABELS or c in categorical_columns
        profile["features"][c] = {
            "binary": bool(numeric and series.isin([0, 1]).all()),
            "options": sorted(series.unique().tolist()) if categorical else [],
            "mode": series.mode().iloc[0] if len(series) and categorical else None,
            "median": df[c].median() if numeric else None,
        }
    if {"Hotspot_Cluster", "police_force"} <= set(df.columns):
        hc = df[[c for c in ("Hotspot_Cluster", "police_force", "urban_or_rural_area") if c in df]].dropna(subset=["Hotspot_Cluster"])
        if not hc.empty:
            mode = lambda x: float(x.mode().iloc[0])
            profile["clusters"]["all"] = mode(hc["Hotspot_Cluster"])
            profile["clusters"]["force"] = hc.groupby("police_force")["Hotspot_Cluster"].agg(mode).to_dict()
            if "urban_or_rural_area" in hc:
                profile["clusters"]["area"] = hc.groupby(["police_force", "urban_or_rural_area"])["Hotspot_Cluster"].agg(mode).to_dict()
    return profile


def has(col):
    return col in acc.columns


def init_page(page):
    """Fail gracefully when a required export is corrupted or missing."""
    try:
        return _init_page(page)
    except ExportReadError as exc:
        st.error(str(exc))
        st.info("Replace that file with the original complete notebook export and reboot the app. No statistics or predictions have been fabricated.")
        return False


def _init_page(page):
    """Prepare only what the requested page uses; model weights are Predict-only."""
    global data, SETTINGS, acc, pred, res, imp, T, CT, MODELS, ACC_FLOOR, SERIOUS_FLOOR
    global UTILITY_MODE, UTIL_ALPHA, UTIL_BETA, RULE_ALL, BESTM, best_model, best_method
    global pb, pcv, SHARE_SLIGHT, BASE_ACC, BASE_F1, BASE_RECALL, YEARS, severity_rates
    global FILE_ACC, FILE_PRED, FILE_RES
    FILE_ACC = select_export(export_candidates(PRIMARY_ACC, "STATS19_Streamlit_Cleaned_150K.csv"),
                             ("collision_index", "collision_severity", "Hour", "day_of_week"), "collision dataset")
    if FILE_ACC is None:
        return False
    FILE_PRED = select_export(export_candidates(PRIMARY_PRED), ("Actual_Severity",), "test predictions")
    if FILE_PRED is None:
        return False
    FILE_RES = select_export(export_candidates(PRIMARY_RES, "STATS19_All_15_Experiments.csv"),
                             ("Set", "Rule", "Model", "Method", "Accuracy", "Macro_F1", "Fatal_recall", "Serious_recall", "Fatal_precision"),
                             "research results")
    if FILE_RES is None:
        return False
    data = {}
    with loading("Reading notebook exports…", "Loading only the data needed for this page"):
        res = read(FILE_RES, folder, stamp(FILE_RES))
        pred, meta = prediction_records(folder, FILE_PRED, stamp(FILE_PRED))
        SETTINGS = {}
        if (Path(folder) / SETTINGS_FILE).exists():
            try:
                SETTINGS = read_json(SETTINGS_FILE, folder, stamp(SETTINGS_FILE))
            except Exception:
                pass
        if page == "dashboard":
            acc = dashboard_frame(folder, FILE_ACC, stamp(FILE_ACC))
            YEARS = (int(acc["Year"].min()), int(acc["Year"].max())) if has("Year") else SETTINGS.get("years", ["?", "?"])
        elif page == "model":
            severity_rates = severity_distribution(folder, FILE_ACC, stamp(FILE_ACC))
            for key, name in OPTIONAL:
                for candidate in export_candidates(name):
                    if not (Path(folder) / candidate).is_file():
                        continue
                    issue = csv_export_issue(folder, candidate, stamp(candidate))
                    if issue:
                        st.warning(f"Optional export {candidate}: {issue}. Skipping this evidence file.")
                        continue
                    try:
                        data[key] = read(candidate, folder, stamp(candidate), clean=(key != "bal"))
                        break
                    except ExportReadError as exc:
                        st.warning(str(exc))
        imp = data.get("imp")
        if pred.empty:
            st.error("The test-predictions export is empty. Re-export it from the notebook.")
            return False
    # ---- model scores: 3 models x 5 balancing options x (cross-validation, test) x (default, tuned decision rule)
    T = res[(res["Set"] == TES) & (res["Rule"] == "Tuned")]          # test set, tuned rule
    CT = res[(res["Set"] == CVS) & (res["Rule"] == "Tuned")]         # out-of-fold (training only), tuned rule
    MODELS = [m for m in MODEL_ORDER if m in set(CT["Model"])]       # exclude unrelated exported experiments
    T, CT = T[T["Model"].isin(MODELS)], CT[CT["Model"].isin(MODELS)]
    if CT.empty or T.empty:
        st.error("The research export does not contain tuned training and test results for the three project algorithms. Re-export the final notebook results.")
        return False


    # Selection rule: read from the exported settings. New notebook: highest out-of-fold UTILITY (no accuracy floor).
    # Older notebooks: accuracy and Serious-recall floors, then the highest Fatal recall.
    _rule0 = (SETTINGS.get("decision_rule") or {}) if isinstance(SETTINGS, dict) else {}
    ACC_FLOOR = _num(_rule0.get("accuracy_floor"))
    SERIOUS_FLOOR = _num(_rule0.get("serious_recall_floor"))
    UTILITY_MODE = ("Utility" in CT.columns) and ACC_FLOOR is None
    UTIL_ALPHA = _num(_rule0.get("utility_alpha"), 0.5)
    UTIL_BETA = _num(_rule0.get("fatal_beta"), 2.0)
    if not UTILITY_MODE:
        ACC_FLOOR = 0.70 if ACC_FLOOR is None else ACC_FLOOR
        SERIOUS_FLOOR = 0.25 if SERIOUS_FLOOR is None else SERIOUS_FLOOR


    RULE_ALL = rule_table(CT)
    _chosen = (SETTINGS.get("balancing_chosen_per_model") or {}) if isinstance(SETTINGS, dict) else {}
    BESTM = {}
    for n in MODELS:                                  # the option the notebook reported for each model; else the best by the rule
        _m = _chosen.get(n)
        BESTM[n] = _m if (_m is not None and ((CT["Model"] == n) & (CT["Method"] == _m)).any()) else RULE_ALL[RULE_ALL["Model"] == n].iloc[0]["Method"]

    # ---- over-fitting check (CV vs test): use the exported file if there is one, otherwise work it out from the results table
    if page == "model" and data.get("gap") is None:
        _g = []
        for _n in MODELS:
            _cv = res[(res["Set"] == CVS) & (res["Rule"] != "Tuned") & (res["Model"] == _n) & (res["Method"] == BESTM[_n])]
            _te = res[(res["Set"] == TES) & (res["Rule"] != "Tuned") & (res["Model"] == _n) & (res["Method"] == BESTM[_n])]
            if len(_cv) and len(_te):
                _g.append({"Model": _n, "CV accuracy": _cv.iloc[0]["Accuracy"], "Test accuracy (default rule)": _te.iloc[0]["Accuracy"],
                           "CV F1 (macro)": _cv.iloc[0]["Macro_F1"], "Test F1 (macro, default rule)": _te.iloc[0]["Macro_F1"],
                           "F1 gap (CV - test)": _cv.iloc[0]["Macro_F1"] - _te.iloc[0]["Macro_F1"]})
        if _g:
            data["gap"] = pd.DataFrame(_g)

    best_model = str(meta["Best_Model"].iloc[0]) if "Best_Model" in meta else RULE_ALL.iloc[0]["Model"]
    best_method = str(meta["Best_Balancing"].iloc[0]) if "Best_Balancing" in meta else BESTM.get(best_model, "")


    if page in ("predict", "model") and (best_model.strip().casefold() != "catboost" or best_method.strip().casefold() != "no balancing"):
        st.error("The current exported final model does not match the FYP-selected CatBoost (no balancing). "
                 "Re-export the final CatBoost model, test predictions, and model settings together from your notebook. "
                 "The app will not relabel another trained model as CatBoost.")
        return False

    if T[(T["Model"] == best_model) & (T["Method"] == best_method)].empty or CT[(CT["Model"] == best_model) & (CT["Method"] == best_method)].empty:
        st.error("The final model metadata and experiment results do not match. Re-export them together.")
        return False
    pb = pick_row(T, best_model, best_method)         # FINAL model on the unseen test set
    pcv = pick_row(CT, best_model, best_method)       # FINAL model on the out-of-fold training data

    # what "always guess Slight" would score (the honest baseline for every headline number)
    SHARE_SLIGHT = float((pred["Actual_Severity"] == 3).mean())
    BASE_ACC = SHARE_SLIGHT
    BASE_F1 = (2 * SHARE_SLIGHT / (1 + SHARE_SLIGHT)) / 3
    BASE_RECALL = 1 / 3
    return True


def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def rule_table(df):
    """All combinations in `df`, ordered by the selection rule (best first). 'Eligible' is only used by the older floors rule."""
    d = df.copy()
    for c_ in ("Accuracy", "Serious_recall", "Fatal_recall", "Macro_F1", "Fatal_precision", "Utility", "MCC"):
        if c_ in d.columns:
            d[c_] = pd.to_numeric(d[c_], errors="coerce")
    if UTILITY_MODE:
        d["Eligible"] = True
        keys = [c_ for c_ in ("Utility", "Macro_F1", "Fatal_recall") if c_ in d.columns]
        return d.sort_values(keys, ascending=False).reset_index(drop=True)
    d["Eligible"] = (d["Accuracy"] >= ACC_FLOOR - 1e-9) & (d["Serious_recall"] >= SERIOUS_FLOOR - 1e-9)
    return d.sort_values(["Eligible", "Fatal_recall", "Macro_F1", "Fatal_precision"], ascending=False).reset_index(drop=True)


def pick_row(df, model, method):
    r = df[(df["Model"] == model) & (df["Method"] == method)]
    if r.empty:
        r = df[df["Model"] == model].sort_values("Selection").tail(1)
    return r.iloc[0]


def score_bars(classes, proba, base, top):
    """Animated score bars; the thin mark shows the full-data severity share."""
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
            + ". They are created by the notebook (section 14 exports them for the final model).", warn=True)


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


@st.cache_resource
def model_slot():
    """One model per process, protected during selection and inference."""
    return {"lock": threading.RLock(), "key": None, "pipe": None}


def load_model_file(folder, file, version):
    import joblib
    slot = model_slot()
    key = (str(Path(folder).resolve()), file, version)
    with slot["lock"]:
        if slot["key"] != key or slot["pipe"] is None:
            # Drop the old model before deserializing a new one.
            slot["pipe"], slot["key"] = None, None
            gc.collect()
            for d in (Path(folder), HERE):
                if str(d) not in sys.path:
                    sys.path.insert(0, str(d))
            pipe = joblib.load(Path(folder) / file)
            _patch_old_imputers(pipe)
            slot["pipe"], slot["key"] = pipe, key
        return slot["pipe"]


def load_for_page():
    gone = missing_files([SETTINGS_FILE])
    if not any((Path(folder)/n).is_file() for n in (MODEL_FILE, "STATS19_Model_CatBoost.joblib")):
        gone.append(MODEL_FILE)
    if gone:
        need_files(gone, "This page")
        return None
    try:
        return read_json(SETTINGS_FILE, folder, stamp(SETTINGS_FILE))
    except Exception as e:
        st.error(f"Could not read model settings: {type(e).__name__}: {e}")
        return None

def safe_attr(obj, name, default=None):
    try:
        return getattr(obj,name,default)
    except Exception:
        return default


def model_columns(pipe, settings):
    """Find the fitted preprocessing input columns, keeping their exact training order."""
    for _,node in fitted_model_nodes(pipe):
        named=safe_attr(node,"named_steps",{})
        try:
            step=named.get("prep") if hasattr(named,"get") else None
        except Exception:
            step=None
        cols=safe_attr(step,"feature_names_in_")
        if cols is not None:
            return list(cols)
        # A fitted Pipeline's feature_names_in_ describes the original inputs.
        if safe_attr(node,"steps"):
            cols=safe_attr(node,"feature_names_in_")
            if cols is not None:
                return list(cols)
    cols=settings.get("features")
    if cols is not None and len(cols):
        return list(cols)
    raise ValueError("The saved model settings do not contain the trained feature list.")


def model_classes(pipe):
    """Prefer the outer decision wrapper's class order; fall back to the fitted pipeline."""
    for _,node in fitted_model_nodes(pipe):
        classes=safe_attr(node,"classes_")
        if classes is not None:
            return [int(c) for c in classes]
    raise ValueError("No fitted severity classes were found in the exported model.")


def time_values(when, hour):
    dow = ((when.weekday() + 1) % 7) + 1                 # STATS19: 1 = Sunday ... 7 = Saturday
    return {"Hour": float(hour), "Day": float(when.day), "Month": float(when.month), "day_of_week": float(dow),
            "Day_of_Week": float(dow), "Weekend": float(dow in (1, 7)), "Peak_Hour": float(hour in RUSH_HOURS)}


def light_code(when, hour):
    """Rough daylight for Great Britain from the date and hour: 1 = daylight, 4 = darkness with street lights."""
    doy = when.timetuple().tm_yday
    day_len = 11.95 + 4.85 * math.cos(2 * math.pi * (doy - 172) / 365)
    return 1.0 if (12 - day_len / 2) <= hour + 0.5 < (12 + day_len / 2) else 4.0


def cluster_lookup(folder, stamp):
    # Exact modes derived from the full original dataset, stored in the compact profile.
    return predict_profile["clusters"]

def derived_values(r):
    """The predictors the notebook builds from other columns (Chapter 3.6.2), computed the same way."""
    d = {}
    if "speed_limit" in r and "light_conditions" in r:
        d["Speed_x_Light"] = r["speed_limit"] * 10 + r["light_conditions"]
    if "road_surface_conditions" in r and "weather_conditions" in r:
        d["Surface_x_Weather"] = r["road_surface_conditions"] * 10 + r["weather_conditions"]
    pf = r.get("police_force")
    if pf is not None and not (isinstance(pf, float) and math.isnan(pf)):
        lk = cluster_lookup(folder, (Path(folder) / FILE_ACC).stat().st_mtime)
        d["Hotspot_Cluster"] = lk["area"].get((pf, r.get("urban_or_rural_area")), lk["force"].get(pf, lk["all"]))
    return d


def ui_columns(cols):
    """The model's predictors plus the plain inputs the engineered predictors are built from."""
    extra = []
    for f_, raw in ENGINEERED_RAW.items():
        if f_ in cols:
            extra += [r_ for r_ in raw if r_ not in cols and r_ not in extra]
    return list(cols) + extra


def build_frame(cols, base_vals, times):
    """One input row per (date, hour, overrides), built like the training data. Anything the page does not set is
    left empty, and the model's own imputer fills it exactly as in training."""
    rows = []
    for when, hour, over in times:
        r = {**base_vals, **time_values(when, hour), **over}
        r = {**r, **derived_values(r)}
        rows.append({c: r.get(c, np.nan) for c in cols})
    return pd.DataFrame(rows, columns=cols).astype(float)


def feature_widgets(prefix, cols, settings, skip=()):
    """One widget per model predictor that is not date or hour. Returns {predictor: value}."""
    cat_opts = settings.get("categorical_options", {})
    ranges = settings.get("numeric_ranges", {})
    features = predict_profile["features"]
    binary = set(settings.get("binary_features") or [c for c in cols if c in features and c not in INT_WIDGETS
                                                      and c != "speed_limit" and c not in ENGINEERED_RAW
                                                      and features[c]["binary"]])
    vals = {}
    todo = [f for f in cols if f not in TIME_FEATS and f not in skip and f not in ENGINEERED_RAW]
    ordered_groups = sorted(GROUPS, key=lambda pair: (pair[0] != "Who is involved",))
    groups = [(t, [f for f in fs if f in todo]) for t, fs in ordered_groups]
    groups.append(("Other details", [f for f in todo if all(f not in fs for _, fs in GROUPS)]))
    shown = [(t_, fs) for t_, fs in groups if fs]
    if not shown:
        return vals
    tab_boxes = st.tabs([GROUP_TAB.get(t_, t_) for t_, _ in shown])
    for tab_box, (title, feats) in zip(tab_boxes, shown):
        with tab_box:
            for f in feats:
                key, label = f"{prefix}_{f}", fname(f)
                if f in cat_opts or (f in features and f not in INT_WIDGETS and f != "speed_limit" and f not in binary
                                     and f in CODE_LABELS):
                    opts = [int(v) if float(v).is_integer() else float(v) for v in
                            (cat_opts.get(f) or features.get(f, {}).get("options", []))]
                    opts = sorted(opts, key=lambda v, f=f: code_label(f, v)) if f == "police_force" else sorted(opts)
                    mode = features.get(f, {}).get("mode")
                    if mode is None:
                        mode = opts[0]
                    idx = opts.index(int(mode)) if int(mode) in opts else 0
                    vals[f] = float(st.selectbox(label, opts, index=idx, key=key,
                                                 format_func=lambda v, f=f: code_label(f, v)))
                elif f == "speed_limit":
                    vals[f] = float(st.selectbox(label + " (mph)", SPEED_LIMITS, index=1, key=key))
                elif f in INT_WIDGETS:
                    lo, hi, dflt = INT_WIDGETS[f]
                    med = ranges.get(f, {}).get("median", features.get(f, {}).get("median"))
                    if med is not None and lo <= med <= hi and f.endswith("_age"):
                        dflt = int(round(med))
                    vals[f] = float(st.number_input(label, lo, hi, dflt, step=1, key=key))
                elif f in binary:
                    vals[f] = float(st.checkbox(label, key=key))
                else:
                    r_ = ranges.get(f, {})
                    vals[f] = float(st.number_input(label, value=float(r_.get("median", features.get(f, {}).get("median", 0.0))), key=key))
    if "youngest_driver_age" in vals and "oldest_driver_age" in vals and vals["youngest_driver_age"] > vals["oldest_driver_age"]:
        st.warning("The youngest driver cannot be older than the oldest driver; the model will still score it.")
    return vals


def base_rates(classes):
    base = predict_profile["rates"].reindex(classes).fillna(0)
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
    if not {"latitude", "longitude"} <= set(df.columns):
        st.info("The data export does not contain map coordinates.")
        return
    valid = df["latitude"].between(*GB_LAT) & df["longitude"].between(*GB_LON)
    d = df.loc[valid, ["latitude", "longitude", "Severity Label"]]
    if d.empty:
        st.info("No collisions with a map position match these filters.")
        return
    center, zoom = map_view(d)
    total = len(d)
    limit = MAP_HEAT_LIMIT if mode == "Heat map" else MAP_POINT_LIMIT
    if total > limit:
        d = d.sample(limit, random_state=1)
    if mode == "Heat map":
        kw = dict(lat="latitude", lon="longitude", radius=9, center=center, zoom=zoom,
                  color_continuous_scale=[[0, "rgba(242,169,0,0)"], [0.4, ACCENT], [0.75, ORANGE], [1, RED]])
        fn = getattr(px, "density_map", None)
        fig = (fn(d, map_style="carto-positron", **kw) if fn else px.density_mapbox(d, mapbox_style="carto-positron", **kw))
        fig.update_coloraxes(showscale=False)
    else:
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
    st.caption(f"Map shows {len(d):,} of {total:,} matching collisions with valid coordinates."
               + (" Random visualization sample; all statistics use the full filtered data." if len(d) < total else ""))


SEV_CODE = {v: k for k, v in SEV_LABEL.items()}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Bar chart dimensions named in Chapter 3 (road type, light conditions, speed limit) plus weather
BAR_DIMS = {"Road type": "road_type_label", "Light conditions": "light_conditions_label",
            "Speed limit": "speed_limit", "Weather": "weather_conditions_label"}


def severity_pie(df, height=320):
    """Pie chart: proportion of each severity class. The legend says what each level means."""
    cnt = df["Severity Label"].value_counts().reindex(SEV_ORDER).fillna(0)
    names = [f"{k} {v / max(cnt.sum(), 1):.1%}" for k, v in cnt.items()]
    fig = px.pie(names=names, values=cnt.values, hole=0.55, color=names,
                 color_discrete_map={n: SEV_COLOR[k] for n, k in zip(names, cnt.index)})
    fig.update_traces(textinfo="none", sort=False, direction="clockwise",
                      hovertemplate="%{label}<br>%{value:,.0f} collisions<extra></extra>")
    fig.add_annotation(text=f"<b>{int(cnt.sum()):,}</b><br>collisions", showarrow=False, font=dict(size=14))
    fig = style(fig, height)
    fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top", title=None),
                      margin=dict(l=14, r=14, t=34, b=50))
    return fig


def category_table(df, label, min_n=100):
    """Fatal share, Serious share, number of collisions and their sum for every group of one condition."""
    col = BAR_DIMS[label]
    d = df[[col, "Severity"]].dropna().copy()
    if col == "speed_limit":
        d = d[d[col] > 0]
        d["Group"] = pd.Categorical(d[col].map(lambda x: f"{int(x)} mph"))
    else:
        d["Group"] = d[col].astype("category")
        d = d[d["Group"] != "Unknown"]
    d["Fatal"] = d["Severity"] == 1
    d["Serious"] = d["Severity"] == 2
    tab = d.groupby("Group", observed=True).agg(Fatal=("Fatal", "mean"), Serious=("Serious", "mean"), n=("Fatal", "size"))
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
    # Reserve space for the x-axis tick labels, and grow for crowded categories.
    # The labelled colour key is rendered outside the canvas by the Dashboard.
    fig = style(fig, max(height or 300, 112 + 30 * len(tab)))
    fig.update_layout(showlegend=False, margin=dict(l=14, r=30, t=38, b=40))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig, tab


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
    d = df[[by, "Severity"]].dropna(subset=[by])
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
                            .value_counts().loc[lambda counts: counts > 0].index.tolist())
            weather_sel = c2.multiselect("Weather", weather_opts, placeholder="All weather")
        hours = c3.slider("Hour of day", 0, 23, (0, 23), help="0 = midnight, 17 = 5 pm")
        days = c4.selectbox("Days", ["All days", "Weekdays", "Weekends"])
        if has("Year") and YEARS[0] < YEARS[1]:
            yrs = c5.slider("Year", YEARS[0], YEARS[1], (YEARS[0], YEARS[1]))
        st.caption("Leave a filter empty to include everything. Live severity cards, comparison, map and trend follow these filters.")
    # Combine filters into one boolean mask: no repeated full-frame copies.
    mask = acc["Hour"].between(hours[0], hours[1])
    if forces_sel:
        mask &= acc["police_force_label"].isin(forces_sel)
    if weather_sel:
        mask &= acc["weather_conditions_label"].isin(weather_sel)
    if days == "Weekdays" and has("Weekend"):
        mask &= acc["Weekend"] == 0
    elif days == "Weekends" and has("Weekend"):
        mask &= acc["Weekend"] == 1
    if yrs:
        mask &= acc["Year"].between(yrs[0], yrs[1])
    f = acc if mask.all() else acc.loc[mask]

    if f.empty:
        st.warning("No collisions match these filters. Try removing one.")
        return None
    if len(f) < 100:
        st.warning(f"Only {len(f):,} matching collisions, so treat the percentages as rough.")
    return f


def _panel(parent, height=None):
    """Bordered box (same look for every chart). A fixed height makes the two boxes of a row end at the same line."""
    try:
        return parent.container(border=True, height=height) if height else parent.container(border=True)
    except TypeError:                                   # older Streamlit: no height argument
        return parent.container(border=True)


def panel_pair(widths, height=None):
    a, b = st.columns(widths, gap="large")
    return _panel(a, height), _panel(b, height)


def key_point(text, ch=None):
    """One plain sentence under a heading (the thing to say), with the Chapter 3 section it belongs to."""
    tag = f'<span class="ch">Ch. {html.escape(ch)}</span>' if ch else ""
    st.markdown(f'<div class="say">{tag}<span>{text}</span></div>', unsafe_allow_html=True)




def report_severity_chart():
    fig = go.Figure(go.Pie(labels=list(REPORT_COUNTS), values=list(REPORT_COUNTS.values()),
                          hole=.62, sort=False, direction="clockwise",
                          marker=dict(colors=[SEV_COLOR[k] for k in REPORT_COUNTS]),
                          textinfo="percent", textposition="inside",
                          hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
    fig.add_annotation(x=.5, y=.5, text="<b>500,000</b><br>Collisions", showarrow=False, font=dict(size=17))
    style(fig, 320)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-.05),
                      margin=dict(l=15, r=15, t=15, b=54))
    return fig


def report_factors_chart():
    rows = pd.DataFrame(REPORT_FACTORS, columns=["Predictor", "Importance"])
    fig = go.Figure(go.Bar(x=rows["Importance"], y=rows["Predictor"],
                          orientation="h", marker_color=[ACCENT, CYAN, CYAN],
                          text=[f"{v:.3f}" for v in rows["Importance"]], textposition="outside",
                          hovertemplate="%{y}<br>Approx. macro F1 decrease: %{x:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None, automargin=True)
    fig.update_xaxes(title="Decrease in macro F1 when shuffled", range=[0,.055], tickformat=".3f")
    fig.update_layout(showlegend=False)
    return style(fig, 320)


def dashboard_source():
    """Prefer the live 500K dataset. If it fails, try another real export; never invent records."""
    required = ("collision_index", "collision_severity", "Hour", "day_of_week")
    issues = []
    for name in export_candidates(PRIMARY_ACC, "STATS19_Streamlit_Cleaned_150K.csv"):
        path = Path(folder) / name
        if not path.is_file():
            issues.append(f"{name}: not found")
            continue
        try:
            version = stamp(name)
            problem = csv_export_issue(folder, name, version, required)
            if problem:
                issues.append(f"{name}: {problem}")
                continue
            frame = dashboard_frame(folder, name, version)
            return name, frame, issues
        except (ExportReadError, OSError) as exc:
            issues.append(f"{name}: could not be loaded ({type(exc).__name__})")
    return None, None, issues


def delta_badge(text, direction="neutral"):
    """Deltas use arrows; severity shares use their colour without an arrow."""
    direction = direction if direction in ("up", "down", "neutral","fatal","serious","slight") else "neutral"
    arrow = {"up":"↑ ", "down":"↓ "}.get(direction,"")
    return f'<span class="ai-delta {direction}">{html.escape(arrow+str(text))}</span>' if text else ""


def metric_cards(items):
    """Uniform cards; items use label, value, badge, direction, note, optional accent."""
    cards=[]
    for label,value,badge,direction,note,accent in items:
        color=accent if accent in (ACCENT,RED,ORANGE,GREEN,CYAN) else ACCENT
        cards.append(
            f'<div class="ai-kpi" style="--kpi-accent:{color}">'
            f'<div class="ai-kpi-label">{html.escape(str(label))}</div>'
            f'<div class="ai-kpi-value">{html.escape(str(value))}</div>'
            f'<div class="ai-kpi-bottom">{delta_badge(badge,direction)}'
            f'<span class="ai-kpi-note">{html.escape(str(note))}</span></div></div>')
    st.markdown('<div class="ai-kpi-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)


def severity_kpis(counts, total, report=False):
    total=int(total)
    cards=[("Total collisions" if report else "Matching collisions",f"{total:,}","","neutral",
            "Reported study total" if report else "Current filter selection",ACCENT)]
    for label in ("Fatal","Serious","Slight"):
        count=int(counts.get(label,0))
        cards.append((label,f"{count:,}",f"{count/max(total,1):.2%}",label.lower(),"Share of collisions",SEV_COLOR[label]))
    metric_cards(cards)


def dashboard_model_performance():
    """Fixed, reported test-set performance; never recomputed from dashboard filters."""
    accuracy=next(a for m,b,a in REPORT_ACCURACY_ROWS if (m,b)==("CatBoost","No balancing"))
    macro=next(t for m,b,_,t in REPORT_TEST_ROWS if (m,b)==("CatBoost","No balancing"))
    st.markdown(
        '<div class="ai-dash-model">'
        '<div class="ai-dash-model-intro"><div class="ai-kpi-label">Final model performance</div>'
        '<div class="ai-dash-model-title">CatBoost · No balancing</div>'
        '<div class="ai-kpi-note">100,000 unseen test collisions · Reported results, independent of filters</div></div>'
        '<div class="ai-dash-model-stat"><div class="ai-kpi-label">Test accuracy</div>'
        f'<div class="ai-dash-model-score"><span class="ai-dash-model-value">{accuracy:.1%}</span>{delta_badge("−9.2 pp","down")}</div>'
        '<div class="ai-kpi-note">Always-Slight baseline: 82.3%</div></div>'
        '<div class="ai-dash-model-stat"><div class="ai-kpi-label">Test macro F1</div>'
        f'<div class="ai-dash-model-score"><span class="ai-dash-model-value">{macro:.3f}</span>{delta_badge("+0.139","up")}</div>'
        '<div class="ai-kpi-note">Always-Slight baseline: 0.301 · higher is better</div></div></div>',
        unsafe_allow_html=True)


def overview():
    """The original animated dashboard layout, with live charts open by default."""
    with keyed("page_overview"):
        hero("Dashboard", "Explore UK road collisions",
             "Explore how severe collisions are, which conditions are associated with higher severity, and where and when collisions occur.",
             chips=["UK STATS19 · Great Britain","2006–2025 study period","Fatal · Serious · Slight"],
             extra=scene_html())
        with loading("Loading collision dashboard…", "Preparing the interactive charts"):
            name, frame, issues = dashboard_source()
        if name is None:
            reported_dashboard(issues)
        else:
            live_dashboard(name, frame)


def reported_dashboard(issues):
    """Keep the presentation usable when an actual CSV is missing or unreadable."""
    st.warning("Live collision records are unavailable. Displaying the documented FYP study summary; the interactive map and filters require a valid dataset.")
    severity_kpis(REPORT_COUNTS, sum(REPORT_COUNTS.values()), report=True)
    dashboard_model_performance()
    section("Severity distribution and key factors", None, n="1")
    left,right=panel_pair([1,1])
    with left:
        st.markdown("**Collision severity distribution**")
        show(report_severity_chart())
        st.caption("Observed study totals: 500,000 collisions. Source: thesis and exhibition poster.")
    with right:
        st.markdown("**Top 3 severity predictors**")
        show(report_factors_chart())
        st.caption("Reported CatBoost permutation importance; importance is not causation.")
    key_point("Slight collisions dominate. The Model page explains how CatBoost improves detection of the minority classes.")
    with st.expander("Live data status · restore the interactive charts", expanded=False):
        for issue in issues:
            st.markdown(f"- {issue}")
        st.info("Replace the incomplete CSV with the original 500K notebook export (CSV or CSV.gz), or use the valid 150K export. Once available, the interactive dashboard will open automatically.")


def live_dashboard(name, frame):
    """Full interactive dashboard; only collision columns are loaded, not model weights."""
    global FILE_ACC, acc, YEARS
    FILE_ACC, acc = name, frame
    YEARS = (int(acc["Year"].min()), int(acc["Year"].max())) if has("Year") and acc["Year"].notna().any() else ("?","?")
    if "150K" in name:
        st.warning(f"Using {name}, the older collision export. The live charts reflect this dataset, not the 500K study.")
    else:
        st.caption(f"Live data · {len(acc):,} collision records · {YEARS[0]}–{YEARS[1]}")
    with st.expander("Filters · area, weather, hour, days and year", expanded=False):
        f = dashboard_filters()
    if f is None:
        return
    # Row 1 — matching counts, followed by an imbalance chart and comparison
    counts = f["Severity Label"].value_counts().reindex(SEV_ORDER).fillna(0)
    severity_kpis(counts,len(f))
    dashboard_model_performance()
    section("Severity and risk conditions", None, n="1")
    key_point(f"<b>{(f['Severity']==3).mean():.1%}</b> of matching collisions are Slight. "
              "Compare the severity distribution and the conditions associated with more severe collisions.")
    pie_box, conditions_box = panel_pair([1,1])
    with pie_box:
        st.markdown("**Collision severity distribution**")
        show(severity_pie(f,350))
        st.caption("Fatal = fatal injury · Serious = serious injury · Slight = slight injury.")
    with conditions_box:
        st.markdown("**Which conditions have higher severity?**")
        dims = [d for d,c in BAR_DIMS.items() if c in f.columns]
        if dims:
            dim = st.radio("Compare by",dims,horizontal=True,key="ov_dim",label_visibility="collapsed")
            fig, table = severity_by_category(f,dim,height=310,avg=(f["Severity"]<=2).mean())
            if fig is not None:
                st.markdown(
                    f'<div class="ai-risk-legend" aria-label="Severity chart legend">'
                    f'<span><i style="background:{ORANGE}" aria-hidden="true"></i>Serious</span>'
                    f'<span><i style="background:{RED}" aria-hidden="true"></i>Fatal</span></div>',
                    unsafe_allow_html=True)
                show(fig)
                st.caption("Fatal + Serious share. Dashed line = average across matching collisions.")
            else:
                st.info("Too few matching collisions for a reliable category comparison.")
        else:
            st.info("No road or weather comparison columns are available in this export.")
    # Row 2 — the original map and trend visualizations, open immediately.
    section("Where and when collisions happen",None,n="2")
    left,right=panel_pair([1,1])
    with left:
        st.markdown("**Collision locations**")
        mode=st.radio("Map style",["Points","Heat map"],horizontal=True,key="ov_map_style",label_visibility="collapsed")
        uk_map(f,mode,height=430)
        if mode=="Heat map":
            st.caption("Brighter areas show greater density in the displayed sample.")
    with right:
        st.markdown("**Collision trends**")
        by,measure=trend_controls(st,"ov_trend",default="Year")
        if by and f[by].notna().any():
            show(trend_chart(f,by,measure,height=430))
            st.caption("Change period or measure to explore all matching collisions.")
        else:
            st.info("No valid time values match these filters.")
    # Keep the research finding concise and visibly separate from filter-driven charts.
    section("Top severity predictors",None,n="3")
    chart, takeaway=panel_pair([3,2])
    with chart:
        st.markdown("**Reported CatBoost feature importance**")
        show(report_factors_chart())
    with takeaway:
        st.markdown("**Key findings**")
        glass(st,"","Pedestrian involvement","Highest reported permutation importance (approximately 0.045).")
        glass(st,"","Motorcycles & vehicle count","Also important inputs for classifying recorded collisions.")
        st.caption("Thesis Figure 4.5 and exhibition poster. These are fixed research results, not affected by the live filters; importance is not causation.")
    keep = [c for c in ("collision_index","Year","police_force_label","weather_conditions_label",
                         "light_conditions_label","speed_limit","Hour","Weekday","Severity Label",
                         "latitude","longitude") if c in f.columns]
    version = tuple(int(x) for x in st.__version__.split(".")[:2])
    if version >= (1,54):
        st.download_button("Download matching collisions (CSV)",data=lambda: f[keep].to_csv(index=False).encode("utf-8"),
                           file_name="accidentiq_filtered_collisions.csv",mime="text/csv",on_click="ignore")
    elif st.button("Prepare matching collisions CSV"):
        st.download_button("Download CSV", f[keep].to_csv(index=False).encode("utf-8"),
                           "accidentiq_filtered_collisions.csv","text/csv",on_click="ignore")


# ---------------------------------------------------------------- model switcher (Predict page)
def model_file(name):
    return f"STATS19_Model_{name.replace(' ', '_')}.joblib"


def available_models():
    """{model: file}. The best model comes from STATS19_Best_Model.joblib; the others from the files written by the extra notebook cell 14b."""
    ok = {}
    for n in MODELS:
        if n == best_model and (Path(folder) / MODEL_FILE).exists():
            ok[n] = MODEL_FILE
        elif (Path(folder) / model_file(n)).exists():
            ok[n] = model_file(n)
    return ok




def method_of(name):
    return best_method if name == best_model else BESTM.get(name, "")


def model_stats(name):
    """Test-set scores of a model (its best balancing option, tuned decision rule)."""
    return pick_row(T, name, method_of(name))


def fitted_model_nodes(pipe):
    """Traverse a single fitted estimator through common notebook/scikit-learn wrappers.
    Only the final pipeline step is inspected; a preprocessor or ensemble member alone
    cannot make an unrelated model qualify as CatBoost.
    """
    links=("pipeline","pipeline_","_pipeline","pipe","pipe_","_pipe","base_pipeline","fitted_pipeline",
           "estimator","estimator_","_estimator","best_estimator_","base_estimator","base_estimator_",
           "model","model_","_model","base_model","base_model_","fitted_model","wrapped_model",
           "classifier","classifier_","_classifier","clf","clf_","_clf","predictor","cb","_cb","cat_model","catboost_model","inner","inner_","base","base_")
    queue=[("saved object",pipe)]
    seen=set()
    while queue and len(seen)<80:
        path,obj=queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        yield path,obj
        steps=safe_attr(obj,"steps")
        if isinstance(steps,(list,tuple)) and steps:
            last=steps[-1]
            if isinstance(last,(list,tuple)) and len(last)==2:
                queue.append((f"{path}.{last[0]}",last[1]))
                continue
        # Avoid accepting one member of a voting/stacking ensemble or search candidates.
        cls=type(obj)
        if ("voting" in cls.__name__.casefold() or "stacking" in cls.__name__.casefold()
                or cls.__module__.split(".")[0] in ("catboost","xgboost","lightgbm")):
            continue
        children=[]
        for attr in links:
            child=safe_attr(obj,attr)
            if child is not None and child is not obj and (callable(safe_attr(child,"predict")) or safe_attr(child,"steps") is not None):
                children.append((f"{path}.{attr}",child))
        # Notebook decision-rule wrappers can use arbitrary attribute names. Inspect only
        # single fitted predictor objects, never lists of candidate/ensemble estimators.
        try:
            attributes=vars(obj)
        except TypeError:
            attributes={}
        if not children and not cls.__module__.startswith(("sklearn.","imblearn.")):
            for attr,child in attributes.items():
                if attr not in links and child is not obj and callable(safe_attr(child,"predict")) and callable(safe_attr(child,"predict_proba")):
                    children.append((f"{path}.{attr}",child))
        queue.extend(children)


def is_catboost_pipeline(pipe):
    """Identify the actual fitted CatBoost classifier, not the filename or wrapper name."""
    found=False
    conflicting=False
    for _,obj in fitted_model_nodes(pipe):
        cls=type(obj)
        module=cls.__module__.split(".")[0]
        name=cls.__name__.casefold()
        bases=tuple((base.__module__.split(".")[0],base.__name__.casefold()) for base in cls.__mro__)
        if any((mod=="catboost" and kind in ("catboost","catboostclassifier")) or kind=="catboostclassifier" for mod,kind in bases):
            found=True
        if module in ("xgboost","lightgbm") or name in ("randomforestclassifier","xgbclassifier","xgbseverity","lgbmclassifier"):
            conflicting=True
        if "votingclassifier" in name or "stackingclassifier" in name:
            conflicting=True
    return found and not conflicting


def saved_decision_weights(pipe):
    """Return verifiable weights from a custom decision-rule wrapper when exposed."""
    for _,obj in fitted_model_nodes(pipe):
        if type(obj).__module__.split(".")[0] in ("catboost","sklearn","imblearn"):
            continue
        for attr in ("decision_weights","weights_fatal_serious_slight","weights","weights_","class_weights","class_weights_"):
            raw=safe_attr(obj,attr)
            if raw is None or callable(raw):
                continue
            if isinstance(raw,dict):
                raw=[raw.get(c,raw.get(str(c),raw.get(SEV_LABEL[c],raw.get(SEV_LABEL[c].lower())))) for c in (1,2,3)]
            try:
                w=np.asarray(raw,dtype=float).ravel()
                if w.size==3 and np.isfinite(w).all():
                    return w
            except (TypeError,ValueError):
                pass
        for f,s_ in (("wf","ws"),("Wf","Ws"),("w_f","w_s"),("w_fatal","w_serious"),("fatal_weight","serious_weight"),("weight_fatal","weight_serious")):
            w1,w2=safe_attr(obj,f),safe_attr(obj,s_)
            if w1 is not None and w2 is not None:
                try:
                    w=np.asarray([w1,w2,1.0],dtype=float)
                    if np.isfinite(w).all():
                        return w
                except (TypeError,ValueError):
                    pass
    return None


def choose_model():
    """Load the genuine CatBoost final model and verify the nested fitted classifier."""
    diagnostics=[]
    for file in (MODEL_FILE,"STATS19_Model_CatBoost.joblib"):
        if not (Path(folder)/file).is_file():
            continue
        try:
            with loading("Loading final CatBoost…","Checking the fitted classifier and decision rule"):
                pipe=load_model_file(folder,file,stamp(file))
            chain=" → ".join(type(obj).__name__ for _,obj in fitted_model_nodes(pipe))
            if not is_catboost_pipeline(pipe):
                diagnostics.append(f"{file}: detected {chain or 'unknown estimator'}; no genuine CatBoost classifier found.")
                del pipe
                continue
            if not callable(safe_attr(pipe,"predict")) or not callable(safe_attr(pipe,"predict_proba")):
                diagnostics.append(f"{file}: CatBoost was found but the exported wrapper has no usable prediction methods.")
                del pipe
                continue
            weights=saved_decision_weights(pipe)
            if weights is not None and not np.allclose(weights,REPORT_WEIGHTS,atol=.015,rtol=0):
                diagnostics.append(f"{file}: the saved decision-rule weights differ from the final FYP model.")
                del pipe
                continue
            if file!=MODEL_FILE and weights is None:
                diagnostics.append(f"{file}: CatBoost found, but the separate export's final tuned weights could not be verified.")
                del pipe
                continue
            st.markdown('<div class="bestm"><div class="who"><span class="star">★</span><div>'
                        '<div class="nm">CatBoost<small>Selected model</small></div>'
                        '<div class="sub">No balancing · tuned decision rule</div></div></div></div>', unsafe_allow_html=True)
            if file!=MODEL_FILE:
                st.caption(f"Using the verified CatBoost-specific export: {file}.")
            return best_model,pipe,file
        except Exception as exc:
            diagnostics.append(f"{file}: loading error ({type(exc).__name__}).")
    # Do not keep an unverified model resident in the one-model cache.
    slot=model_slot()
    slot["pipe"],slot["key"]=None,None
    gc.collect()
    st.error("Could not verify a genuine final CatBoost classifier in the saved model. Export the selected CatBoost pipeline from your final notebook.")
    if diagnostics:
        with st.expander("Model file diagnostic",expanded=True):
            for diagnostic in diagnostics:
                st.markdown(f"- {diagnostic}")
    st.info("Replace STATS19_Best_Model.joblib and its matching model settings/test exports together. A renamed unrelated estimator will not be accepted as CatBoost.")
    return None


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
    classes = model_classes(pipe)
    top = int(pipe.predict(X)[0])                      # the decision rule is applied inside predict()
    base, base_fs = base_rates(classes)
    hi_score = float(sum(p_ for c, p_ in zip(classes, proba) if c <= 2))
    verdict_card(top, hi_score, base_fs)
    st.markdown('<div class="pn-title">Score for each level</div>', unsafe_allow_html=True)
    score_bars(classes, proba, base, top)
    st.caption("The saved tuned decision rule chooses the predicted class. Scores are model outputs, not real-world probabilities; use this only for recorded-collision classification, not emergency decisions.")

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
               + (" Light is set from the date and hour here." if "light_conditions" in vals else ""))
    classes = model_classes(pipe)
    hi_idx = [i for i, c in enumerate(classes) if c <= 2]
    base, base_fs = base_rates(classes)

    def over(d, h):
        return {"light_conditions": light_code(d, h)} if "light_conditions" in vals else {}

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
        hero("Predict", "Predict collision severity with CatBoost",
             "Enter the details of a recorded or hypothetical collision, run the selected model, and read the predicted severity.",
             chips=["CatBoost", "No balancing", "Tuned decision rule"])
        st.caption("This is a classification demonstration of recorded collisions, not a forecast of future accidents.")
        if not st.checkbox("Start live CatBoost prediction", key="start_live_prediction"):
            return
        if not init_page("predict"):
            return
        # The one-model lock prevents concurrent sessions switching or retaining extra weights.
        with model_slot()["lock"]:
            predictor_content()


def predictor_content():
    global predict_profile
    settings = load_for_page()
    if settings is None:
        return
    rule = settings.get("decision_rule") or {}
    weights = rule.get("weights_fatal_serious_slight")
    if weights is not None:
        try:
            if len(weights) != 3 or not np.allclose(np.asarray(weights,dtype=float), REPORT_WEIGHTS, atol=.015, rtol=0):
                st.error("The decision-rule weights in the exported settings do not match the reported final CatBoost. Re-export the final model and matching settings together.")
                return
        except (ValueError, TypeError):
            st.error("The exported decision-rule settings are not readable. Re-export the matching settings.")
            return
    selected = choose_model()
    if selected is None:
        return
    chosen, pipe, model_filename = selected
    try:
        cols = model_columns(pipe, settings)
    except (KeyError,ValueError,TypeError) as exc:
        st.error(f"Could not identify the trained feature list: {exc}")
        return
    try:
        with st.spinner("Preparing input defaults…"):
            predict_profile = predictor_profile(folder, FILE_ACC, stamp(FILE_ACC), tuple(sorted(set(ui_columns(cols)))),
                                                tuple(sorted(settings.get("categorical_options", {}))))
    except ExportReadError as exc:
        st.error(str(exc))
        return
    left,right=st.columns([2,3],gap="large")
    with left:
        with st.form("catboost_inputs"):
            st.markdown("**Collision details**")
            st.caption("Start with Involved (pedestrian, motorcycles, vehicles); change other groups if needed.")
            c1,c2=st.columns(2)
            when=c1.date_input("Date",value=date.today(),key="pr_date")
            hour=c2.slider("Hour of day",0,23,17,key="pr_hour")
            vals=feature_widgets("pr",ui_columns(cols),settings)
            if "Hotspot_Cluster" in cols:
                st.caption("Location cluster is estimated from the selected police force and urban/rural area.")
            submitted=st.form_submit_button("Run prediction",type="primary",use_container_width=True)
    token=(folder,FILE_ACC,stamp(FILE_ACC),model_filename,stamp(model_filename),stamp(SETTINGS_FILE),tuple(cols))
    if submitted:
        st.session_state["accidentiq_prediction_inputs"]=(token,vals,when,hour)
    saved=st.session_state.get("accidentiq_prediction_inputs")
    with right:
        st.markdown("**Prediction result**")
        if not saved or saved[0]!=token:
            st.info("Fill in the collision details and click Run prediction.")
            return
        _, saved_vals, saved_when, saved_hour=saved
        try:
            predict_tab(pipe,cols,saved_vals,saved_when,saved_hour,chosen)
            if st.checkbox("Explore time-of-day and month scenarios",key="predict_what_if"):
                whatif_tab(pipe,cols,saved_vals,saved_when,saved_hour)
        except Exception as exc:
            st.error(f"Prediction could not be completed ({type(exc).__name__}). Verify the trained model and its matching settings and dependencies.")


# ---------------------------------------------------------------- model (test results + how it was built)
def class_table(p, pcol):
    """Recall / support per severity level for the predictions in column `pcol`."""
    rows = []
    for k in (1, 2, 3):
        actual, said = (p["Actual_Severity"] == k), (p[pcol] == k)
        tp, n_act = int((actual & said).sum()), int(actual.sum())
        rec = tp / n_act if n_act else np.nan
        rows.append({"Severity": SEV_LABEL[k], "Recall": rec, "Support": n_act})
    return pd.DataFrame(rows)


def _of100(x):
    return f"{float(x) * 100:.0f} of 100"


def _n_selected():
    fs_ = data.get("fs")
    try:
        if fs_ is not None and "Selected" in fs_.columns:
            return int(fs_["Selected"].astype(str).str.lower().eq("true").sum())
    except Exception:
        pass
    return None


def result_cards():
    fr, sr, ac, f1 = (float(pb[c]) for c in ("Fatal_recall", "Serious_recall", "Accuracy", "Macro_F1"))
    n_fatal = int((pred["Actual_Severity"] == 1).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fatal collisions found", pct(fr), f"+{fr * 100:.0f} pts vs always Slight",
              help=f"{int(round(fr * n_fatal)):,} of the {n_fatal:,} real Fatal collisions in the test set.")
    c2.metric("Serious collisions found", pct(sr), f"+{sr * 100:.0f} pts vs always Slight")
    c3.metric("Balanced score (macro F1)", pct(f1), f"{(f1 - BASE_F1) * 100:+.0f} pts vs always Slight", help=HELP["f1"])
    c4.metric("Overall correct", pct(ac), f"{(ac - BASE_ACC) * 100:+.0f} pts vs always Slight",
              help="Always saying Slight is right most of the time but never finds a Fatal or Serious collision.")
    _p = _num(pb.get("Fatal_precision"))
    _alerts = f" Only about {_p:.0%} of its Fatal alerts were real (about 1 in {max(1, round(1 / _p))})." if _p else ""
    key_point(f"<b>{best_model}</b> with <b>{html.escape(best_method.lower())}</b> finds <b>{_of100(fr)}</b> Fatal and "
              f"<b>{_of100(sr)}</b> Serious collisions, where 'always Slight' finds none. The price is accuracy "
              f"({pct(ac)} against {pct(BASE_ACC)}) and many false Fatal alerts.{_alerts} Use it to flag collisions for review.", "3.9")


def _test_grid():
    """The same experiments on the unseen test set (Chapter 4 table). Kept, but only opened on request."""
    metrics = {"Fatal found": "Fatal_recall", "Serious found": "Serious_recall", "Balanced score (F1)": "Macro_F1", "Overall correct": "Accuracy"}
    choice = pick_one("Score shown", list(metrics), "mdl_metric", "Fatal found")
    col = metrics[choice]
    methods = list(dict.fromkeys(T["Method"]))
    d = T[T["Model"].isin(MODELS)][["Model", "Method", col]].copy()
    d[col] = pd.to_numeric(d[col])
    fig = px.bar(d, x="Method", y=col, color="Model", barmode="group",
                 category_orders={"Model": MODELS, "Method": methods},
                 color_discrete_sequence=[CYAN, ORANGE, GREEN, BLUE])
    for tr in fig.data:      # the selected model: dark outline and a star in its label
        chosen_ = [(tr.name == best_model and x_ == best_method) for x_ in tr.x]
        tr.marker.line.width = [3 if c_ else 0 for c_ in chosen_]
        tr.marker.line.color = "#111111"
        tr.text = [("★ " if c_ else "") + f"{float(y_):.0%}" for c_, y_ in zip(chosen_, tr.y)]
        tr.textposition = "outside"
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title=None)
    fig.update_xaxes(title=None)
    show(style(fig, 330))
    # the question an examiner is most likely to ask: "another bar is taller, why not that one?"
    best_t = pick_row(T, best_model, best_method)
    top_t = T[T["Model"].isin(MODELS)].copy()
    top_t["Fatal_recall"] = pd.to_numeric(top_t["Fatal_recall"], errors="coerce")
    top_t = top_t.sort_values("Fatal_recall", ascending=False).iloc[0]
    if float(top_t["Fatal_recall"]) > float(best_t["Fatal_recall"]) + 0.005:
        callout(f"<b>Why is another bar taller?</b> {html.escape(str(top_t['Model']))} with {html.escape(str(top_t['Method']).lower())} found "
                f"{pct(top_t['Fatal_recall'])} of Fatal on this test, above the chosen {pct(best_t['Fatal_recall'])}. "
                "The choice was fixed on training data first. Picking the best bar after seeing the test would make the test unfair.")
    st.caption("Unseen test set. ★ and a dark outline = the selected model.")


def experiment_grid_floors():
    """Older notebooks (accuracy and Serious-recall floors): all experiments ranked on TRAINING data (the data the rule used).
    Grey = dropped by a limit (with the reason), blue = passed both limits, gold = chosen (most Fatal found among those that passed)."""
    R = RULE_ALL.copy()
    N, n_ok = len(R), int(R["Eligible"].sum())
    n_acc = int((R["Accuracy"] >= ACC_FLOOR - 1e-9).sum())
    _p = severity_rates      # class shares, for the plain-language reasons below
    _rand_acc, _rand_ser = float((_p ** 2).sum()), float(_p.get(2, 0.0))
    R["Label"] = R["Model"].astype(str) + " · " + R["Method"].astype(str)
    is_c = ((R["Model"] == best_model) & (R["Method"] == best_method)).tolist()

    def _txt(r, c_):
        v = f"{r['Fatal_recall']:.0%}"
        if c_:
            return f"★ {v}  chosen"
        if r["Eligible"]:
            return v
        why = []
        if r["Accuracy"] < ACC_FLOOR - 1e-9:
            why.append(f"accuracy {r['Accuracy']:.0%} (needs {ACC_FLOOR:.0%})")
        if r["Serious_recall"] < SERIOUS_FLOOR - 1e-9:
            why.append(f"Serious found {r['Serious_recall']:.0%} (needs {SERIOUS_FLOOR:.0%})")
        return f"{v}   ✕ " + " · ".join(why)

    rows = [r for _, r in R.iterrows()]
    colors = [ACCENT if c_ else (CYAN if r["Eligible"] else "rgba(138,148,166,.40)") for r, c_ in zip(rows, is_c)]
    fig = go.Figure(go.Bar(
        x=R["Fatal_recall"], y=R["Label"], orientation="h", text=[_txt(r, c_) for r, c_ in zip(rows, is_c)],
        textposition="outside", cliponaxis=False,
        marker=dict(color=colors, line=dict(color="#111111", width=[3 if c_ else 0 for c_ in is_c])),
        customdata=np.stack([R["Accuracy"], R["Serious_recall"]], axis=1),
        hovertemplate="<b>%{y}</b><br>Fatal found %{x:.1%}<br>Accuracy %{customdata[0]:.1%}<br>Serious found %{customdata[1]:.1%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None, categoryorder="array", categoryarray=list(R["Label"]))
    fig.update_xaxes(range=[0, 1.0], showticklabels=False, showgrid=False,
                     title="Fatal collisions found on training data (longer = better)")
    if 0 < n_ok < N:
        fig.add_hline(y=n_ok - 0.5, line_dash="dot", line_color=GREY)
        fig.add_annotation(xref="paper", yref="y", x=1.01, y=n_ok - 0.5, xanchor="left", yshift=12, showarrow=False,
                           text="▲ passed", font=dict(size=12, color=CYAN))
        fig.add_annotation(xref="paper", yref="y", x=1.01, y=n_ok - 0.5, xanchor="left", yshift=-12, showarrow=False,
                           text="▼ dropped", font=dict(size=12, color=GREY))
    style(fig, 40 + 27 * N)
    fig.update_layout(showlegend=False, margin=dict(l=14, r=78, t=10, b=46))

    pc = pick_row(CT, best_model, best_method)
    runner = R[(R["Eligible"]) & ~pd.Series(is_c, index=R.index)]
    close = ""
    if len(runner) and abs(float(pc["Fatal_recall"]) - float(runner.iloc[0]["Fatal_recall"])) < 0.02:
        gap = abs(float(pc["Fatal_recall"]) - float(runner.iloc[0]["Fatal_recall"])) * 100
        close = f" The runner-up, {html.escape(str(runner.iloc[0]['Label']))}, is only {gap:.1f} pts behind."
    key_point(f"<b>{n_ok} of {N}</b> experiments passed both limits. <b>{html.escape(best_model)} · {html.escape(best_method.lower())}</b> "
              f"found the most Fatal among them, so it was chosen before the test.{close}", "3.8.5")

    left, right = panel_pair([3, 2], 590)
    with left:
        st.markdown(f"**All {N} experiments, ranked on training data**")
        show(fig)
        st.caption(f"Training data only (out-of-fold). On the unseen test the chosen model found {pct(pb['Fatal_recall'])} of Fatal "
                   f"and {pct(pb['Serious_recall'])} of Serious, and was {pct(pb['Accuracy'])} accurate.")
    with right:
        st.markdown("**How the choice was made**")
        glass(st, "1", "Stay accurate", f"Right at least {ACC_FLOOR * 100:.0f} times in 100. Random guessing by class share gets about "
                                        f"{_rand_acc * 100:.0f}, so this is a floor, not a target. <b>{n_acc} of {N}</b> pass.")
        glass(st, "2", "Do not ignore Serious", f"Finds at least {SERIOUS_FLOOR * 100:.0f} of every 100 Serious, about "
                                                f"{SERIOUS_FLOOR / _rand_ser:.1f} times what random guessing finds ({_rand_ser * 100:.0f}). <b>{n_ok} of {N}</b> are left.")
        glass(st, "3", "Pick the most Fatal", f"Of the {n_ok} left, take the one that finds the most Fatal: <b>{pct(pc['Fatal_recall'])}</b> on training data.")
        st.caption(f"The {ACC_FLOOR * 100:.0f} and {SERIOUS_FLOOR * 100:.0f} are my own design settings, fixed before the test set was used. "
                   "They are not a published standard. The 'Is it reliable?' box at the bottom shows what other accuracy floors would change.")
    with st.expander(f"See the same {N} on the unseen test set"):
        _test_grid()


def experiment_grid_utility():
    """The choice in one picture: every experiment ranked by its out-of-fold UTILITY on TRAINING data (no accuracy floor)."""
    R = RULE_ALL.copy()
    N = len(R)
    R["Label"] = R["Model"].astype(str) + " · " + R["Method"].astype(str)
    is_c = ((R["Model"] == best_model) & (R["Method"] == best_method)).tolist()
    colors = [ACCENT if c_ else CYAN for c_ in is_c]
    txt = [("★ " if c_ else "") + f"{u_:.3f}" + ("  chosen" if c_ else "") for u_, c_ in zip(R["Utility"], is_c)]
    fig = go.Figure(go.Bar(
        x=R["Utility"], y=R["Label"], orientation="h", text=txt, textposition="outside", cliponaxis=False,
        marker=dict(color=colors, line=dict(color="#111111", width=[3 if c_ else 0 for c_ in is_c])),
        customdata=np.stack([R["Macro_F1"], R["Fatal_recall"], R["Fatal_precision"], R["Accuracy"]], axis=1),
        hovertemplate=("<b>%{y}</b><br>Utility %{x:.3f}<br>Balanced score (F1) %{customdata[0]:.1%}<br>Fatal found %{customdata[1]:.1%}"
                       "<br>Real among Fatal alerts %{customdata[2]:.1%}<br>Accuracy %{customdata[3]:.1%}<extra></extra>")))
    fig.update_yaxes(autorange="reversed", title=None, categoryorder="array", categoryarray=list(R["Label"]))
    fig.update_xaxes(range=[0, float(R["Utility"].max()) * 1.4], showticklabels=False, showgrid=False,
                     title="Utility on training data (longer = better)")
    style(fig, 40 + 27 * N)
    fig.update_layout(showlegend=False, margin=dict(l=14, r=78, t=10, b=46))

    pc = pick_row(CT, best_model, best_method)
    u_best = _num(pc.get("Utility"), float(R.iloc[0]["Utility"]))
    runner = R[~pd.Series(is_c, index=R.index)]
    close = ""
    if len(runner) and abs(u_best - float(runner.iloc[0]["Utility"])) < 0.01:
        close = (f" The runner-up, {html.escape(str(runner.iloc[0]['Label']))}, is only "
                 f"{abs(u_best - float(runner.iloc[0]['Utility'])):.3f} behind.")
    key_point(f"<b>{N} experiments</b> were scored on training data. <b>{html.escape(best_model)} · {html.escape(best_method.lower())}</b> "
              f"had the highest utility ({u_best:.3f}), so it was chosen before the test.{close}", "3.8.5")

    a_, b_ = UTIL_ALPHA, UTIL_BETA
    left, right = panel_pair([3, 2], 590)
    with left:
        st.markdown(f"**All {N} experiments, ranked on training data**")
        show(fig)
        st.caption(f"Training data only (out-of-fold). On the unseen test the chosen model found {pct(pb['Fatal_recall'])} of Fatal "
                   f"and {pct(pb['Serious_recall'])} of Serious, and was {pct(pb['Accuracy'])} accurate.")
    with right:
        st.markdown("**How the choice was made**")
        glass(st, "1", "Tune the weights", "For every experiment, the Fatal and Serious weights that give the best utility on training data. "
                                           "There is no accuracy floor.")
        glass(st, "2", "Score it", f"Utility = {1 - a_:g} × balanced score (macro F1) + {a_:g} × Fatal F{b_:g}. F{b_:g} rewards finding "
                                   "Fatal collisions but drops when many Fatal alerts are false, so flagging everything does not pay.")
        glass(st, "3", "Pick the highest", f"{html.escape(best_model)} · {html.escape(best_method.lower())} scored <b>{u_best:.3f}</b> "
                                           f"on training data and was chosen before the test set was used.")
        st.caption(f"α = {a_:g} and β = {b_:g} are my own design settings, fixed before the test set was used. They are not a published "
                   "standard. The 'Is it reliable?' box at the bottom shows what other β values would change.")
    with st.expander(f"See the same {N} on the unseen test set"):
        _test_grid()


def experiment_grid():
    return experiment_grid_utility() if UTILITY_MODE else experiment_grid_floors()


def errors_row():
    pcol = "Best_Model_Predicted" if "Best_Model_Predicted" in pred.columns else best_model.replace(" ", "_") + "_Predicted"
    a, b = panel_pair([1, 1], 450)
    mat = pd.crosstab(pred["Actual_Severity"], pred[pcol]).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0)
    m_pct = mat.div(mat.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    m_pct.index = [SEV_LABEL[i] for i in m_pct.index]
    m_pct.columns = [SEV_LABEL[i] for i in m_pct.columns]
    a.markdown("**Of 100 real collisions, what did the model say?**")
    a.caption("Each bar is one real severity level")
    long_ = m_pct.reset_index(names="Real").melt(id_vars="Real", var_name="Model said", value_name="Share")
    fig_ = px.bar(long_, y="Real", x="Share", color="Model said", orientation="h", barmode="stack", text="Share",
                  category_orders={"Real": ["Slight", "Serious", "Fatal"], "Model said": ["Fatal", "Serious", "Slight"]},
                  color_discrete_map=SEV_COLOR)
    fig_.update_traces(texttemplate="%{x:.0%}", textposition="inside", insidetextanchor="middle")
    fig_.update_xaxes(range=[0, 1], tickformat=".0%", title=None)
    fig_.update_yaxes(title="Real severity")
    show(style(fig_, 300), a)
    a.caption(f"Read one bar: of the real Fatal collisions the model said Fatal for {m_pct.loc['Fatal', 'Fatal']:.0%}, "
              f"Serious for {m_pct.loc['Fatal', 'Serious']:.0%} and Slight for {m_pct.loc['Fatal', 'Slight']:.0%}.")
    b.markdown("**Result for each severity level**")
    b.caption("Found = real cases the model spotted")
    d = class_table(pred, pcol).set_index("Severity")
    d = d.rename(columns={"Recall": "Found (recall)", "Support": "Real cases"})
    with b:
        html_table(d[["Found (recall)", "Real cases"]], {"Found (recall)": "{:.1%}", "Real cases": "{:,.0f}"})
        callout("Read it like this: of 100 real Fatal collisions the model flags "
                f"<b>{d.loc['Fatal', 'Found (recall)'] * 100:.0f}</b>. Use it to flag collisions for review, "
                "not to decide a single case.", warn=True)


def drivers_row():
    a, b = panel_pair([3, 2], 430)
    a.markdown("**What the model uses most** (feature importance)")
    a.caption("Longer bar = the model relies on it more")
    if imp is not None and (imp["Model"] == best_model).any():
        top = imp[imp["Model"] == best_model].sort_values("Importance", ascending=False).head(8).iloc[::-1].copy()
        top["Feature"] = top["Feature"].map(fname)
        show(style(px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[CYAN])
                   .update_xaxes(tickformat=".0%", title=None).update_yaxes(title=None), 300), a)
    else:
        a.info("The feature-importance file is not in the data folder.")
    with b:
        st.markdown("**Remember**")
        st.caption("Two things to keep in mind when reading the chart")
        glass(st, "i", "Importance is not cause", "It shows what the model uses, not what causes a severe collision.")
        glass(st, "ii", "Recorded collisions only", "Driver age, vehicle counts and pedestrian details are known after a collision is recorded, "
                                                    "so this classifies recorded collisions. It does not predict accidents before they happen.")


def evidence_expanders():
    """Extra evidence for questions. Collapsed, so the main page stays short."""
    fl, gap = data.get("floor"), data.get("gap")
    with st.expander("Is it reliable? " + ("Fatal weighting, over-fitting and the decision rule" if UTILITY_MODE
                                           else "Accuracy floors, over-fitting and the decision rule")):
        if fl is not None and len(fl) and "Fatal F-beta" in fl.columns:
            f = fl.copy()
            f["Beta"] = f["Fatal F-beta"].astype(float).map(lambda v: f"β = {v:g}")
            want = [c_ for c_ in ("OOF accuracy", "OOF Fatal recall", "OOF Fatal precision", "OOF Serious recall") if c_ in f.columns]
            m = f.melt(id_vars="Beta", value_vars=want, var_name="Score", value_name="Value")
            m["Score"] = m["Score"].map({"OOF accuracy": "Accuracy", "OOF Fatal recall": "Fatal found",
                                         "OOF Fatal precision": "Real among Fatal alerts", "OOF Serious recall": "Serious found"})
            st.markdown("**What the Fatal weighting (β) trades away** (training data, out-of-fold)")
            show(style(px.bar(m, x="Beta", y="Value", color="Score", barmode="group", color_discrete_sequence=[GREY, RED, BLUE, ORANGE])
                       .update_yaxes(tickformat=".0%", title=None).update_xaxes(title="Fatal F-beta used to score the weights"), 300))
        elif fl is not None and len(fl):
            f = fl.copy()
            f["Floor"] = f["Accuracy floor"].astype(float).map(lambda v: f"{v:.0%}")
            m = f.melt(id_vars="Floor", value_vars=["OOF accuracy", "OOF Fatal recall", "OOF Serious recall"], var_name="Score", value_name="Value")
            m["Score"] = m["Score"].map({"OOF accuracy": "Accuracy", "OOF Fatal recall": "Fatal found", "OOF Serious recall": "Serious found"})
            st.markdown("**What the accuracy floor trades away** (training data, out-of-fold)")
            show(style(px.bar(m, x="Floor", y="Value", color="Score", barmode="group", color_discrete_sequence=[GREY, RED, ORANGE])
                       .update_yaxes(tickformat=".0%", title=None).update_xaxes(title="Minimum accuracy the rule must keep"), 300))
        if gap is not None and len(gap):
            st.markdown("**Over-fitting check** (cross-validation versus the unseen test set, default rule)")
            g = gap.set_index("Model")
            cols_ = [c for c in ("CV F1 (macro)", "Test F1 (macro, default rule)", "F1 gap (CV - test)") if c in g.columns]
            html_table(g[cols_], {"F1 gap (CV - test)": "{:+.3f}", "*": "{:.1%}"})
        dr = res[(res["Set"] == TES) & (res["Rule"] != "Tuned") & (res["Model"] == best_model) & (res["Method"] == best_method)]
        if len(dr):
            d_ = dr.iloc[0]
            st.markdown("**What the decision rule changed** (test set, selected model)")
            a, b, c = st.columns(3)
            a.metric("Fatal found: default rule", pct(d_["Fatal_recall"]), f"{(pb['Fatal_recall'] - d_['Fatal_recall']) * 100:+.0f} pts with tuned rule", delta_color="normal")
            b.metric("Balanced score: default rule", pct(d_["Macro_F1"]), f"{(pb['Macro_F1'] - d_['Macro_F1']) * 100:+.1f} pts with tuned rule", delta_color="normal")
            c.metric("Accuracy: default rule", pct(d_["Accuracy"]), f"{(pb['Accuracy'] - d_['Accuracy']) * 100:+.0f} pts with tuned rule", delta_color="normal")
        w = (SETTINGS.get("decision_rule", {}) or {}).get("weights_fatal_serious_slight") or [pcv["Wf"], pcv["Ws"], 1.0]
        st.markdown(f"The decision rule multiplies the Fatal score by **{w[0]:.2f}** and the Serious score by **{w[1]:.2f}** before choosing. "
                    "The weights were found on training data only.")
        if all(x is None for x in (fl, gap)):
            callout("<b>More detail is available.</b> Copy " + ", ".join(f"<code>{n}</code>" for n in (FILE_FLOOR, FILE_GAP))
                    + " into the data folder to see the decision-rule trade-off and the over-fitting check.", warn=True)
    with st.expander("Every combination that was tried (training data)"):
        r = RULE_ALL.head(8).copy()
        r["Option"] = r["Model"] + " · " + r["Method"]
        r.index = [f"{i + 1}" + (" ★" if i == 0 else "") for i in range(len(r))]
        r.index.name = "Rank"
        if UTILITY_MODE:
            tab = r[["Option", "Utility", "Macro_F1", "Fatal_recall", "Fatal_precision", "Accuracy"]].rename(
                columns={"Macro_F1": "Balanced score (F1)", "Fatal_recall": "Fatal found", "Fatal_precision": "Real among Fatal alerts"})
            html_table(tab, {"Utility": "{:.3f}", "Balanced score (F1)": "{:.1%}", "Fatal found": "{:.1%}",
                             "Real among Fatal alerts": "{:.1%}", "Accuracy": "{:.1%}"})
            st.caption("Training data only. ★ = selected (highest utility). The best few are close, so the order between them is not certain.")
        else:
            r["Passed the limits"] = r["Eligible"].map({True: "Yes", False: "No"})
            tab = r[["Option", "Accuracy", "Serious_recall", "Passed the limits", "Fatal_recall"]].rename(
                columns={"Serious_recall": "Serious found", "Fatal_recall": "Fatal found"})
            html_table(tab, {"Accuracy": "{:.1%}", "Serious found": "{:.1%}", "Fatal found": "{:.1%}"})
            st.caption("Training data only. ★ = selected. The top two are very close.")
    fs_ = data.get("fs")
    if fs_ is not None and {"Feature", "RF_Importance", "Selected"} <= set(fs_.columns):
        with st.expander("How the predictors were chosen (feature selection, Chapter 3.6.4)"):
            d = fs_.sort_values("RF_Importance", ascending=False).head(15).iloc[::-1].copy()
            d["Name"] = d["Feature"].map(fname)
            d["Kept"] = d["Selected"].map({True: "Kept", False: "Dropped", "True": "Kept", "False": "Dropped"}).fillna("Dropped")
            fig = px.bar(d, x="RF_Importance", y="Name", color="Kept", orientation="h", color_discrete_map={"Kept": ACCENT, "Dropped": GREY})
            fig.update_xaxes(tickformat=".0%", title=None).update_yaxes(title=None)
            show(style(fig, 400))
    with st.expander("What do these words mean?"):
        st.markdown(
            "- **Severity**: the most serious injury recorded in the collision: Fatal, Serious or Slight.\n"
            "- **Found (recall)**: of the real collisions at a level, how many the model spotted.\n"
            "- **Balanced score (F1)**: one score that treats the three levels equally, so rare levels count as much as common ones.\n"
            "- **Out-of-fold**: the model is checked on training data that was left out while it learned, so the choice is fair.")


REPORT_METHODS = ["No balancing","Class weights","RUS + SMOTENC","SMOTE","Borderline-SMOTE"]


def training_utility_matrix(results):
    """Accept all 15 matching tuned OOF experiments, not stale or test-set values."""
    required={"Set","Rule","Model","Method","Macro_F1"}
    if not required.issubset(results.columns):
        return None
    d=results.loc[
        results["Set"].astype(str).str.strip().eq(CVS)
        & results["Rule"].astype(str).str.strip().str.casefold().eq("tuned")
        & results["Model"].isin(MODEL_ORDER)
    ].copy()
    aliases={
        "no balancing":"No balancing","class weights":"Class weights",
        "rus + smotenc":"RUS + SMOTENC","rus + smotenc (hybrid)":"RUS + SMOTENC",
        "hybrid rus + smotenc":"RUS + SMOTENC",
        "smote":"SMOTE","smote (simple)":"SMOTE",
        "borderline-smote":"Borderline-SMOTE","borderline smote":"Borderline-SMOTE",
    }
    d["Method"]=d["Method"].astype(str).str.strip().str.casefold().map(aliases)
    d=d[d["Method"].notna()].copy()
    expected={(m,b):oof for m,b,oof,_ in REPORT_TEST_ROWS}
    keys=list(zip(d["Model"],d["Method"]))
    if len(keys)!=15 or len(set(keys))!=15 or set(keys)!=set(expected):
        return None
    f1=pd.to_numeric(d["Macro_F1"],errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(f1).all() or any(abs(v-expected[k])>.001 for k,v in zip(keys,f1)):
        return None
    utility=(pd.to_numeric(d["Utility"],errors="coerce").to_numpy(dtype=float)
             if "Utility" in d else np.full(len(d),np.nan))
    if not np.isfinite(utility).all():
        # Reconstruct utility ONLY from the actual OOF precision/recall and F1 supplied by the notebook.
        if not {"Fatal_precision","Fatal_recall"}.issubset(d.columns):
            return None
        precision=pd.to_numeric(d["Fatal_precision"],errors="coerce").to_numpy(dtype=float)
        recall=pd.to_numeric(d["Fatal_recall"],errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(precision).all() or not np.isfinite(recall).all() or np.any((precision<0)|(precision>1)|(recall<0)|(recall>1)):
            return None
        denom=4*precision+recall
        f2=np.divide(5*precision*recall,denom,out=np.zeros_like(denom),where=denom>0)
        utility=np.where(np.isfinite(utility),utility,.5*f1+.5*f2)
    if not np.isfinite(utility).all() or np.any((utility<0)|(utility>1)):
        return None
    score=dict(zip(keys,utility))
    ranked=sorted(score,key=lambda k:(score[k],expected[k]),reverse=True)
    # Verify the exported values reproduce the thesis's winning combination and top three scores.
    if ranked[0]!=("CatBoost","No balancing") or set(ranked[:3])!={(m,b) for m,b,_ in REPORT_TOP_UTILITY}:
        return None
    if any(abs(score[(m,b)]-u)>.001 for m,b,u in REPORT_TOP_UTILITY):
        return None
    return score


def load_matching_utility():
    """Only the small results table is needed for the matrix; no collision CSV/model read."""
    for name in export_candidates(PRIMARY_RES,"STATS19_All_15_Experiments.csv"):
        path=Path(folder)/name
        if not path.is_file():
            continue
        try:
            version=stamp(name)
            issue=csv_export_issue(folder,name,version,("Set","Rule","Model","Method","Macro_F1"))
            if issue:
                continue
            scores=training_utility_matrix(read(name,folder,version))
            if scores is not None:
                return scores,name
        except (ExportReadError,OSError,ValueError,TypeError,KeyError):
            continue
    return None,None


def experiment_score_matrix(scores, label):
    """A full-width, five-row visual comparison of all 15 scores."""
    head='<tr><th scope="col">Imbalance option</th>'+''.join(f'<th scope="col">{html.escape(m)}</th>' for m in MODEL_ORDER)+'</tr>'
    lines=[]
    percent_view=label in ("Test accuracy","Test Fatal recall","Test Serious recall")
    ceiling=1.0 if percent_view else (.35 if label=="OOF utility" else .50)
    ceiling=max(ceiling,max(scores.values()))
    for method in REPORT_METHODS:
        row=[f'<th scope="row">{html.escape(method)}</th>']
        for model in MODEL_ORDER:
            key=(model,method)
            value=float(scores[key])
            selected=key==("CatBoost","No balancing")
            color=ACCENT if selected else (RED if label=="Test Fatal recall" else (ORANGE if label=="Test Serious recall" else CYAN))
            display=f"{value:.1%}" if percent_view else f"{value:.3f}"
            star='<span class="ai-exp-star" title="Selected by training OOF utility">★</span>' if selected else ""
            row.append(f'<td class="{"ai-winner" if selected else ""}"><div class="ai-exp-value">{display}{star}</div>'
                       f'<div class="ai-exp-track"><div class="ai-exp-fill" style="--bar-color:{color};width:{value/ceiling*100:.2f}%"></div></div></td>')
        lines.append('<tr>'+''.join(row)+'</tr>')
    st.markdown('<div class="ai-exp-wrap"><table class="ai-exp-table"><thead>'+head+'</thead><tbody>'+''.join(lines)
                +'</tbody></table></div>',unsafe_allow_html=True)


def experiment_heatmap(utility):
    """All 15 combinations x six metrics, with real values and column-relative shading."""
    keys=[(m,b) for m in MODEL_ORDER for b in REPORT_METHODS]
    # Table 4.5 supplies three verified utility values when the full matching CSV is absent.
    util=utility if utility is not None else {(m,b):u for m,b,u in REPORT_TOP_UTILITY}
    metrics=[
        ("OOF utility",util,False),
        ("OOF macro F1",{(m,b):o for m,b,o,_ in REPORT_TEST_ROWS},False),
        ("Test macro F1",{(m,b):t for m,b,_,t in REPORT_TEST_ROWS},False),
        ("Test accuracy",{(m,b):a for m,b,a in REPORT_ACCURACY_ROWS},True),
        ("Test Fatal recall",{(m,b):f for m,b,f,_ in REPORT_RECALL_ROWS},True),
        ("Test Serious recall",{(m,b):r for m,b,_,r in REPORT_RECALL_ROWS},True),
    ]
    # Scores have different distributions: colour expresses observed range within each
    # metric, not differences across metrics. Keep real numerical values in every cell.
    palette=[("#303741","#FFFFFF"),("#50504A","#FFFFFF"),("#78603E","#FFFFFF"),
             ("#AD7A27","#161616"),("#D59A24","#161616"),(ACCENT,"#161616")]
    bounds=[]
    for _,scores,_ in metrics:
        valid=[float(scores[k]) for k in keys if k in scores]
        bounds.append((min(valid),max(valid)))
    head=('<tr><th class="ai-heat-label" rowspan="2" scope="col">Experiment</th>'
          '<th class="ai-heat-group" colspan="2" scope="colgroup">Training · OOF</th>'
          '<th class="ai-heat-group" colspan="4" scope="colgroup">Held-out test</th></tr><tr>')
    head+=''.join(f'<th scope="col">{html.escape(label)}</th>' for label,_,_ in metrics)+'</tr>'
    rows=[]
    for i,(model,method) in enumerate(keys):
        key=(model,method)
        selected=key==("CatBoost","No balancing")
        row_cls="ai-heat-selected" if selected else ("ai-heat-start" if i and i%len(REPORT_METHODS)==0 else "")
        star=" ★ Selected" if selected else ""
        row=[f'<th class="ai-heat-label" scope="row">{html.escape(model+star)}<small>{html.escape(method)}</small></th>']
        for j,(label,scores,percent) in enumerate(metrics):
            if key not in scores:
                row.append('<td class="ai-heat-missing" title="OOF utility not reported; matching experiment CSV required">—</td>')
                continue
            value=float(scores[key])
            lo,hi=bounds[j]
            t=(value-lo)/(hi-lo) if hi>lo else .5
            idx=max(0,min(len(palette)-1,int(t*(len(palette)-1)+.5)))
            bg,fg=palette[idx]
            display=f"{value:.1%}" if percent else f"{value:.3f}"
            tip=html.escape(f"{model} · {method} · {label}: {display}",quote=True)
            row.append(f'<td style="background:{bg};color:{fg}" title="{tip}">{display}</td>')
        rows.append(f'<tr class="{row_cls}">'+''.join(row)+'</tr>')
    legend=('<div class="ai-heat-legend"><span>Lower · charcoal</span>'+
            ''.join(f'<i style="background:{bg}" aria-hidden="true"></i>' for bg,_ in palette)+
            '<span>Higher · amber (within each metric)</span>'
            '<span><i style="border:2px solid var(--accent)"></i>Selected model</span>'
            '<span>— Not available</span></div>')
    return legend+'<div class="ai-heat-wrap"><table class="ai-heat-table" aria-label="Heatmap of 15 experiments across six metrics"><thead>'+head+'</thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def render_model_selection():
    """Keep the full selection comparison visible on one page, with clear metric provenance."""
    st.markdown('<div class="ai-selection"><div><div class="ai-selection-name">CatBoost <span class="ai-selected-label">SELECTED</span></div>'
                '<div class="ai-selection-sub">No balancing · tuned decision rule</div></div>'
                '<div class="ai-selection-score">0.312<small>Winning OOF utility</small></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="ai-utility-top"><span><span class="ai-muted">2nd</span> CatBoost · SMOTE <b>0.306</b></span>'
                '<span><span class="ai-muted">3rd</span> Random Forest · Class weights <b>0.301</b></span></div>',unsafe_allow_html=True)
    utility,source=load_matching_utility()
    options=(["OOF utility"] if utility is not None else [])+["OOF macro F1","Test macro F1","Test accuracy","Test Fatal recall","Test Serious recall"]
    measure=st.radio("Compare all 15 experiments by", options, horizontal=True, key="model_matrix_measure")
    if measure=="OOF utility":
        scores=utility
    elif measure=="OOF macro F1":
        scores={(m,b):oof for m,b,oof,_ in REPORT_TEST_ROWS}
    elif measure=="Test macro F1":
        scores={(m,b):test for m,b,_,test in REPORT_TEST_ROWS}
    elif measure=="Test accuracy":
        scores={(m,b):accuracy for m,b,accuracy in REPORT_ACCURACY_ROWS}
    elif measure=="Test Fatal recall":
        scores={(m,b):fatal for m,b,fatal,_ in REPORT_RECALL_ROWS}
    else:
        scores={(m,b):serious for m,b,_,serious in REPORT_RECALL_ROWS}
    experiment_score_matrix(scores,measure)
    if st.checkbox("Show full experiment heatmap (15 experiments × 6 metrics)", value=False, key="model_show_heatmap"):
        st.markdown("**All experiments · six-metric heatmap**")
        st.markdown(experiment_heatmap(utility),unsafe_allow_html=True)
        st.caption("Brighter amber means a higher score relative to the other available scores in the same column; charcoal indicates lower scores. Exact values are shown; colours cannot be compared across different metrics. The gold outline marks the training-selected CatBoost, not the highest score in every column.")
    if measure in ("Test Fatal recall","Test Serious recall"):
        severity="Fatal" if measure=="Test Fatal recall" else "Serious"
        st.caption(f"Recall = percentage of actual {severity} collisions correctly identified. All 15 test scores, thesis Table 4.6.")
        high=max(scores,key=scores.get)
        selected_score=scores[("CatBoost","No balancing")]
        st.caption(f"Highest {severity} recall: {high[0]} · {high[1]} ({scores[high]:.1%}). Selected CatBoost: {selected_score:.1%}. The winner was chosen using training utility, not a single test recall.")
    elif measure=="Test accuracy":
        st.caption("Accuracy is the percentage of correct classifications across all classes. CatBoost + SMOTE has the highest test accuracy (75.7%); the selected CatBoost without balancing has 73.1%. Both are below the 82.3% Always-Slight baseline. Selection was based on training OOF utility, not test accuracy (thesis Table 4.6).")
    elif measure=="Test macro F1":
        st.caption("All test results are from the 100,000 unseen collisions. These results were not used to choose the model.")
    elif measure=="OOF utility":
        st.caption(f"All 15 training OOF utility values from the matching notebook export: {source}.")
    else:
        st.caption("All 15 training OOF macro F1 scores from thesis Table 4.6. OOF macro F1 is not the same as selection utility.")
    if utility is None:
        st.caption("The thesis reports OOF utility for the top 3 only (Table 4.5). When opened, the heatmap shows those three documented utilities and marks the other 12 as unavailable. Add the matching full experiment CSV to automatically fill them.")
    st.markdown('<div class="ai-method-note"><b>How CatBoost was selected:</b> tune the 15 combinations using training folds, '
                'calculate utility from OOF predictions, and choose the highest score before testing. '
                '<b>Utility = 0.5 × Macro F1 + 0.5 × Fatal F2.</b> '
                'The star marks the training-selected final model in every view.</div>',unsafe_allow_html=True)


def model_page():
    with keyed("page_model"):
        hero("Model", "Why CatBoost was selected",
             "15 model and imbalance combinations were compared on training data. The winning model was evaluated on 100,000 unseen collisions.",
             chips=["3 algorithms × 5 options","CatBoost · No balancing · Tuned rule"])
        section("Model selection", None, n="1")
        render_model_selection()
        # A compact explanation of the tuned rule, not another row of large cards.
        st.markdown("**Tuned decision rule**")
        st.markdown('<div class="ai-rule-strip"><span>Fatal <b>20.38×</b></span><span>Serious <b>3.25×</b></span>'
                    '<span>Slight <b>1.00×</b></span></div>',unsafe_allow_html=True)
        st.caption("Multiply class scores by these weights and select the highest weighted score. Tuned on training OOF predictions only.")
        with st.expander("Decision rule: before vs after tuning",expanded=False):
            # Use specific green delta badges in the table rather than four more metric boxes.
            rows=[("Macro F1",.345,.432),("Fatal recall",.017,.304),("Serious recall",.056,.363)]
            body=[]
            for label,before,after in rows:
                body.append(f'<tr><th scope="row">{label}</th><td>{before:.3f}</td><td>{after:.3f}</td>'
                            f'<td>{delta_badge(f"+{after-before:.3f}","up")}</td></tr>')
            st.markdown('<div class="tbl-wrap"><table class="tbl"><thead><tr><th>OOF metric</th>'
                        '<th>Default</th><th>Tuned</th><th>Increase</th></tr></thead><tbody>'
                        +''.join(body)+'</tbody></table></div>',unsafe_allow_html=True)
        section("Final model evaluation", "100,000 unseen test collisions", n="2")
        metric_cards([
            ("Macro F1","0.440","+0.139","up","Baseline 0.301",ACCENT),
            ("Fatal recall","33.0%","+33.0 pp","up","Baseline 0.0%",ACCENT),
            ("Serious recall","37.2%","+37.2 pp","up","Baseline 0.0%",ACCENT),
            ("Accuracy","73.1%","−9.2 pp","down","Baseline 82.3%",ACCENT),
        ])
        key_point("CatBoost improves macro F1 and detects more Fatal and Serious collisions. Accuracy decreases because the model no longer predicts only the majority class. <b>pp</b> = percentage points.")
        left,right=panel_pair([1,1])
        with left:
            st.markdown("**Fatal vs Serious recall by model**")
            rows=pd.DataFrame(REPORT_TEST_ROWS,columns=["Model","Imbalance option","OOF macro F1","Test macro F1"])
            bests=rows.loc[rows.groupby("Model")["Test macro F1"].idxmax()].set_index("Model").loc[MODEL_ORDER].reset_index()
            recall=pd.DataFrame(REPORT_RECALL_ROWS,columns=["Model","Imbalance option","Fatal recall","Serious recall"])
            comparison=bests.merge(recall,on=["Model","Imbalance option"],how="left")
            fig=go.Figure()
            for label,color in (("Fatal recall",RED),("Serious recall",ORANGE)):
                vals=comparison[label].to_numpy()
                fig.add_trace(go.Bar(name=label,x=comparison["Model"],y=vals,marker_color=color,
                                     text=[f"{v:.1%}" for v in vals],textposition="outside",
                                     customdata=comparison[["Imbalance option","Test macro F1"]],
                                     hovertemplate="%{x}<br>%{fullData.name}: %{y:.1%}<br>%{customdata[0]}<br>Macro F1: %{customdata[1]:.3f}<extra></extra>"))
            style(fig,300)
            fig.update_layout(barmode="group",margin=dict(l=20,r=15,t=12,b=70),
                              legend=dict(orientation="h",y=-.2,x=0),showlegend=True)
            fig.update_yaxes(range=[0,.50],tickformat=".0%",title="Recall")
            fig.update_xaxes(title=None)
            show(fig)
            html_table(comparison.set_index("Model")[["Imbalance option","Test macro F1"]],{"Test macro F1":"{:.3f}"},highlight_max=True)
            st.caption("Comparison uses each algorithm's highest test macro F1 configuration. All 15 Fatal and Serious recall results are available in the selection matrix above.")
            st.caption("CatBoost has the highest recall for both classes among these three configurations, not necessarily across all 15 trials.")
        with right:
            st.markdown("**Confusion matrix · CatBoost**")
            cm=pd.DataFrame(REPORT_CONFUSION,index=SEV_ORDER,columns=SEV_ORDER)
            fig=go.Figure(go.Heatmap(z=cm.values,x=SEV_ORDER,y=SEV_ORDER,
                                     colorscale=[[0,"#E6E9EE"],[1,ACCENT]],zmin=0,zmax=100,
                                     text=[[f"{v}%" for v in row] for row in REPORT_CONFUSION],
                                     texttemplate="%{text}",textfont=dict(color="#172033",size=16),showscale=False,
                                     hovertemplate="Actual %{y}<br>Predicted %{x}: %{z}%<extra></extra>"))
            fig.update_yaxes(title="Actual severity",autorange="reversed")
            fig.update_xaxes(title="Predicted severity")
            style(fig,300)
            fig.update_layout(margin=dict(l=15,r=15,t=8,b=38))
            show(fig)
            st.caption("The diagonal shows correct predictions within each actual severity class. Rounded percentages may sum to 99%.")
        st.caption("Reported FYP results · thesis Sections 3.7.4, 3.8.5, 4.3.4 and 4.4; Tables 4.5–4.8.")


# ================================================================= navigation (3 pages)
brand_bar()
PAGES = [
    st.Page(overview, title="Dashboard", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(model_page, title="Model", icon=":material/model_training:", url_path="model"),
    st.Page(predictor, title="Predict", icon=":material/online_prediction:", url_path="predict"),
]
try:
    nav = st.navigation(PAGES, position="top")
except TypeError:  # Streamlit 1.36 - 1.45: menu goes to the sidebar (hamburger button on phones)
    nav = st.navigation(PAGES)
appearance_switch()
nav.run()

st.caption("AccidentIQ · UK DfT STATS19, Great Britain, 2006–2025 · FYP research presentation. Live functions require matching original exports.")
data_settings()
