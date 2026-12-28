"""BAI1033 Final Project - Group 4 SceneSort - Natural scene image classification.

Run locally:  python -m streamlit run Group4_SceneSort_FinalProjectApp.py
The app never trains anything. It loads the files that the notebook saved in the folder "artifacts":
  model.keras           the trained network, used when Keras and TensorFlow are installed
  network_weights.npz   the same trained weights as plain arrays, used when they are not
  results.json          all scores
  app_data.npz          the photos and cluster results

This file has five parts: 1. loading, 2. design, 3. building blocks, 4. the six pages, 5. navigation.
"""
import base64
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ART = Path(__file__).parent / "artifacts"

# The six pages of the project brief, each with the question that it answers
STORY = {
    "Problem & Stakeholder": "Can a computer tag your outdoor photos?",
    "Data": "What did the network learn from?",
    "Models": "Which model tags photos better?",
    "Diagnosis": "Is the network learning, or just memorising?",
    "Insights": "What does the computer group together on its own?",
    "Recommendation": "What should you do?",
}
PAGES = list(STORY)

# Colours: deep blue and gold, after the two times of day that photographers like most (blue hour and golden hour).
# Blue always means "the neural network", slate is what we compare it with, and gold means "look here".
NIGHT, BLUE, GOLD, SLATE, INK, SOFT = "#0E2747", "#1757AC", "#FFB545", "#8696AE", "#12233D", "#51617A"
# One colour per scene, tested so that colour-blind visitors can tell them apart
SCENE_COLOUR = {"buildings": "#E77F3E", "forest": "#18692E", "glacier": "#4BC8D5",
                "mountain": "#5836A6", "sea": "#4595E8", "street": "#BD4B87"}


def logo():
    """Six squares in the six scene colours: photos sorted into six scenes."""
    image = Image.new("RGBA", (96, 96))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([0, 0, 95, 95], 20, fill="white")
    for i, colour in enumerate(SCENE_COLOUR.values()):
        x, y = 13 + (i % 3) * 25, 25 + (i // 3) * 25
        draw.rounded_rectangle([x, y, x + 20, y + 20], 5, fill=colour)
    return image


st.set_page_config(page_title="SceneSort: automatic scene tags for outdoor photos", page_icon=logo(),
                   layout="wide", initial_sidebar_state="collapsed")


# =====================================================================================================
# 1. LOADING (each file is read once, then kept in memory)
# =====================================================================================================
@st.cache_data(show_spinner="Loading results...")
def load_results():
    return json.loads((ART / "results.json").read_text())


@st.cache_resource(show_spinner="Loading photos...")
def load_arrays():
    with np.load(ART / "app_data.npz") as z:
        return {k: z[k] for k in z.files}


def forward_pass(x, W):
    """What the trained network computes: fixed first step -> ReLU layer -> ReLU layer -> softmax."""
    x = x @ W["pca_W"] + W["pca_b"] if "pca_W" in W else x - W["mean_image"]
    for name in ["hidden_1", "hidden_2"]:
        x = np.maximum(0, x @ W[name + "_W"] + W[name + "_b"])
    z = x @ W["class_probabilities_W"] + W["class_probabilities_b"]
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@st.cache_resource(show_spinner="Loading the saved neural network (first visit only)...")
def load_network():
    """Return a function: pixels (1, n) -> six probabilities. Both routes use the same trained weights."""
    try:
        import keras
        net = keras.models.load_model(ART / "model.keras", compile=False)
        net(np.zeros((1, net.input_shape[1]), "float32"))      # warm-up, so the first prediction is fast
        return lambda x: np.asarray(net(x, training=False))
    except Exception:                                          # no TensorFlow on this computer
        with np.load(ART / "network_weights.npz") as z:
            W = {k: z[k] for k in z.files}
        return lambda x: forward_pass(x, W)


if not (ART / "results.json").exists():
    st.error("The folder `artifacts` was not found next to this file. Run the notebook first, then copy "
             "its `artifacts` folder to the same place as this file.")
    st.stop()

R, A = load_results(), load_arrays()
NET = load_network()
CLASSES, TARGET, SURE = R["classes"], R["target_recall"], R["confidence"]["threshold"]
NN, BASE = "Neural network", "Baseline"
cv_nn, cv_base, test_nn, test_base = R["cv"][NN], R["cv"][BASE], R["test"][NN], R["test"][BASE]
recall = pd.Series(R["per_class"][f"{NN} recall"]).loc[CLASSES]
precision = pd.Series(R["per_class"][f"{NN} precision"]).loc[CLASSES]
ready, review = list(recall.index[recall >= TARGET]), list(recall.index[recall < TARGET])


def preprocess_image(img, size, colour):
    """Same steps as the notebook: convert mode, resize, scale to 0-1, flatten."""
    img = img.convert("RGB" if colour else "L").resize((size, size), Image.Resampling.BILINEAR)
    return (np.asarray(img, dtype="float32") / 255.0).ravel()


def predict(img):
    """One photo -> six probabilities, one per scene."""
    x = preprocess_image(img, R["input"]["size"], R["input"]["colour"])
    return NET(x[None])[0]


# =====================================================================================================
# 2. DESIGN (one style sheet: it changes how things look, never what they do)
# =====================================================================================================
# Lexend is a free Google font that was designed to be easy to read. Without internet, Streamlit's own font is used.
STYLE = f"""@import url("https://fonts.googleapis.com/css2?family=Lexend:wght@400..700&display=swap");
:root{{--night:{NIGHT};--blue:{BLUE};--gold:{GOLD};--slate:{SLATE};--ink:{INK};--soft:{SOFT};
  --line:#DBE3ED;--haze:#F4F6FA;--pale:#E1E8F1;--head:"Lexend","Source Sans",sans-serif}}
""" + """
/* Page frame */
.stApp{background:var(--haze);color:var(--ink)}
[data-testid="stHeader"]{background:none;color:#fff}
[data-testid="stHeader"],[data-testid="stToolbar"]{pointer-events:none}
[data-testid="stHeader"] button{pointer-events:auto;color:#fff}
[data-testid="stToolbarActions"],[data-testid="stAppDeployButton"],[data-testid="stMainMenu"]{display:none}
.stApp [data-testid="stMainBlockContainer"]{max-width:1240px;padding:0 32px;margin:0 auto}
.stApp h1,.stApp h2,.stApp h3{font-family:var(--head);color:var(--ink);letter-spacing:-.02em;text-wrap:balance;margin:0}
.stApp h2{font-size:1.75rem;font-weight:600;line-height:1.25;padding:0 0 14px}
.stApp h3{font-size:1.25rem;font-weight:600;line-height:1.3;padding:12px 0 10px}
.st-key-body{padding:64px 0 88px}
.st-key-body .stMarkdown :is(p,li),.st-key-body .stHtml p{font-size:1.1rem;line-height:1.62;max-width:66ch}
.stApp .stHtml p{margin:0}
.stApp .stHtml p.lead{padding-bottom:12px}
.st-key-body [data-testid="stCaptionContainer"]{opacity:1;color:var(--soft)}
.st-key-body [data-testid="stCaptionContainer"] p{font-size:1rem;line-height:1.5}
.icon{font-family:"Material Symbols Rounded";font-weight:400;line-height:1;letter-spacing:0;text-transform:none;white-space:nowrap;font-feature-settings:"liga"}

/* Dark bands: brand, six steps, question and answer, and the footer. The shadow paints them to both edges of the window. */
.st-key-brand,.st-key-steps,.st-key-top,.st-key-foot{--ink:#fff;--soft:#C9D6E8;--blue:#7DB1F7;--pale:rgba(255,255,255,.14);--line:rgba(255,255,255,.18);
  background:var(--night);color:#fff;box-shadow:0 0 0 100vmax var(--night);clip-path:inset(-1px -100vmax)}
.st-key-brand{clip-path:inset(-100vmax -100vmax 0);padding:14px 0 6px}
.brand{display:flex;align-items:center;gap:12px;font:600 1.3rem var(--head);letter-spacing:-.02em}
.brand img{width:34px;height:34px;display:block}
[data-testid="stLayoutWrapper"]:has(>.st-key-steps){position:sticky;top:0;z-index:50}
.st-key-steps{padding:8px 0 12px}
.st-key-steps [role="radiogroup"]{display:flex;flex-flow:row nowrap;gap:0;width:100%;counter-reset:step}
.st-key-steps [role="radiogroup"]>*{display:flex;flex-direction:row;align-items:center;flex:1 1 auto;counter-increment:step}
.st-key-steps [role="radiogroup"]>:last-child{flex:0 0 auto}
.st-key-steps [role="radiogroup"]>:not(:last-child)::after{content:"";flex:1;min-width:8px;height:2px;margin:0 12px;border-radius:2px;background:rgba(255,255,255,.22)}
.st-key-steps label{padding:7px 0;margin:0;cursor:pointer;border-radius:999px}
.st-key-steps label p{display:flex;align-items:center;gap:9px;margin:0;font:500 1rem var(--head);letter-spacing:-.01em;white-space:nowrap;color:var(--soft)}
.st-key-steps label p::before{content:counter(step);display:grid;place-items:center;width:30px;height:30px;border-radius:50%;border:2px solid rgba(255,255,255,.38);font-size:.9rem;box-sizing:border-box}
.st-key-steps label:hover p{color:#fff}
.st-key-steps label:has(input:checked) p{color:#fff;font-weight:600}
.st-key-steps label:has(input:checked) p::before{background:var(--gold);border-color:var(--gold);color:var(--night)}
.st-key-steps [role="radiogroup"]>:has(~* input:checked) p::before{border-color:var(--gold)}
.st-key-steps [role="radiogroup"]>:has(~* input:checked)::after{background:var(--gold)}
.st-key-top{padding:36px 0 60px}
.st-key-top h1{font-size:clamp(2.1rem,3.7vw,3.05rem);font-weight:600;line-height:1.14;padding:0}
.stApp .st-key-top .answer{color:#D7E1EF;font-size:clamp(1.15rem,1.55vw,1.32rem);line-height:1.52;margin:18px 0 6px}
.answer b{color:#fff;font-weight:600}
.st-key-foot{clip-path:inset(-1px -100vmax -100vmax);padding:44px 0 36px}
.next{font:600 1.5rem/1.3 var(--head);letter-spacing:-.02em}
.credits{border-top:1px solid var(--line);margin-top:28px;padding-top:20px;font-size:.98rem;line-height:1.6;color:var(--soft)}

/* First page: mixed photos sort themselves into six scenes, once */
.wall{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px}
.wall b{font:500 .8rem var(--head);color:var(--night);background:#fff;border-radius:6px;padding:5px 0;text-align:center;animation:show .4s 1.7s both}
.wall b::before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:var(--c)}
.wall img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block;animation:sort 1.1s cubic-bezier(.6,0,.2,1) calc(.6s + var(--x)*70ms) both}
@keyframes sort{from{transform:translate(calc(var(--dx)*(100% + 8px)),calc(var(--dy)*(100% + 8px)))}}
@keyframes show{from{opacity:0}}
@media (prefers-reduced-motion:reduce){.wall b,.wall img{animation:none}}

/* Buttons and choices. Every choice is a normal radio button that is drawn as a pill. */
.stApp .stButton button{border-radius:999px;min-height:48px;padding:8px 24px;border:1.5px solid rgba(255,255,255,.5);background:none;color:#fff}
.stApp .stButton button:hover{border-color:#fff;background:rgba(255,255,255,.1);color:#fff}
.stApp .stButton button[kind="primary"]{background:var(--gold);border-color:var(--gold);color:var(--night)}
.stApp .stButton button[kind="primary"]:hover{background:#FFC567;border-color:#FFC567;color:var(--night)}
.stApp .stButton button p{font:500 1rem var(--head)}
.stApp .st-key-brand button{min-height:42px;padding:4px 20px}
.stApp button:focus-visible,.stApp label[data-focus-visible]{outline:3px solid var(--gold);outline-offset:3px}
.st-key-steps label[data-focus-visible]{outline-offset:6px}
[data-testid="stRadioOption"]>div>div:first-child:not([data-testid]),label[data-baseweb="radio"]>div:first-child{display:none}
.st-key-body [role="radiogroup"]{display:flex;flex-flow:row wrap;gap:10px 8px}
.st-key-body [role="radiogroup"] label{padding:9px 18px;margin:0;border:1.5px solid #C2CEDE;border-radius:999px;background-color:#fff;cursor:pointer}
.st-key-body [role="radiogroup"] label:hover{border-color:var(--blue)}
.st-key-body [role="radiogroup"] label:has(input:checked){background-color:var(--blue);border-color:var(--blue)}
.st-key-body [role="radiogroup"] label:has(input:checked) p{color:#fff}
.st-key-body [data-testid="stWidgetLabel"] p{font-weight:600;font-size:1.02rem;color:var(--ink)}

/* White panel = something to play with. A gold hand always marks it. */
[class*="st-key-turn"]{background:#fff;border:1px solid var(--line);border-radius:18px;padding:28px 32px 32px}
.stApp .stHtml p.turn{display:flex;align-items:center;gap:14px;font:500 1.2rem/1.4 var(--head);letter-spacing:-.01em;max-width:none}
.turn .icon{display:grid;place-items:center;flex:none;width:44px;height:44px;border-radius:50%;background:var(--gold);color:var(--night);font-size:26px}
.turn b{font-weight:600}

/* Photos and tags */
.photos{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:14px}
.n3{--n:3}.n5{--n:5}.n6{--n:6}
figure{margin:0}
.photo{position:relative}
.photo img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:10px;display:block}
.tag{display:inline-flex;align-items:center;gap:7px;padding:4px 10px 4px 8px;border-radius:6px;background:#fff;color:var(--night);font:500 .88rem/1.3 var(--head)}
.tag::before{content:"";width:11px;height:11px;border-radius:3px;background:var(--c)}
.photo .tag{position:absolute;left:8px;bottom:8px;box-shadow:0 1px 4px rgba(14,39,71,.35)}
.photos figcaption{font-size:.98rem;line-height:1.35;color:var(--soft);padding-top:7px}
.photos figcaption b{color:var(--ink);font-weight:600}
.found .photo::after{content:"\\2713";position:absolute;right:7px;bottom:7px;width:26px;height:26px;border-radius:50%;background:#14663E;color:#fff;font-weight:700;font-size:16px;line-height:26px;text-align:center}
.missed img,.lost img{opacity:.35;filter:grayscale(1)}
.lost .photo{border-radius:10px;outline:2px dashed var(--slate);outline-offset:-1px}
.search{display:flex;align-items:center;gap:12px;height:54px;padding:0 20px;margin-bottom:16px;border-radius:999px;background:#fff;border:1.5px solid #C2CEDE;font:500 1.15rem var(--head)}
.search .icon{font-size:26px;color:var(--soft)}
.blend .photo img{border-radius:10px 10px 0 0}
.blend i{display:block;height:28px;border-radius:0 0 10px 10px}

/* Numbers as simple pictures */
.big{font:600 2.7rem/1.1 var(--head);letter-spacing:-.03em;color:var(--ink);padding-bottom:12px}
.big small{font-size:1.12rem;font-weight:500;letter-spacing:-.01em;color:var(--soft)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px 40px}
.pair .big{padding:18px 0 4px}
.pair p{color:var(--soft);font-size:1.05rem;line-height:1.45}
.pair p b{color:var(--ink)}
.hundred{display:grid;grid-template-columns:repeat(10,1fr);gap:4px}
.hundred.wide{grid-template-columns:repeat(20,1fr)}
.hundred i{aspect-ratio:1;border-radius:3px;background:var(--pale)}
.hundred i.on{background:var(--c)}
.parts{display:flex;gap:2px;height:42px}
.parts span{display:flex;align-items:center;min-width:3px;padding-left:12px;box-sizing:border-box;border-radius:5px;font:600 1rem var(--head);white-space:nowrap}
.parts span:empty{padding:0}
.key{display:flex;flex-wrap:wrap;gap:4px 22px;padding-top:12px;font-size:1.02rem;color:var(--soft)}
.key span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:8px;background:var(--c)}
.gap+.gap{padding-top:26px}
.bars{display:grid;grid-template-columns:max-content 1fr max-content;gap:12px 16px;align-items:center;font-size:1.05rem}
.bars .n{font-weight:600;font-variant-numeric:tabular-nums}
.track{position:relative;height:16px;border-radius:4px;background:var(--pale)}
.track i{position:absolute;inset:0 auto 0 0;border-radius:4px;background:var(--c,var(--blue))}
.track u{position:absolute;top:-5px;bottom:-5px;width:2px;background:var(--ink)}
.groups{display:grid;grid-template-columns:max-content 1fr;gap:10px 18px;align-items:center;font-size:1.05rem}
.groups small{color:var(--soft);font-size:.98rem}
.piles{display:grid;grid-template-columns:1fr 1fr;gap:26px 32px}
.piles p{padding-bottom:9px;font-size:1.02rem;line-height:1.4;color:var(--soft)}
.piles p b{font:600 1.05rem var(--head);color:var(--ink)}
.piles .photos{--n:6;gap:4px}
.piles .photo img{border-radius:5px}

/* How it works, readiness list, verdicts, next steps */
.flow{display:grid;gap:14px}
.flow>div{display:grid;grid-template-columns:104px 1fr 1.25fr;gap:20px;align-items:center;background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px 20px 14px 14px}
.flow img{width:104px;height:104px;border-radius:10px;object-fit:cover;display:block}
.flow .tag{border:1px solid var(--line);font-size:1.05rem;padding:6px 14px 6px 11px;margin-bottom:6px}
.says{display:grid;gap:18px}
.say{display:flex;align-items:center;gap:14px;font-size:1.1rem;line-height:1.45}
.say .icon{flex:none;display:grid;place-items:center;width:40px;height:40px;border-radius:50%;font-size:23px;background:#DCE8F8;color:#1757AC}
.ok .icon{background:#DDF1E5;color:#14663E}
.ask .icon{background:#FFE9C4;color:#7A4E00}
.bad .icon{background:#FBE1DD;color:#A32B1E}
.scenes>div{display:grid;grid-template-columns:52px 96px 1fr 34px 150px;gap:16px;align-items:center;padding:9px 0;border-top:1px solid var(--line);font-size:1.05rem}
.scenes>div:first-child{border-top:0}
.stApp .stHtml p.note{color:var(--soft);font-size:1.02rem;padding-top:10px}
.scenes img{width:52px;height:52px;border-radius:8px;object-fit:cover;display:block}
.scenes b{font:600 1.05rem var(--head)}
.scenes .say{font-size:1.02rem;gap:10px}
.scenes .say .icon{width:32px;height:32px;font-size:19px}
.result{display:grid;grid-template-columns:minmax(0,230px) 1fr;gap:28px;align-items:center}
.result .photo img{aspect-ratio:auto;max-height:320px}
.result .photo .tag{font-size:1.1rem;padding:6px 14px 6px 11px}
.result .big small{display:block;padding-top:6px}
.result .say+.say{margin-top:14px}
.gauge{padding:4px 0 40px}
.gauge .track{height:18px}
.gauge em{position:absolute;top:25px;transform:translateX(-50%);font-style:normal;font-size:.98rem;color:var(--soft);white-space:nowrap}
.stApp .plan{display:grid;grid-template-columns:repeat(4,1fr);gap:28px;margin:0;padding:0;list-style:none;counter-reset:plan}
.plan li{counter-increment:plan;font-size:1.08rem;line-height:1.55;margin:0;padding:0}
.plan li::before{content:counter(plan);display:grid;place-items:center;width:38px;height:38px;margin-bottom:12px;border-radius:50%;background:var(--night);color:#fff;font:600 1.05rem var(--head)}

/* Tables, upload box, test photos */
.matrix{border-collapse:separate;border-spacing:3px;width:100%;table-layout:fixed;font-size:1rem}
.matrix th{font-weight:500;color:var(--soft);padding:4px 2px;text-align:center;overflow-wrap:anywhere}
.matrix th[scope="row"]{text-align:right;padding-right:8px}
.matrix td{text-align:center;height:48px;border-radius:5px;font-variant-numeric:tabular-nums}
.matrix td.hit{font-weight:600}
.st-key-body [data-testid="stTable"] table{font-size:1.05rem;background:#fff}
.st-key-body [data-testid="stTable"] :is(td,th){padding:9px 14px}
.st-key-body [data-testid="stExpander"] details{border:1px solid var(--line);border-radius:14px;background:#fff}
.st-key-body [data-testid="stExpander"] summary p{font-size:1.05rem;font-weight:600}
.st-key-body [data-testid="stFileUploaderDropzone"]{border:2px dashed #A9BBD2;border-radius:14px;background:var(--haze);padding:16px 20px}
.st-key-body .st-key-pick [role="radiogroup"]{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.st-key-body .st-key-pick [role="radiogroup"] label{display:block;width:100%;aspect-ratio:1;padding:0;border:0;border-radius:10px;background-color:var(--pale);background-size:cover}
.st-key-body .st-key-pick [role="radiogroup"] label:has(input:checked){outline:4px solid var(--blue);outline-offset:2px}
.st-key-pick [role="radiogroup"]>:first-child{display:none}
.st-key-pick [role="radiogroup"] label:hover{opacity:.85}
.st-key-pick [role="radiogroup"] p{opacity:0;position:absolute}
#try-it{scroll-margin-top:100px}

/* Tablets and phones */
@media (max-width:1120px){.st-key-steps label:not(:has(input:checked)) p{font-size:0;gap:0}}
@media (max-width:900px){
  .stApp [data-testid="stColumn"]{min-width:100%}
  .stApp [data-testid="stHorizontalBlock"]{gap:26px 16px}
  .stApp .plan{grid-template-columns:1fr 1fr}
}
@media (max-width:640px){
  .stApp [data-testid="stMainBlockContainer"]{padding:0 18px}
  .st-key-steps [role="radiogroup"]{justify-content:space-between}
  .st-key-steps [role="radiogroup"]>*{flex:0 0 auto}
  .st-key-steps [role="radiogroup"]>:not(:last-child)::after{display:none}
  .st-key-steps label p{gap:7px;font-size:clamp(.7rem,3.4vw,1rem)}
  .st-key-steps label p::before{width:clamp(24px,7.1vw,30px);height:clamp(24px,7.1vw,30px)}
  .st-key-top{padding:22px 0 40px}
  .st-key-body{padding:44px 0 64px}
  [class*="st-key-turn"]{padding:20px 16px 22px}
  .wall{gap:5px}
  .wall b{font-size:.6rem}
  .wall b::before{display:none}
  .n6{--n:3}
  .n5:has(.lost){--n:3}
  .n5:has(.lost) figure:nth-child(-n+2){display:none}
  .photo .tag{left:5px;bottom:5px;gap:5px;padding:3px 7px 3px 5px;font-size:.74rem}
  .pair{gap:20px}
  .piles{grid-template-columns:1fr}
  .flow>div{grid-template-columns:80px 1fr;gap:12px 16px}
  .flow img{width:80px;height:80px}
  .flow .say{grid-column:1/-1}
  .scenes>div{grid-template-columns:44px 84px 1fr 26px 32px;gap:10px}
  .scenes img{width:44px;height:44px}
  .scenes .say span:last-child{display:none}
  .parts span{padding-left:7px;font-size:.8rem}
  .bars{grid-template-columns:1fr max-content}
  .bars .name{grid-column:1/-1;margin-bottom:-8px}
  .groups{grid-template-columns:1fr;gap:4px}
  .groups .parts{margin-bottom:10px}
  .result{grid-template-columns:1fr}
  .matrix{font-size:.8rem;border-spacing:2px}
  .matrix td{height:38px}
  .matrix th{font-size:.64rem;padding:2px 0;overflow-wrap:normal}
  .matrix th[scope="row"]{padding-right:4px}
  .st-key-body [data-testid="stTable"] :is(td,th){padding:7px 8px;font-size:.95rem}
  .stApp .plan{grid-template-columns:1fr}
}"""


# =====================================================================================================
# 3. BUILDING BLOCKS (small functions that the pages share; most of them return a piece of HTML)
# =====================================================================================================
def pct(x, decimals=0):
    return f"{100 * x:.{decimals}f}%"


def certainty(p):
    """How sure the network is of one photo. It is never completely sure, so this never shows 100%."""
    return f"{100 * p:.0f}%" if p < .995 else f"{min(100 * p, 99.9):.1f}%"


def pm(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def words(items):
    """['a', 'b', 'c'] -> 'a, b and c'"""
    if len(items) < 2:
        return items[0] if items else "no scene"
    return ", ".join(items[:-1]) + " and " + items[-1]


def as_text(img):
    """Turn a picture into text, so that it can be placed inside HTML."""
    kind = "PNG" if img.mode == "RGBA" else "JPEG"
    buffer = io.BytesIO()
    img.save(buffer, kind, quality=85)
    return f"data:image/{kind.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


@st.cache_data(show_spinner=False)
def photo(group, i):
    """Photo number i of a stored group, ready for HTML."""
    return as_text(Image.fromarray(A[group][i]))


def sample(scene, k):
    """Example photo k (0 to 11) of one scene."""
    return photo("sample_images", 12 * CLASSES.index(scene) + k)


def tag(scene):
    return f'<span class="tag" style="--c:{SCENE_COLOUR[scene]}">{scene}</span>'


def picture(src, scene=None, under="", state=""):
    """One photo, if wanted with a scene tag on it and a line of text under it."""
    label = tag(scene) if scene else ""
    text = f"<figcaption>{under}</figcaption>" if under else ""
    return f'<figure class="{state}"><div class="photo"><img src="{src}" alt="">{label}</div>{text}</figure>'


def photos(pictures, columns):
    """A grid of photos with 3, 5 or 6 columns (6 columns become 3 on a phone)."""
    return f'<div class="photos n{columns}">{"".join(pictures)}</div>'


def say(kind, text):
    """A short statement with an icon: ok (go ahead), ask (a person is needed), bad (a mistake) and so on."""
    icon = {"ok": "check", "ask": "person", "bad": "close", "wait": "hourglass_top", "pixels": "grid_on", "network": "hub"}[kind]
    return f'<div class="say {kind}"><span class="icon" aria-hidden="true">{icon}</span><span>{text}</span></div>'


def says(*lines):
    return f'<div class="says">{"".join(lines)}</div>'


def hundred(n, colour="var(--blue)", shape=""):
    """100 small squares with n of them filled: 'n out of 100 photos'."""
    squares = '<i class="on"></i>' * n + "<i></i>" * (100 - n)
    return f'<div class="hundred {shape}" style="--c:{colour}" role="img" aria-label="{n} of 100">{squares}</div>'


def parts(items):
    """One bar in several parts. Each part: (share, text inside, colour, text colour). Small parts stay without text."""
    total = sum(share for share, *_ in items)
    html = ""
    for share, text, colour, text_colour in items:
        if share > 0:
            inside = text if share / total >= .09 else ""
            html += f'<span style="flex:{share} 0 0;background:{colour};color:{text_colour}" title="{text}">{inside}</span>'
    return f'<div class="parts">{html}</div>'


def key(items):
    """What the colours of a bar mean. Each item: (name, colour)."""
    return '<div class="key">' + "".join(f'<span style="--c:{colour}">{name}</span>' for name, colour in items) + "</div>"


def bars(rows):
    """Horizontal bars. Each row: (name, length from 0 to 1, text at the end) and, if wanted, a colour."""
    html = ""
    for name, value, end, *colour in rows:
        html += (f'<span class="name">{name}</span><div class="track"><i style="width:{100 * value:.1f}%;'
                 f'--c:{colour[0] if colour else "var(--blue)"}"></i></div><span class="n">{end}</span>')
    return f'<div class="bars">{html}</div>'


def styled(chart, height):
    """One look for all charts."""
    return (chart.properties(height=height).configure(font="Source Sans", background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor=SOFT, titleColor=SOFT, labelFontSize=14, titleFontSize=14, titleFontWeight="normal",
                            titlePadding=10, gridColor="#E3EAF3", domainColor="#B9C6D8", tickColor="#B9C6D8")
            .configure_legend(labelColor=INK, labelFontSize=14))


def curve_chart(curve, train, val, title):
    """Training and validation line per epoch, with the exact values on mouse-over."""
    n, names = len(curve[train]), ["practice photos (training)", "new photos (validation)"]
    df = pd.DataFrame({"Epoch": list(range(1, n + 1)) * 2, "Value": curve[train] + curve[val], "Photos": [names[0]] * n + [names[1]] * n})
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["Epoch"], empty=False)
    base = alt.Chart(df).encode(
        x=alt.X("Epoch:Q", title="Epoch (one pass through all training photos)", axis=alt.Axis(tickMinStep=1, format="d", grid=False)),
        y=alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("Photos:N", scale=alt.Scale(domain=names, range=[SLATE, BLUE]),
                        legend=alt.Legend(orient="top", title=None, columns=1, symbolType="stroke", symbolStrokeWidth=3)),
        tooltip=["Photos:N", "Epoch:Q", alt.Tooltip("Value:Q", format=".3f")])
    points = base.mark_circle(size=110).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0))).add_params(hover)
    return styled(base.mark_line(strokeWidth=3) + points, 280)


def header(answer, proof):
    """The dark band on top of every page: question and answer on the left, the picture that proves it on the right."""
    left, right = top.columns([5, 6], gap="large", vertical_alignment="center")
    left.html(f'<h1>{STORY[st.session_state.page]}</h1><p class="answer">{answer}</p>')
    right.html(proof)
    return left


def section(title, text):
    """One part of a page: title and text on the left. Returns both sides, so that a picture can go on the right."""
    left, right = st.columns([5, 6], gap="large", vertical_alignment="center")
    left.header(title)
    left.markdown(text)
    return left, right


def your_turn(text):
    """The same sign above everything that visitors can play with."""
    st.html(f'<p class="turn"><span class="icon" aria-hidden="true">touch_app</span><span><b>Your turn.</b> {text}</span></p>')


def meanings(place, **terms):
    """The technical words of a page, explained for visitors who are new to them."""
    with place.expander("What do these words mean?"):
        st.markdown("\n".join(f"- **{word.replace('_', ' ')}:** {meaning}" for word, meaning in terms.items()))


# =====================================================================================================
# 4. THE SIX PAGES (in the order of the project brief)
# =====================================================================================================
@st.cache_data(show_spinner=False)
def photo_wall():
    """24 photos, four per scene. Each one starts in a wrong place and moves to the column of its scene."""
    chosen = {"buildings": (5, 7, 2, 10), "forest": (2, 7, 0, 11), "glacier": (0, 7, 11, 5),
              "mountain": (2, 9, 4, 0), "sea": (6, 1, 9, 4), "street": (1, 6, 7, 11)}
    start = np.random.default_rng(3).permutation(24)
    html = "".join(f'<b style="--c:{SCENE_COLOUR[c]}">{c}</b>' for c in CLASSES)
    for row in range(4):
        for column, scene in enumerate(CLASSES):
            start_row, start_column = divmod(int(start[row * 6 + column]), 6)
            html += (f'<img src="{sample(scene, chosen[scene][row])}" alt="{scene}" '
                     f'style="--x:{column};--dx:{start_column - column};--dy:{start_row - row}">')
    return f'<div class="wall">{html}</div>'


def page_problem():
    left = header("Photos without labels are hard to find again. We trained a neural network, a program that learns from examples, "
                  "to look at an outdoor photo and add one of six scene tags.", photo_wall())
    with left.container(horizontal=True):
        st.button("Test your own photo", type="primary", on_click=go, args=(5, True))
        st.button("See how we did it", on_click=go, args=(1,))

    n = round(100 * test_nn["accuracy"])
    _, right = section("The short answer: partly",
                       f"**{words(ready).capitalize()}** is ready to be tagged automatically. The other {len(review)} scenes still need a person "
                       f"to check them.\n\nA simpler model gets only {100 * test_base['accuracy']:.0f} of 100 photos right.")
    right.html(f'<div class="big">{n} <small>of 100 new photos get the right tag</small></div>{hundred(n, shape="wide")}')

    _, right = section("Who uses this, and what will they decide?",
                       "The **product manager for automatic tagging** at a photo service such as Google Photos. They must decide which scene tags "
                       "can be added **automatically**, and which still need a **person to check** them.\n\nHere is how that would work with two real photos.")
    rows = ""
    for i in (3, 9):                                    # one photo that the network is sure about, and one that it is not
        p = predict(Image.fromarray(A["trial_images"][i]))
        guess, truth = CLASSES[int(p.argmax())], CLASSES[A["trial_labels"][i]]
        verdict = (say("ok", "Sure enough. The tag is added by itself.") if p.max() >= SURE else
                   say("ask", f"Not sure. A person checks it and sees that it is really <b>{truth}</b>."))
        rows += f'<div><img src="{photo("trial_images", i)}" alt=""><div>{tag(guess)}<p>{certainty(p.max())} sure</p></div>{verdict}</div>'
    right.html(f'<div class="flow">{rows}</div>')

    enough = round(10 * TARGET)
    _, right = section("How do we know that a scene is ready?",
                       f"Imagine an album with 10 forest photos. We call a scene **ready** when the network finds at least **{enough} of every 10**. "
                       "This share is called **recall**. Every scene must pass on its own, because a good average can hide a weak scene.\n\n"
                       "To compare models, we use **macro-F1**, a score in which all six scenes count equally.")
    right.html(photos([picture(sample("forest", k), state="found" if i < enough else "missed")
                       for i, k in enumerate((2, 3, 4, 5, 6, 7, 8, 11, 1, 10))], 5))

    # guess and truth still belong to the second photo of the list above
    left, right = section("What happens when a tag is wrong?",
                          f"The photo gets lost. Someone searches for *{truth}*, but one of their {truth} photos was tagged *{guess}*. It does not show up.")
    with left.expander("Why it matters"):
        st.markdown("- When photos go missing, people stop trusting the search.\n"
                    "- Checking every photo by hand is too slow. The useful question is **which** photos need a person.\n"
                    "- That is why we count the missed photos of **every scene**, and not only the average.")
    right.html(f'<div class="search"><span class="icon" aria-hidden="true">search</span>{truth}</div>'
               + photos([picture(sample("sea", k)) for k in (6, 1, 9, 5)] + [picture(photo("trial_images", 9), guess, "Not found", "lost")], 5))


def page_data():
    counts = R["counts"]
    removed = sum(x["images removed"] for x in counts["removed"])
    examples = dict(zip(CLASSES, (8, 3, 2, 5, 3, 3)))
    header(f"From <b>{counts['train']:,} outdoor photos</b>. People had already given each one the name of its scene.",
           photos([picture(sample(scene, k), scene) for scene, k in examples.items()], 3))

    _, right = section("Where do the photos come from?",
                       "From the public [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) dataset "
                       "on Kaggle. One image shows a single outdoor scene, such as a forest or a street, and comes with the name of that scene.\n\n"
                       f"We removed {removed} files that were repeated or had two different names. Then we kept {counts['test']:,} photos hidden "
                       "until the very end, like an exam paper.")
    right.html(parts([(counts["train"], f"{counts['train']:,}", "var(--blue)", "#fff"), (counts["test"], f"{counts['test']:,}", "var(--gold)", NIGHT)])
               + key([("photos to learn from", "var(--blue)"), ("photos hidden for the final test", "var(--gold)")]))

    with st.container(key="turn_data"):
        your_turn("Choose a scene to see its photos.")
        scene = st.radio("Scene", CLASSES, horizontal=True, label_visibility="collapsed")
        st.html(photos([picture(sample(scene, k)) for k in range(12)], 6))
        st.markdown("**Look closely:** " + {
            "buildings": "some of these photos also show a road. They could just as well be called *street*.",
            "street": "most streets have buildings along them. That makes these two scenes easy to mix up.",
            "glacier": "snow and rock also appear in mountain photos, so these two scenes overlap.",
            "mountain": "snowy peaks can look very much like a glacier.",
            "sea": "waves, rocks, beaches, even an animal under water. No other scene varies this much.",
            "forest": "trees fill the whole photo, so it looks similar from corner to corner."}[scene])

    per_class = counts["per_class"]
    most, least = max(per_class.values()), min(per_class.values())
    _, right = section("Is every scene equally common?",
                       f"Almost. The most common scene has only **{most / least:.2f} times** as many photos as the rarest, so the classes are well **balanced**.")
    right.html(bars([(c, per_class[c] / most, f"{per_class[c]:,}") for c in CLASSES]))

    colour = pd.DataFrame(R["colour_means"]).T.loc[CLASSES]
    left, right = section("What did we notice before building a model?",
                          "1. **No scene is rare,** so we did not have to balance the data.\n"
                          f"2. **Colour helps, but it is not enough.** {colour.brightness.idxmin().capitalize()} is clearly the darkest and "
                          f"{colour.brightness.idxmax()} the brightest. But {words(R['similar_colours'])} have almost the same colour.\n"
                          "3. **Some photos fit two scenes.** A street has buildings, and a mountain can have ice. We expected most mistakes there.")
    with left.expander("See the exact colour values"):
        long = colour[["red", "green", "blue"]].rename_axis("Scene").reset_index().melt("Scene", var_name="Colour", value_name="Average")
        names, shades = ["red", "green", "blue"], ["#C8372D", "#18803A", BLUE]
        legend = alt.Legend(orient="top", title=None)
        st.altair_chart(styled(alt.Chart(long).mark_point(filled=True, size=130, opacity=1).encode(
            x=alt.X("Average:Q", title="Average value (0 = dark, 1 = bright)", scale=alt.Scale(zero=False)),
            y=alt.Y("Scene:N", sort=CLASSES, title=None, axis=alt.Axis(grid=True)),
            color=alt.Color("Colour:N", scale=alt.Scale(domain=names, range=shades), legend=legend),
            shape=alt.Shape("Colour:N", scale=alt.Scale(domain=names, range=["circle", "square", "triangle-up"]), legend=legend),
            tooltip=["Scene", "Colour", alt.Tooltip("Average", format=".2f")]), 280), theme=None)
    html = ""
    for i, c in enumerate(CLASSES):
        r, g, b = (255 * colour.loc[c, ["red", "green", "blue"]]).round().astype(int)
        html += (f'<figure class="blend"><div class="photo"><img src="{photo("mean_images", i)}" alt="all {c} photos blended">'
                 f'<i style="background:rgb({r},{g},{b})"></i></div><figcaption><b>{c}</b></figcaption></figure>')
    right.html(f'<div class="photos n3">{html}</div>')
    right.caption("All photos of a scene, blended into one. The strip below each blend is the average colour of the scene.")


def shade(share):
    """Colour of one square of the confusion matrix: nearly white for 0%, blue for 40%, dark blue for 100%."""
    stops = [(240, 244, 250), (23, 87, 172), (14, 39, 71)]
    r, g, b = (np.interp(share, [0, .4, 1], channel) for channel in zip(*stops))
    return f"rgb({r:.0f},{g:.0f},{b:.0f})"


def matrix(counts):
    """The confusion matrix as a table: one row per true scene, one column per predicted scene (tag)."""
    share = counts / counts.sum(1, keepdims=True)
    rows = ""
    for i, really in enumerate(CLASSES):
        rows += f'<tr><th scope="row">{really}</th>'
        for j, said in enumerate(CLASSES):
            rows += (f'<td class="{"hit" if i == j else ""}" title="{counts[i, j]} of {counts[i].sum()} {really} photos were tagged {said}" '
                     f'style="background:{shade(share[i, j])};color:{"#fff" if share[i, j] > .3 else NIGHT}">{pct(share[i, j])}</td>')
        rows += "</tr>"
    names = "".join(f'<th scope="col">{c}</th>' for c in CLASSES)
    return (f'<table class="matrix"><thead><tr><th></th><th colspan="6">The model\'s tag</th></tr>'
            f'<tr><th scope="row">Really</th>{names}</tr></thead><tbody>{rows}</tbody></table>')


def page_models():
    n, m = round(100 * test_nn["accuracy"]), round(100 * test_base["accuracy"])
    header(f"<b>The neural network.</b> Out of 100 new photos, it tags {n} correctly. The simple model tags {m}.",
           f'<div class="pair"><div>{hundred(m, "var(--slate)")}<div class="big">{m} <small>of 100</small></div>'
           "<p><b>Simple model (baseline)</b><br>Weighs every pixel directly.</p></div>"
           f'<div>{hundred(n)}<div class="big">{n} <small>of 100</small></div>'
           "<p><b>Neural network</b><br>Combines pixels into patterns first.</p></div></div>")

    diff = R["cv_diff"]
    left, right = section("Is the difference real, or just luck?",
                          f"It is real and **meaningful**. We trained both models {R['n_folds']} times, and each time tested them on a different part "
                          "of the photos.\n\n"
                          f"The network won **{diff['folds_won']} of {R['n_folds']} rounds**, by **{100 * diff['macro_f1'][0]:.1f} points** on average. "
                          f"Its score moves by only about {100 * cv_nn['macro_f1'][1]:.0f} point from round to round, so luck alone does not explain the gap.")
    meanings(left, Accuracy="the share of photos that get the right tag.",
             Macro_F1="a score from 0 to 1 in which all six scenes count equally. It drops when a model misses photos of a scene, "
                      "and also when it uses the tag of that scene too often.",
             Validation="a mock exam. We split the training photos into 5 parts, learn from 4 of them and test on the fifth, 5 times.",
             Standard_deviation="the number after ±. It shows how much the score moves from round to round.",
             Final_test="the 3,000 hidden photos. We used them once, after all decisions were made.")
    names = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}
    table = {f"{names[k]}, validation": [pm(cv_base[k]), pm(cv_nn[k]), f"+{pm(diff[k])}"] for k in names}
    table |= {f"{names[k]}, final test": [f"{test_base[k]:.3f}", f"{test_nn[k]:.3f}", f"+{test_nn[k] - test_base[k]:.3f}"] for k in names}
    right.table(pd.DataFrame(table, index=["Simple model", "Neural network", "Difference"]).T)
    right.caption(f"Validation: mean ± standard deviation of the {R['n_folds']} rounds. A perfect score is 1.000. "
                  "The simple model, our baseline, is a logistic regression.")

    with st.container(key="turn_models"):
        your_turn("Choose a model and see where it goes wrong.")
        model = st.radio("Model", [NN, BASE], horizontal=True, label_visibility="collapsed", format_func={NN: "Neural network", BASE: "Simple model"}.get)
        counts = np.array(R["confusion"][model])
        found = np.diag(counts) / counts.sum(1)
        mistakes = counts - np.diag(np.diag(counts))
        i, j = np.unravel_index(mistakes.argmax(), mistakes.shape)
        st.subheader("Confusion matrix: what was tagged as what")
        left, right = st.columns([6, 5], gap="large", vertical_alignment="center")
        left.html(matrix(counts))
        right.markdown(f"**How to read it:** take the row *{CLASSES[i]}*. Of 100 real {CLASSES[i]} photos, {100 * found[i]:.0f} were tagged {CLASSES[i]} "
                       f"and {100 * counts[i, j] / counts[i].sum():.0f} were tagged {CLASSES[j]}. The diagonal shows the correct tags.\n\n"
                       f"- **Best scene:** {CLASSES[found.argmax()]}, {pct(found.max())} found\n"
                       f"- **Hardest scene:** {CLASSES[found.argmin()]}, {pct(found.min())} found\n"
                       f"- **Most common mistake:** {mistakes[i, j]} {CLASSES[i]} photos tagged as {CLASSES[j]}")
        st.subheader("Misclassified photos: real mistakes")
        name = "net" if model == NN else "base"
        true, said, sure = (A[f"{name}_wrong_{x}"] for x in ("true", "pred", "conf"))
        scene = st.radio("Show photos that really are", ["all scenes"] + [c for k, c in enumerate(CLASSES) if (true == k).any()], horizontal=True)
        index = np.arange(len(true)) if scene == "all scenes" else np.where(true == CLASSES.index(scene))[0]
        index = index[np.linspace(0, len(index) - 1, min(12, len(index))).astype(int)]
        st.html(photos([picture(photo(f"{name}_wrong_images", int(k)), CLASSES[said[k]], f"Really <b>{CLASSES[true[k]]}</b><br>{certainty(sure[k])} sure")
                        for k in index], 6))
        st.caption(f"The tag on each photo is what the model said. We chose these from the {len(true)} mistakes that it was most sure about.")

    pairs = mistakes + mistakes.T                                              # mistakes between each two scenes, in both directions
    total = mistakes.sum()
    b, g, m, s = (CLASSES.index(c) for c in ("buildings", "glacier", "mountain", "street"))
    expected = (pairs[b, s] + pairs[g, m]) / total
    involved = pairs.sum(1) / total
    worst = CLASSES[involved.argmax()]
    _, right = section("What do these mistakes mean for you?",
                       f"People who search for *{CLASSES[i]}* will miss some of their photos, and will find them under *{CLASSES[j]}* instead.\n\n"
                       "**We did not expect this.** We thought that two look-alike pairs, *buildings / street* and *glacier / mountain*, "
                       f"would cause more than half of all mistakes. They cause only {pct(expected)}. The scene involved most often is **{worst}**.")
    right.html(bars([("Look-alike pairs, expected", .5, "over 50%", "var(--slate)"), ("Look-alike pairs, found", expected, pct(expected)),
                     (f"Mistakes that involve {worst}", involved.max(), pct(involved.max()))]))


def gap_of(setting):
    """Practice score minus exam score of one training setting."""
    return max(setting["train_accuracy"][0] - setting["accuracy"][0], 0)


def gap_bar(setting):
    """Exam score in blue and, in gold, the gap up to the practice score."""
    exam, gap = setting["accuracy"][0], gap_of(setting)
    return parts([(exam, pct(exam), "var(--blue)", "var(--on)"), (gap, f"{100 * gap:.0f}", "var(--gold)", NIGHT),
                  (1 - exam - gap, "", "var(--pale)", "")])


def page_diagnosis():
    settings = R["diagnosis"]
    before, after = settings["Before (no regularization)"], settings["After (all three + tuned)"]
    header(f"<b>At first it memorised.</b> After our changes, the gap between its practice score and its exam score fell from "
           f"{100 * gap_of(before):.0f} to {100 * gap_of(after):.0f} points.",
           '<div style="--on:#0E2747">' + "".join(
               f'<div class="gap"><div class="big">{100 * gap_of(x):.0f} <small>points gap {when}</small></div>{gap_bar(x)}</div>'
               for x, when in ((before, "before our changes"), (after, "after our changes")))
           + key([("exam: photos it has never seen", "var(--blue)"), ("gap up to the practice score", "var(--gold)")]) + "</div>")

    left, right = section("How can you tell?",
                          "Think of a student who memorises past papers. The practice scores are excellent, but the exam goes badly.\n\n"
                          "We test the network in the same way. **Practice** means photos it learned from, and the **exam** means photos it has never seen. "
                          "A big gap means memorising. The technical word is **overfitting**.")
    meanings(left, Epoch="one pass through all training photos.", Loss="the error. It measures how far the network's answers are from the right ones.",
             L2="a small penalty that keeps the numbers inside the network small, so that no single detail decides.",
             Dropout="at every training step, 30% of the units are switched off at random. The network cannot rely on just a few of them.",
             Early_stopping="training stops when the error on new photos has not improved for 5 epochs, and the best version is kept.",
             Learning_rate="how big a step the network takes each time it corrects itself.")
    right.html(says(say("bad", "<b>Memorising.</b> The error on new photos falls at first, then climbs again."),
                    say("ask", "<b>Better, but not perfect.</b> The error hardly climbs, but a big gap is left."),
                    say("ok", "<b>Healthy.</b> The error settles at a low point, and the gap is small.")))

    with st.container(key="turn_diagnosis"):
        your_turn("Switch our changes on and watch the gap.")
        mode = st.radio("What would you like to change?", ["Ways to stop memorising", "Size and learning speed of the network"], horizontal=True)
        if mode == "Ways to stop memorising":
            plain = {"Before (no regularization)": "Nothing (before)", "L2 only": "Small weights (L2)", "Dropout only": "Random switch-off (dropout)",
                     "Early stopping only": "Stop in time (early stopping)", "All three": "All three", "After (all three + tuned)": "All three, tuned (after)"}
            now = settings[st.radio("Choose what is switched on", list(settings), horizontal=True, format_func=lambda x: plain.get(x, x))]
        else:
            left, right = st.columns(2, gap="large")
            units = left.select_slider("Size: units in the first hidden layer", sorted({g["units"] for g in R["grid"]}), value=R["best"]["units"])
            lr = right.select_slider("Speed: learning rate", sorted({g["lr"] for g in R["grid"]}), value=R["best"]["lr"])
            now = next(g for g in R["grid"] if g["units"] == units and g["lr"] == lr)
            if (units, lr) == (R["best"]["units"], R["best"]["lr"]):
                st.html(say("ok", "This is the setting we chose: the smallest network whose score is practically as good as the best one."))
        curve, gap = now["curve"], gap_of(now)
        rise = 100 * (curve["val_loss"][-1] / min(curve["val_loss"]) - 1)
        st.html(f'<div style="--on:#fff">{gap_bar(now)}'
                + key([("exam score: new photos", "var(--blue)"),
                       (f"gap up to the practice score of {pct(now['train_accuracy'][0])}", "var(--gold)")]) + "</div>")
        if rise >= 10:
            lowest = int(np.argmin(curve["val_loss"])) + 1
            st.html(say("bad", f"<b>Memorising.</b> The error on new photos is lowest at epoch {lowest}, then ends {rise:.0f}% higher."))
        elif gap >= .10:
            st.html(say("ask", f"<b>Better, but not perfect.</b> The error on new photos hardly climbs, but a gap of {100 * gap:.0f} points is left."))
        else:
            st.html(say("ok", f"<b>Healthy.</b> The error on new photos ends only {rise:.0f}% above its lowest point, and the gap is {100 * gap:.0f} points."))
        left, right = st.columns(2, gap="large")
        left.altair_chart(curve_chart(curve, "loss", "val_loss", "Loss: the error (lower is better)"), theme=None)
        right.altair_chart(curve_chart(curve, "acc", "val_acc", "Accuracy: share correct (higher is better)"), theme=None)
        st.caption("When the blue loss line turns upwards while the grey one keeps falling, the network has started to memorise. The lines show one of the "
                   f"{R['n_folds']} rounds, and the bar shows the average of all {R['n_folds']}. Macro-F1 on new photos: {pm(now['macro_f1'])}.")

    _, right = section("What did we change, and what happened?",
                       "We switched on three kinds of **regularization** (L2, dropout and early stopping). Then we **tuned** the size and the learning speed.\n\n"
                       f"The gap fell from **{100 * gap_of(before):.0f} to {100 * gap_of(after):.0f} points**, and the score on new photos "
                       f"(macro-F1) rose by **{100 * (after['macro_f1'][0] - before['macro_f1'][0]):.1f} points**. "
                       "The network now relies more on patterns that also hold for new photos.")
    right.table(pd.DataFrame({name: [pm(x["train_accuracy"]), pm(x["accuracy"]), f"{gap_of(x):.3f}", pm(x["macro_f1"]), f"{x['loss_rise']:.1f}%"]
                              for name, x in (("Before", before), ("After", after))},
                             index=["Accuracy, practice photos", "Accuracy, new photos", "Gap", "Macro-F1, new photos", "Error rise after lowest point"]))

    wrong_old, wrong_new = 1 - after["train_accuracy"][0], 1 - after["accuracy"][0]
    _, right = section("Is it also too simple for the task?",
                       f"Partly. It still gets **{pct(wrong_old)}** of the photos it learned from wrong. This is called **underfitting**.\n\n"
                       "Longer training is not the answer: without limits, the network memorised its photos but did no better on new ones. "
                       "A different type of network is our suggested next step (page 6).")
    right.html(bars([("Wrong on photos it learned from", wrong_old, pct(wrong_old), "var(--slate)"),
                     ("Wrong on new photos", wrong_new, pct(wrong_new))]))


def typical(name, k, group, n):
    """The n photos closest to the centre of one group."""
    index = np.where(A[f"{name}_cl{k}"] == group)[0]
    return index[np.argsort(A[f"{name}_d{k}"][index])][:n]


def page_insights():
    y, k = A["ins_labels"], R["insights"]["Hidden layer"]["k"]
    piles = ""
    for g in range(k):
        mix = np.bincount(y[A[f"hid_cl{k}"] == g], minlength=6) / (A[f"hid_cl{k}"] == g).sum()
        first, second = (CLASSES[i] for i in np.argsort(-mix)[:2])
        name = f"almost only {first}" if mix.max() > .9 else f"mostly {first} and {second}" if np.sort(mix)[-2:].sum() > .6 else "a mix of everything"
        piles += (f'<div><p><b>Group {g + 1}</b><br>{name}</p>'
                  + photos([picture(photo("ins_images", int(i))) for i in typical("hid", k, g, 12)], 6) + "</div>")
    header("With the scene names hidden, <b>one group comes out as almost pure forest</b>. The other groups are mixed, and that is where a person is needed.",
           f'<div class="piles">{piles}</div>')

    left, right = section("Sorting photos without any names",
                          "This time nobody tells the computer what the scenes are. It only puts photos that look alike into the same group, called a "
                          "**cluster**. Afterwards we look at what ended up together.\n\nThe computer can compare raw pixels, or what the network noticed.")
    meanings(left, K_means="the method that makes the groups. Every photo joins the group whose centre is nearest.",
             PCA="a way to squeeze many numbers into a few while keeping the biggest differences between photos. Here it gives every photo a place on the map.",
             Hidden_layer="the last layer inside the network before it decides. It describes each photo with 64 numbers.")
    right.html(says(say("pixels", "<b>Raw pixels.</b> The colour of every dot in the photo."),
                    say("network", "<b>What the network noticed.</b> 64 numbers in which the network sums up the photo, just before it decides.")))

    with st.container(key="turn_insights"):
        your_turn("Decide how to sort the photos, and into how many groups.")
        left, right = st.columns(2, gap="large")
        view = left.radio("Sort photos by", ["Hidden layer", "Pixels"], horizontal=True,
                          format_func={"Hidden layer": "What the network noticed", "Pixels": "Raw pixels"}.get)
        info, name = R["insights"][view], {"Hidden layer": "hid", "Pixels": "pix"}[view]
        k = right.slider("Number of groups (clusters)", 2, 10, info["k"],
                         help="We start with the number that our report uses. More groups than that help only a little.")
        group, place = A[f"{name}_cl{k}"], A[f"{name}_xy"]
        rows = ""
        for g in range(k):
            mix = np.bincount(y[group == g], minlength=6)
            rows += f'<span>Group {g + 1} <small>({mix.sum()} photos)</small></span>' + parts([
                (int(v), pct(v / mix.sum()), SCENE_COLOUR[c], "#fff" if c in ("forest", "mountain", "street") else NIGHT) for v, c in zip(mix, CLASSES)])
        st.html(f'<div class="groups">{rows}</div>' + key(SCENE_COLOUR.items()))
        st.caption("One colour means that a group holds a single scene. Many colours mean that the computer mixes scenes up.")

        st.subheader("Look inside a group")
        g = st.radio("Group", range(k), horizontal=True, label_visibility="collapsed", format_func=lambda g: f"Group {g + 1}")
        wrong, average = A["ins_wrong"][group == g].mean(), A["ins_wrong"].mean()
        fact = f"The network gives {pct(wrong)} of this group a wrong tag, against {pct(average)} of all photos."
        if wrong > 1.1 * average:
            st.html(say("ask", f"<b>Difficult group.</b> {fact} Send these photos to a person first."))
        elif wrong < .5 * average:
            st.html(say("ok", f"<b>Safe group.</b> {fact} These tags could be approved in bulk."))
        else:
            st.html(say("ask", f"<b>{'Safer than average' if wrong < .8 * average else 'About average'}.</b> {fact} A person should still check it."))
        left, right = st.columns(2, gap="large")
        df = pd.DataFrame({"x": place[:, 0], "y": place[:, 1], "Scene": [CLASSES[i] for i in y], "Group": group + 1, "on": group == g})
        left.altair_chart(styled(alt.Chart(df).mark_circle().encode(
            x=alt.X("x:Q", title=f"First main pattern ({pct(info['var2'][0])} of all variation)"),
            y=alt.Y("y:Q", title=f"Second main pattern ({pct(info['var2'][1])})"),
            color=alt.condition("datum.on", alt.value(BLUE), alt.value("#C3CEDC")), opacity=alt.condition("datum.on", alt.value(.8), alt.value(.5)),
            size=alt.condition("datum.on", alt.value(55), alt.value(26)), order="on:N", tooltip=["Scene", "Group"]), 400), theme=None)
        left.caption(f"A map of 1,000 photos, made with PCA. Each dot is one photo, and similar photos lie close together. Group {g + 1} is blue.")
        right.html(photos([picture(photo("ins_images", int(i)), under=CLASSES[y[i]]) for i in typical(name, k, g, 15)], 5))
        right.caption("The most typical photos of this group, with their real scene.")

    purity = {v: pd.DataFrame(R["insights"][v]["table"]).set_index("k").purity[k] for v in ("Pixels", "Hidden layer")}
    better = purity["Hidden layer"] > purity["Pixels"] + .02
    _, right = section("What does this tell us?",
                       "**The network has learned something about scenes,** and not only about brightness and colour. When we sort by what it noticed, "
                       "more photos end up in a group with others of the same scene. Still, most groups stay mixed." if better else
                       "**At this number of groups, the network's view is no cleaner than raw pixels.** Try another number of groups above.")
    right.html(f'<p class="lead">Photos that match the main scene of their group, with {k} groups:</p>'
               + bars([("Sorted by raw pixels", purity["Pixels"], pct(purity["Pixels"]), "var(--slate)"),
                       ("Sorted by what the network noticed", purity["Hidden layer"], pct(purity["Hidden layer"]))]))
    _, right = section("How can you use it?",
                       "Let the groups decide where people spend their time. That saves work where the network is safe, "
                       "and catches mistakes where it is not.")
    right.html(says(say("ok", "<b>The group holds a single scene:</b> approve all its tags at once."),
                    say("ask", "<b>The group is mixed:</b> let a person look first. That is where most mistakes are.")))


def page_recommendation():
    rows = ""
    for c, k in zip(recall.sort_values(ascending=False).index, (7, 6, 7, 2, 6, 5)):
        colour, status = ("var(--blue)", say("ok", "Ready")) if recall[c] >= TARGET else ("var(--slate)", say("ask", "Person checks"))
        rows += (f'<div><img src="{sample(c, k)}" alt=""><b>{c}</b><div class="track"><i style="width:{100 * recall[c]:.1f}%;--c:{colour}"></i>'
                 f'<u style="left:{100 * TARGET:.0f}%"></u></div><b>{100 * recall[c]:.0f}</b>{status}</div>')
    header(f"<b>Tag {words(ready)} automatically.</b> Let a person check {words(review)}, because the network still misses too many of those photos.",
           f'<div class="scenes">{rows}</div><p class="note">Photos found, out of 100. The white line is our target of {100 * TARGET:.0f}.</p>')

    first = recall.idxmax()                                                                    # the best scene
    _, right = section(f"Is {first} good enough to start with?",
                       f"Yes, but keep checking a sample. The network finds {100 * recall[first]:.0f} of 100 {first} photos, which is only just "
                       "above our target. "
                       f"And of 100 {first} tags that it gives, about {100 - 100 * precision[first]:.0f} are wrong.")
    right.html(f'<p class="lead">100 {first} tags:</p>'
               + parts([(precision[first], f"{100 * precision[first]:.0f} right", "var(--blue)", "#fff"),
                        (1 - precision[first], f"{100 - 100 * precision[first]:.0f} wrong", "#C8372D", "#fff")]))

    C = R["confidence"]
    right_tags, wrong_tags = C["auto_tagged"] * C["correct"], C["auto_tagged"] * (1 - C["correct"])
    person = 1 - C["auto_tagged"]
    _, right = section("What is a safer rule for all scenes?",
                       f"Only add a tag when the network is at least **{pct(SURE)} sure**. Then it tags {pct(C['auto_tagged'])} of all photos by itself, "
                       f"and **{pct(C['correct'])} of those tags are right**. A person checks the rest.")
    right.html('<p class="lead">100 new photos of any scene:</p>'
               + parts([(right_tags, f"{100 * right_tags:.0f}", "var(--blue)", "#fff"), (wrong_tags, f"{100 * wrong_tags:.0f}", "#C8372D", "#fff"),
                        (person, f"{100 * person:.0f}", "#C9D5E4", INK)])
               + key([(f"{100 * right_tags:.0f} tagged correctly", "var(--blue)"), (f"{100 * wrong_tags:.0f} tagged wrongly", "#C8372D"),
                      (f"{100 * person:.0f} checked by a person", "#C9D5E4")]))

    with st.container(key="turn_try"):
        st.header("Try it: which scene is in your photo?", anchor="try-it")
        your_turn("Upload an outdoor photo, or click one of our test photos.")
        try_it()

    margin = 196 * np.sqrt(TARGET * (1 - TARGET) / (R["counts"]["test"] / len(CLASSES)))      # 95% margin of one scene's score, in points
    left, right = st.columns(2, gap="large")
    left.header("How confident are we?")
    left.markdown(f"In the overall result, quite confident. The network got {pct(test_nn['accuracy'], 1)} right in the final test and "
                  f"{pct(cv_nn['accuracy'][0], 1)} on average in the {R['n_folds']} rounds before it. "
                  f"Between those rounds, the score moved by only ±{100 * cv_nn['accuracy'][1]:.1f} points.\n\n"
                  f"The score of a single scene is less certain. By chance, it could be about {margin:.0f} points higher or lower.")
    right.header("What are the limits?")
    right.markdown("- The network always answers with one of six scenes, even for a photo of a cat.\n"
                   "- It learned what to expect at each position in a photo, so the same object in another corner looks new to it.\n"
                   "- Each photo has one label only. A street full of buildings can count as a mistake either way.\n"
                   "- It learned from clear outdoor photos. We did not test night shots, people or indoor photos on their own.")
    with st.container():
        st.header("What should you do next?")
        st.html('<ol class="plan"><li>Try the safer rule on a small sample of real user photos, and count the corrections.</li>'
                "<li>Add an answer \"other\" for photos that show none of the six scenes.</li>"
                "<li>Allow two tags per photo, for example <i>street</i> and <i>buildings</i>.</li>"
                "<li>Try a convolutional network. It recognises a pattern wherever it appears in a photo.</li></ol>")


def show_own_photo():
    """Runs when the upload box changes. A new photo takes the selection away from the test photos."""
    if st.session_state.photo is not None:
        st.session_state.pick = "own"


def try_it():
    """Upload a photo or click a test photo -> the network's tag, how sure it is, and what should happen next."""
    st.session_state.setdefault("pick", 3)                                # start with the fourth test photo
    tests = range(len(A["trial_images"]))
    left, right = st.columns([5, 6], gap="large")
    with left:
        file = st.file_uploader("Your photo", type=["jpg", "jpeg", "png", "webp"], key="photo", on_change=show_own_photo,
                                help="Your photo is only used for this prediction and is not saved.")
        # The test photos are a normal radio button, and this style puts a photo behind each option.
        # The first option, "own", is hidden. It is selected while the visitor's own photo is shown.
        st.html("<style>" + "".join(f'.st-key-pick [role="radiogroup"]>:nth-child({i + 2}) label{{background-image:url({photo("trial_images", i)})}}'
                                    for i in tests) + "</style>")
        chosen = st.radio("Or one of our test photos", ["own", *tests], key="pick", horizontal=True, width="stretch",
                          format_func=lambda i: "Your own photo" if i == "own" else f"Test photo {i + 1}")
        truth = None
        if chosen != "own":
            img, truth = Image.fromarray(A["trial_images"][chosen]), CLASSES[A["trial_labels"][chosen]]
        elif file is None:
            right.html(say("wait", "<b>Waiting for your photo.</b> Upload one, or click a test photo."))
            return
        else:
            try:
                img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            except Exception:
                st.error("This file could not be opened as a photo. Please try a JPG, PNG or WEBP.")
                return
    p = predict(img)
    scene, sure = CLASSES[int(p.argmax())], float(p.max())
    verdict = (say("ok", "<b>Sure enough.</b> The tag is added automatically.") if sure >= SURE else
               say("ask", "<b>Not sure enough.</b> A person should check this photo."))
    if truth:
        verdict += (say("ok", f"The tag is right. This photo shows {truth}.") if truth == scene else
                    say("bad", f"The tag is wrong. This photo really shows {truth}."))
    img.thumbnail((640, 640))
    right.html(f'<div class="result"><div class="photo"><img src="{as_text(img)}" alt="the chosen photo">{tag(scene)}</div>'
               f'<div><div class="big">{certainty(sure)} <small>sure that this is {scene}</small></div>'
               f'<div class="gauge"><div class="track"><i style="width:{100 * sure:.1f}%;--c:var(--{"blue" if sure >= SURE else "gold"})"></i>'
               f'<u style="left:{100 * SURE:.0f}%"></u><em style="left:{100 * SURE:.0f}%">{pct(SURE)}: sure enough</em></div></div>{verdict}</div></div>')
    right.markdown("**All six scenes**")
    right.html(bars([(CLASSES[i], float(p[i]), certainty(p[i])) for i in np.argsort(-p)]))


# =====================================================================================================
# 5. NAVIGATION (brand, six steps, the page itself, back and next)
# =====================================================================================================
def go(i, jump=False):
    """Open page i. With jump, scroll straight to the 'Try it' panel."""
    st.session_state.page, st.session_state.jump = PAGES[i], jump


st.session_state.setdefault("page", PAGES[0])
st.html(f"<style>{STYLE}</style>")

with st.container(key="app", gap=None):
    with st.container(key="brand", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html(f'<div class="brand"><img src="{as_text(logo())}" alt="">SceneSort</div>', width="content")
        st.button("Test a photo", type="primary", on_click=go, args=(5, True))
    with st.container(key="steps"):
        st.radio("Pages", PAGES, key="page", horizontal=True, label_visibility="collapsed", width="stretch")
    here = PAGES.index(st.session_state.page)
    top = st.container(key="top")
    with st.container(key="body", gap="large"):
        if R.get("quick_run"):
            st.error("These numbers come from a quick code check (QUICK_RUN), not from the full dataset. Do not present them.")
        [page_problem, page_data, page_models, page_diagnosis, page_insights, page_recommendation][here]()

    with st.container(key="foot"):
        last = here == len(PAGES) - 1
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.html(f'<div class="next">{"That was the last step." if last else STORY[PAGES[here + 1]]}</div>', width="content")
            with st.container(horizontal=True, width="content"):
                if here > 0:
                    st.button(f"Back: {PAGES[here - 1]}", on_click=go, args=(here - 1,))
                if last:
                    st.button("Back to the start", type="primary", on_click=go, args=(0,))
                else:
                    st.button(f"Next: {PAGES[here + 1]}", type="primary", on_click=go, args=(here + 1,))
        st.html('<div class="credits">Final project for BAI1033 Foundations of Machine Learning by Group 4, SceneSort: Chen Zi Yau, Yeoh Yi Huang, '
                "Seow Nixon and Shi Zhiyi.<br>Photos: Intel Image Classification dataset on Kaggle.</div>")

    # Streamlit keeps the old scroll position, so start every newly opened page at its top (or at the 'Try it' panel)
    jump = st.session_state.pop("jump", False)
    if st.session_state.get("shown") != here or jump:
        st.session_state.shown = here
        st.session_state.moves = st.session_state.get("moves", 0) + 1
        move = "document.getElementById('try-it')?.scrollIntoView()" if jump else "document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)"
        st.html(f"<script>/* move {st.session_state.moves} */ setTimeout(() => {move}, {400 if jump else 0})</script>", unsafe_allow_javascript=True)
