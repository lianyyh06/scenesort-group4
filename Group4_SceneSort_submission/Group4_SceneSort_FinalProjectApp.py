"""BAI1033 Final Project - Group 4 SceneSort - Natural scene image classification.

Run locally:  streamlit run Group4_SceneSort_FinalProjectApp.py
The app never trains anything. It loads the files that the notebook saved in the folder "artifacts":
  model.keras           the trained network, used when Keras and TensorFlow are installed
  network_weights.npz   the same trained weights as plain arrays, used when they are not
  results.json          all scores
  app_data.npz          the photos and cluster results
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ART = Path(__file__).parent / "artifacts"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c9ced6"
PAGES = ["1. Problem & Stakeholder", "2. Data", "3. Models", "4. Diagnosis", "5. Insights", "6. Recommendation & Try It"]

st.set_page_config(page_title="Scene tagging - Group 4", page_icon="🏞️", layout="wide")


# ---------- Loading (each file is read once, then kept in memory) ----------
@st.cache_data(show_spinner="Loading results...")
def load_results():
    return json.loads((ART / "results.json").read_text())


@st.cache_resource(show_spinner="Loading images...")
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
CLASSES, TARGET = R["classes"], R["target_recall"]
NN, BASE = "Neural network", "Baseline"


# ---------- Helpers ----------
def preprocess_image(img, size, colour):
    """Same steps as the notebook: convert mode, resize, scale to 0-1, flatten."""
    img = img.convert("RGB" if colour else "L").resize((size, size), Image.Resampling.BILINEAR)
    return (np.asarray(img, dtype="float32") / 255.0).ravel()


def predict(img):
    x = preprocess_image(img, R["input"]["size"], R["input"]["colour"])
    return NET(x[None])[0]


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def pm(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def words(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def image_grid(images, captions=None, per_row=6):
    for s in range(0, len(images), per_row):
        for j, col in enumerate(st.columns(per_row)):
            if s + j < len(images):
                col.image(images[s + j], caption=None if captions is None else captions[s + j])


def hbar(df, x, y, title, fmt=".0f", sort=None, domain=None, rule=None, rule_label=""):
    """Horizontal bars with the value written at the end of each bar."""
    base = alt.Chart(df).encode(y=alt.Y(f"{y}:N", sort=sort, title=None),
                                x=alt.X(f"{x}:Q", title=title, scale=alt.Scale(domain=domain) if domain else alt.Undefined,
                                        axis=alt.Axis(values=list(range(0, 101, 20))) if domain else alt.Axis(tickCount=5)),
                                tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt)])
    chart = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=18) + base.mark_text(align="left", dx=4).encode(text=alt.Text(f"{x}:Q", format=fmt))
    if rule is not None:
        r = alt.Chart(pd.DataFrame({"v": [rule], "t": [rule_label]})).encode(x="v:Q")
        chart += r.mark_rule(color="#666666", strokeDash=[4, 3]) + r.mark_text(color="#666666", align="left", dx=4, y=-8).encode(text="t:N")
    return chart.properties(height=34 * len(df) + 10)


def curve_chart(curve, train, val, title):
    n = len(curve[train])
    df = pd.DataFrame({"Epoch": list(range(1, n + 1)) * 2, "Value": curve[train] + curve[val],
                       "Images": ["training"] * n + ["validation (unseen)"] * n})
    sc = alt.Scale(domain=["training", "validation (unseen)"], range=[BLUE, ORANGE])
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["Epoch"], empty=False)
    b = alt.Chart(df).encode(x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1, format="d")),
                             y=alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False)),
                             color=alt.Color("Images:N", scale=sc, legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolStrokeWidth=3)),
                             tooltip=["Images:N", "Epoch:Q", alt.Tooltip("Value:Q", format=".3f")])
    line = b.mark_line(strokeWidth=2).encode(strokeDash=alt.StrokeDash("Images:N", legend=None))
    dots = b.mark_circle(size=80).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0))).add_params(hover)
    return (line + dots).properties(height=280)


recall = pd.Series(R["per_class"][f"{NN} recall"]).loc[CLASSES]
precision = pd.Series(R["per_class"][f"{NN} precision"]).loc[CLASSES]
margin = 196 * np.sqrt(TARGET * (1 - TARGET) / (R["counts"]["test"] / len(CLASSES)))   # 95% margin of one recall, in points
ready, review = list(recall.index[recall >= TARGET]), list(recall.index[recall < TARGET])
cv_nn, cv_base, te_nn, te_base = R["cv"][NN], R["cv"][BASE], R["test"][NN], R["test"][BASE]
d_f1 = R["cv_diff"]["macro_f1"]


# ---------- Pages ----------
def page_problem():
    st.title("Can a computer tag outdoor photos by scene?")
    st.markdown(
        "People store thousands of outdoor photos and almost never label them. We tested whether a neural network can "
        f"look at a photo and add one of six scene tags: **{words(CLASSES)}**.")
    a, b = st.columns(2)
    with a:
        st.subheader("Who is this for?")
        st.markdown("The **product manager for automatic tagging** at a photo-management service such as Google Photos.")
        st.subheader("What will they decide?")
        st.markdown("Which scene tags can be added **automatically**, and which still need a **person to check** them.")
    with b:
        st.subheader("How do we measure success?")
        st.markdown(
            f"For each scene we ask: *out of all the photos that really show it, how many did the network find?* "
            f"This is called **recall**. We call a scene ready for automatic tagging when recall is at least **{pct(TARGET)}**. "
            "Every scene must be good, not just the average.")
    with st.expander("Why it matters: what happens when a tag is wrong?", expanded=False):
        st.markdown(
            "- A beach photo tagged *glacier* does not appear when its owner searches for *sea*. To them, it is lost.\n"
            "- A few wrong results make people stop trusting the search.\n"
            "- Checking every photo by hand is too slow, so the useful question is **which** photos need a person.")
    st.subheader("The short answer")
    c1, c2, c3 = st.columns(3)
    c1.metric("Unseen photos tagged correctly", pct(te_nn["accuracy"], 1))
    c2.metric("Scenes ready for automatic tagging", f"{len(ready)} of {len(CLASSES)}")
    c3.metric("Improvement over the simple model", f"{100 * d_f1[0]:+.1f} points", help="Difference in macro-F1, a score that treats all six scenes equally.")
    st.subheader("Want to test it yourself?")
    st.markdown("Upload your own outdoor photo and the network tells you which scene it sees and how sure it is.")
    st.button("Try it with your own photo →", on_click=go, args=(5,))


def page_data():
    n = R["counts"]
    st.title("What do the photos look like?")
    st.markdown(
        "We used the public [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) "
        "dataset from Kaggle. Each item is one small colour photo of one outdoor scene, already labelled with its scene.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Photos to learn from", f"{n['train']:,}")
    c2.metric("Photos kept aside for the final test", f"{n['test']:,}")
    c3.metric("Scenes", len(CLASSES))
    c4.metric("Bad or repeated files removed", sum(x["images removed"] for x in n["removed"]))

    st.subheader("See examples of one scene")
    c = st.selectbox("Choose a scene", CLASSES)
    k = CLASSES.index(c)
    image_grid(A["sample_images"][A["sample_labels"] == k], per_row=6)
    hints = {"buildings": "Look for photos that also show a road. Those could just as well be called *street*.",
             "street": "Most streets have buildings along them, which is why these two scenes are easy to mix up.",
             "glacier": "Snow and rock also appear in mountain photos, so these two scenes overlap.",
             "mountain": "Snowy peaks can look very much like a glacier.",
             "sea": "Look for the flat horizon line and the large area of water.",
             "forest": "Trees fill the whole photo, so colour and texture are similar from corner to corner."}
    st.info(hints.get(c, ""))

    a, b = st.columns(2)
    with a:
        st.subheader("Is every scene equally common?")
        cnt = pd.DataFrame({"Scene": CLASSES, "Photos": [n["per_class"][x] for x in CLASSES]})
        st.altair_chart(hbar(cnt, "Photos", "Scene", "Number of training photos", ",.0f", CLASSES))
        st.markdown(f"Almost. The most common scene has only **{cnt.Photos.max() / cnt.Photos.min():.2f} times** as many photos as the rarest, "
                    "so the network sees a fair mix.")
    with b:
        st.subheader("What colours does each scene have?")
        cm = pd.DataFrame(R["colour_means"]).T.loc[CLASSES]
        long = cm[["red", "green", "blue"]].rename_axis("Scene").reset_index().melt("Scene", var_name="Colour", value_name="Average")
        st.altair_chart(alt.Chart(long).mark_point(filled=True, size=110, opacity=1).encode(
            y=alt.Y("Scene:N", sort=CLASSES, title=None, axis=alt.Axis(labelOverlap=False, grid=True)), x=alt.X("Average:Q", title="Average value (0 = dark, 1 = bright)", scale=alt.Scale(zero=False)),
            color=alt.Color("Colour:N", scale=alt.Scale(domain=["red", "green", "blue"], range=["#dc3c3d", "#008a17", BLUE]), legend=alt.Legend(orient="top", title=None)),
            shape=alt.Shape("Colour:N", scale=alt.Scale(domain=["red", "green", "blue"], range=["circle", "square", "triangle-up"])),
            tooltip=["Scene", "Colour", alt.Tooltip("Average", format=".2f")]).properties(height=290))
        blue_gap = (cm["blue"] - cm["red"]).idxmax()
        st.markdown(f"**{cm.brightness.idxmin().capitalize()}** photos are the darkest and **{cm.brightness.idxmax()}** photos the brightest. "
                    f"**{blue_gap.capitalize()}** photos lean most towards blue. Colour is therefore a useful clue.")
    st.subheader("The average photo of each scene")
    for col, c, im in zip(st.columns(6), CLASSES, A["mean_images"]):
        col.image(Image.fromarray(im).resize((192, 192)), caption=c)
    st.markdown("These are all photos of a scene blended together. Where the blend still shows a layout, the photos share a common composition.")
    st.subheader("What did we learn before building a model?")
    st.markdown(
        f"1. **No scene is rare**, so we did not need to correct for missing examples.\n"
        f"2. **Colour helps, but not always.** The two scenes with the most similar colours are **{words(R['similar_colours'])}**, so colour alone cannot tell them apart.\n"
        "3. **Some photos fit two scenes.** A street has buildings and a mountain can have ice. We expected most mistakes there.")


def page_models():
    st.title("Which model tags photos better?")
    st.markdown(
        "We compared a **simple model**, which weighs every pixel directly, with a **neural network**, which first combines pixels into "
        f"patterns. Each was trained and checked {R['n_folds']} times on different parts of the training photos, so we can see how much the score moves by chance.")
    tab = pd.DataFrame({
        "Accuracy (validation)": [pm(cv_base["accuracy"]), pm(cv_nn["accuracy"])], "Macro-F1 (validation)": [pm(cv_base["macro_f1"]), pm(cv_nn["macro_f1"])],
        "Accuracy (final test)": [f"{te_base['accuracy']:.3f}", f"{te_nn['accuracy']:.3f}"], "Macro-F1 (final test)": [f"{te_base['macro_f1']:.3f}", f"{te_nn['macro_f1']:.3f}"],
    }, index=["Simple model (logistic regression)", "Neural network"])
    st.table(tab)
    st.caption("Validation scores are the mean ± standard deviation. Accuracy is the share of photos tagged correctly. Macro-F1 is an average score in which all six scenes count equally. 1.000 is perfect.")
    better = "better" if d_f1[0] > 0 else "worse"
    solid = abs(d_f1[0]) > d_f1[1]
    st.markdown(
        f"The neural network is **{abs(100 * d_f1[0]):.1f} points {better}** on macro-F1 and won **{R['cv_diff']['folds_won']} of {R['n_folds']}** rounds. "
        + ("That is larger than the usual variation between rounds, so the difference is **meaningful** and unlikely to be luck." if solid
           else "That is **no larger than the usual variation** between rounds, so we cannot call it a clear win."))

    st.subheader("Where does each model go wrong?")
    m = st.radio("Choose a model", [NN, BASE], horizontal=True, format_func=lambda x: "Neural network" if x == NN else "Simple model")
    cm = np.array(R["confusion"][m]); share = cm / cm.sum(1, keepdims=True)
    a, b = st.columns([1.15, 1])
    with a:
        df = pd.DataFrame([{"True scene": CLASSES[i], "Predicted scene": CLASSES[j], "Photos": int(cm[i, j]), "Share": share[i, j]} for i in range(6) for j in range(6)])
        base = alt.Chart(df).encode(x=alt.X("Predicted scene:N", sort=CLASSES, axis=alt.Axis(labelAngle=-35, labelOverlap=False)), y=alt.Y("True scene:N", sort=CLASSES),
                                    tooltip=["True scene", "Predicted scene", "Photos", alt.Tooltip("Share", format=".1%")])
        st.altair_chart((base.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color("Share:Q", scale=alt.Scale(range=["#f3f8fe", "#84b9f3", "#0e3d7e"], domain=[0, .5, 1]), legend=None))
                         + base.mark_text(fontSize=13).encode(text=alt.Text("Share:Q", format=".0%"), color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value("#191919")))
                         ).properties(height=360))
        st.caption("Each row is one true scene and adds up to 100%. Dark squares on the diagonal are correct tags. Move the mouse over a square for the number of photos.")
    with b:
        off = df[df["True scene"] != df["Predicted scene"]].sort_values("Photos", ascending=False).iloc[0]
        diag = np.diag(share); hi, lo = int(diag.argmax()), int(diag.argmin())
        st.markdown(f"**Best scene:** {CLASSES[hi]}, found {pct(diag[hi])} of the time.\n\n**Hardest scene:** {CLASSES[lo]}, found {pct(diag[lo])} of the time.\n\n"
                    f"**Most common mistake:** {off['True scene']} photos tagged as {off['Predicted scene']} ({off['Photos']} photos).")
        wrong = cm + cm.T - 2 * np.diag(np.diag(cm)); total = wrong.sum() / 2          # mistakes between each pair of scenes
        expected = sum(wrong[CLASSES.index(x), CLASSES.index(y)] for x, y in [("buildings", "street"), ("glacier", "mountain")]) / total
        involved = wrong.sum(1) / total; worst = int(involved.argmax())
        st.markdown(f"**Did we expect this?** We expected *buildings / street* and *glacier / mountain* to cause more than half of all mistakes. "
                    f"They cause {pct(expected)}. The scene involved in the most mistakes is **{CLASSES[worst]}** ({pct(involved[worst])}).")
        st.markdown(f"**What this means for you:** users searching for *{off['True scene']}* will miss some of their photos, and will find them under *{off['Predicted scene']}* instead.")

    st.subheader("Look at real mistakes")
    key = "net" if m == NN else "base"
    t, p, cf, im = (A[f"{key}_wrong_{x}"] for x in ("true", "pred", "conf", "images"))
    opts = ["all scenes"] + [c for i, c in enumerate(CLASSES) if (t == i).any()]
    pick = st.selectbox("Show mistakes on photos that really show", opts)
    idx = np.arange(len(t)) if pick == "all scenes" else np.where(t == CLASSES.index(pick))[0]
    image_grid([im[i] for i in idx[:12]], [f"really {CLASSES[t[i]]}, tagged {CLASSES[p[i]]} ({pct(cf[i])} sure)" for i in idx[:12]], 6)
    st.caption(f"Taken from the {len(t)} mistakes this model was most sure about.")


def page_diagnosis():
    D = R["diagnosis"]
    st.title("Is the network learning, or just memorising?")
    st.markdown(
        "A student who memorises past papers does well on those papers and badly in the exam. A network can do the same. We compare its "
        "error on photos it **trained on** with its error on photos it has **never seen**. If the second line turns upwards while the first keeps "
        "falling, the network is memorising. This is called **overfitting**.")
    mode = st.radio("What would you like to explore?", ["Ways to stop memorising", "Size and learning speed of the network"], horizontal=True)
    if mode == "Ways to stop memorising":
        names = list(D)
        label = {"Before (no regularization)": "Nothing (before)", "L2 only": "Keep weights small (L2)", "Dropout only": "Switch units off at random (dropout)",
                 "Early stopping only": "Stop in time (early stopping)", "All three": "All three", "After (all three + tuned)": "All three + best settings (after)"}
        pick = st.radio("Choose what we applied", names, index=0, horizontal=True, format_func=lambda x: label.get(x, x))
        e = D[pick]
    else:
        units = sorted({g["units"] for g in R["grid"]}); lrs = sorted({g["lr"] for g in R["grid"]})
        c1, c2 = st.columns(2)
        u = c1.select_slider("Units in the first hidden layer (size of the network)", units, value=R["best"]["units"])
        lr = c2.select_slider("Learning rate (size of each learning step)", lrs, value=R["best"]["lr"])
        e = next(g for g in R["grid"] if g["units"] == u and g["lr"] == lr)
        if (u, lr) == (R["best"]["units"], R["best"]["lr"]):
            st.success("✓ This is the setting we chose: the smallest network whose score is practically as good as the best one.")
    cv = e["curve"]; gap = e["train_accuracy"][0] - e["accuracy"][0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correct on training photos", pct(e["train_accuracy"][0], 1))
    c2.metric("Correct on unseen photos", pct(e["accuracy"][0], 1))
    c3.metric("Gap (memorising)", f"{100 * gap:.1f} points")
    c4.metric("Macro-F1 on unseen photos", f"{e['macro_f1'][0]:.3f}", help=f"± {e['macro_f1'][1]:.3f} between rounds")
    a, b = st.columns(2)
    a.altair_chart(curve_chart(cv, "loss", "val_loss", "Error (loss), lower is better"))
    b.altair_chart(curve_chart(cv, "acc", "val_acc", "Share correct, higher is better"))
    rise = 100 * (cv["val_loss"][-1] / min(cv["val_loss"]) - 1); low = int(np.argmin(cv["val_loss"])) + 1
    if rise >= 10:
        st.warning(f"⚠ Overfitting: the error on unseen photos is lowest at epoch {low}, then ends {rise:.0f}% higher.")
    elif gap >= 0.10:
        st.warning(f"⚠ Some overfitting: the unseen error does not climb much, but there is still a gap of {100 * gap:.0f} points.")
    else:
        st.success(f"✓ Healthy: the error on unseen photos ends only {rise:.0f}% above its lowest point and the gap is {100 * gap:.0f} points.")
    st.caption("One epoch is one pass through all training photos. The lines show one of the repeated rounds; the four numbers above are averages over all of them.")

    st.subheader("Before and after")
    b0, a0 = D["Before (no regularization)"], D["After (all three + tuned)"]
    st.table(pd.DataFrame({"Correct on training photos": [pm(x["train_accuracy"]) for x in (b0, a0)], "Correct on unseen photos": [pm(x["accuracy"]) for x in (b0, a0)],
                           "Gap": [f"{x['train_accuracy'][0] - x['accuracy'][0]:.3f}" for x in (b0, a0)], "Macro-F1": [pm(x["macro_f1"]) for x in (b0, a0)],
                           "Error rise after lowest point": [f"{x['loss_rise']:.1f}%" for x in (b0, a0)]}, index=["Before", "After"]))
    g0, g1 = (x["train_accuracy"][0] - x["accuracy"][0] for x in (b0, a0)); df1 = a0["macro_f1"][0] - b0["macro_f1"][0]
    st.markdown(f"Our changes moved the memorising gap from **{100 * g0:.1f}** to **{100 * g1:.1f} points** and macro-F1 on unseen photos by **{100 * df1:+.1f} points**. "
                + ("It was not enough to reduce memorising." if g1 >= g0 else
                   "The network now relies more on patterns that also hold for new photos." if df1 > a0["macro_f1"][1] else
                   "The network memorises less, but its score on new photos fell, so part of the useful detail was lost too." if df1 < -a0["macro_f1"][1] else
                   "The network memorises less, while its score on new photos stayed about the same. Most remaining mistakes therefore seem to come from the limits of this type of network, not from memorising."))
    miss_old, miss_new = 1 - a0["train_accuracy"][0], 1 - a0["accuracy"][0]
    if miss_old > 0.5 * miss_new:
        st.markdown(f"**Is it also too simple for the task?** Partly. It still gets **{pct(miss_old)}** of the photos it learned from wrong, against {pct(miss_new)} of new photos. "
                    "This is called **underfitting**. Longer training is not the answer: without limits, the network memorised its photos but did no better on new ones. "
                    "A different type of network is our suggested next step (page 6).")


def page_insights():
    st.title("What groups appear without any labels?")
    st.markdown("Here we hide the scene names and let the computer sort test photos into groups of similar ones. Afterwards we look at what ended up together. "
                "We can sort by **raw pixels** (how the photo looks) or by **what the network noticed** (its last hidden layer).")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    view = c1.radio("Sort photos by", ["Hidden layer", "Pixels"], horizontal=True, format_func=lambda v: "What the network noticed" if v == "Hidden layer" else "Raw pixels")
    info = R["insights"][view]; T = pd.DataFrame(info["table"]).set_index("k")
    k = c2.slider("Number of groups", 2, 10, info["k"], help="We start with the number our report uses. Adding more groups after that helps only a little.")
    key = "hid" if view == "Hidden layer" else "pix"
    cl, dist, xy, y = A[f"{key}_cl{k}"], A[f"{key}_d{k}"], A[f"{key}_xy"], A["ins_labels"]
    present = [int(c) for c in np.unique(cl)]
    g = c3.selectbox("Highlight a group", present, format_func=lambda c: f"Group {c + 1} - mostly {CLASSES[np.bincount(y[cl == c], minlength=6).argmax()]}")
    other = R["insights"]["Pixels" if view == "Hidden layer" else "Hidden layer"]; To = pd.DataFrame(other["table"]).set_index("k")
    pur_h, pur_p = (T, To)[view != "Hidden layer"].purity[k], (T, To)[view == "Hidden layer"].purity[k]
    a, b = st.columns([1.2, 1])
    with a:
        df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "Scene": [CLASSES[i] for i in y], "Group": cl + 1, "on": cl == g})
        ch = alt.Chart(df).mark_circle().encode(
            x=alt.X("x:Q", title=f"First main pattern ({pct(info['var2'][0])} of all variation)"), y=alt.Y("y:Q", title=f"Second main pattern ({pct(info['var2'][1])})"),
            color=alt.condition("datum.on", alt.value(ORANGE), alt.value(GREY)), opacity=alt.condition("datum.on", alt.value(.8), alt.value(.45)),
            size=alt.condition("datum.on", alt.value(45), alt.value(22)), order="on:N", tooltip=["Scene", "Group"])
        st.altair_chart(ch.properties(height=360))
        st.caption("Each dot is one photo, placed with PCA, which squeezes thousands of numbers into two. Dots close together are similar. Orange dots are the group you chose.")
    with b:
        mix = np.bincount(y[cl == g], minlength=6)
        st.markdown(f"**Group {g + 1}: {mix.sum()} photos.** What is in it?")
        st.altair_chart(hbar(pd.DataFrame({"Scene": CLASSES, "Share": 100 * mix / mix.sum()}), "Share", "Scene", "% of this group", ".0f", CLASSES, [0, 110]))
        err, allerr = A["ins_wrong"][cl == g].mean(), A["ins_wrong"].mean()
        st.markdown(f"The network mis-tags **{pct(err)}** of this group, against {pct(allerr)} of all photos shown. "
                    + ("**This is a difficult group: send these photos to a person first.**" if err > 1.1 * allerr else
                       "**This is a safe group: these tags could be approved in bulk.**" if err < .5 * allerr else
                       "This group is safer than average." if err < .8 * allerr else "That is about average."))
    st.markdown("**Most typical photos of this group**")
    idx = np.where(cl == g)[0]; idx = idx[np.argsort(dist[idx])][:12]
    image_grid([Image.fromarray(A["ins_images"][i]).resize((160, 160)) for i in idx], [CLASSES[y[i]] for i in idx], 6)
    st.subheader("What does this tell us?")
    st.markdown(f"With {k} groups, **{pct(pur_p)}** of photos share their group's main scene when we sort by raw pixels, and **{pct(pur_h)}** when we sort by what the network noticed. "
                + ("The network has learned to arrange photos by scene, not only by brightness and colour, although many groups are still mixed." if pur_h > pur_p + .02 else "At this number of groups, the network view is no cleaner than raw pixels."))
    st.markdown("**How to use it:** groups that contain a single scene can be approved in bulk. Mixed groups show where human checking is worth the time.")


def page_recommendation():
    C = R["confidence"]
    st.title("What should you do?")
    st.markdown("📷 Here to test a photo? [Go straight to **Try it**](#try-it).")
    if not review:
        st.markdown(f"### Turn on automatic tags for all six scenes\nEach scene reached our {pct(TARGET)} target on unseen photos.")
    elif not ready:
        st.markdown(f"### Do not tag fully automatically yet\nNo scene reached our {pct(TARGET)} target. Use the tags as suggestions that a person confirms.")
    else:
        st.markdown(f"### Tag {words(ready)} automatically. Keep a person checking {words(review)}.")
    a, b = st.columns([1, 1.1])
    with a:
        df = recall.mul(100).rename_axis("Scene").reset_index(name="Found")
        order = list(recall.sort_values(ascending=False).index)
        st.altair_chart(hbar(df, "Found", "Scene", "% of photos of this scene that were found (recall)", ".0f", order, [0, 110], 100 * TARGET, "target"))
        if ready:
            st.markdown("**When the network uses one of these tags, how often is it right?** " + ", ".join(f"{c}: {pct(precision[c])}" for c in ready) + ".")
            close = [c for c in ready if recall[c] - margin / 100 < TARGET]
            if close:
                st.info(f"**Only just above the target:** {words(close)}. Start with this, but check a regular sample of the tags.")
    with b:
        st.markdown(
            f"**Evidence from {R['counts']['test']:,} photos the network had never seen**\n"
            f"- It tagged **{pct(te_nn['accuracy'], 1)}** correctly, against {pct(te_base['accuracy'], 1)} for the simple model.\n"
            f"- The strongest scene is **{recall.idxmax()}** ({pct(recall.max())} found) and the weakest is **{recall.idxmin()}** ({pct(recall.min())}).\n"
            f"- **A safer rule:** only tag when the network is at least **{pct(C['threshold'])} sure**. That covers **{pct(C['auto_tagged'])}** of photos, and **{pct(C['correct'])}** of those tags are right.\n\n"
            f"**How confident are we?** Accuracy varied by about ±{100 * cv_nn['accuracy'][1]:.1f} points between repeated rounds, and the final test gave "
            f"{pct(te_nn['accuracy'], 1)} against {pct(cv_nn['accuracy'][0], 1)} in validation. The score of a single scene is less certain: "
            f"it could be about {margin:.0f} points higher or lower by chance.")

    st.subheader("Try it: which scene is in your photo?", anchor="try-it")
    st.markdown("Upload an outdoor photo, or pick one of our test photos. Your photo is only used for this prediction and is not saved.")
    l, r = st.columns([1, 1.2])
    img = truth = None
    with l:
        up = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
        ex = st.selectbox("or choose a test photo", range(len(A["trial_images"])), format_func=lambda i: f"Test photo {i + 1}")
        if up is not None:
            try:
                img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
            except Exception:
                st.error("This file could not be opened as a photo. Please try a JPG, PNG or WEBP.")
        else:
            img, truth = Image.fromarray(A["trial_images"][ex]), CLASSES[A["trial_labels"][ex]]
    if img is not None:
        p = predict(img); top = int(p.argmax())
        show = img.copy(); show.thumbnail((320, 320)); l.image(show)
        with r:
            st.metric("Predicted scene", CLASSES[top])
            st.markdown(f"The network is **{pct(p[top])} sure**.")
            if p[top] >= C["threshold"]:
                st.success(f"✓ Tag automatically. The network is at least {pct(C['threshold'])} sure.")
            else:
                st.warning(f"👤 Send to a person. The network is less than {pct(C['threshold'])} sure.")
            order = [CLASSES[i] for i in np.argsort(-p)]
            st.altair_chart(hbar(pd.DataFrame({"Scene": CLASSES, "Sure": 100 * p}), "Sure", "Scene", "How sure the network is (%)", ".0f", order, [0, 110]))
            if truth: st.caption(f"The correct answer for this test photo is: {truth}.")

    a, b = st.columns(2)
    with a:
        st.subheader("What are the limits?")
        st.markdown(
            "- The network always answers with one of six scenes, even for a photo of a cat.\n"
            "- It learned what to expect at each position in the photo, so the same object in another corner looks new to it.\n"
            "- Each photo has one label only. A street full of buildings can count as a mistake either way.\n"
            "- It learned from clean outdoor photos. Night shots, people and indoor photos were not tested.")
    with b:
        st.subheader("Next steps")
        st.markdown(
            "1. Run the safer rule on a small sample of real user photos and count the corrections.\n"
            "2. Add an \"other\" option for photos that show none of the six scenes.\n"
            "3. Allow two tags per photo, for example *street* and *buildings*.\n"
            "4. Try a convolutional network, which recognises a pattern wherever it appears.")


# ---------- Navigation ----------
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]


def go(step):
    st.session_state.page = PAGES[PAGES.index(st.session_state.page) + step]


with st.sidebar:
    st.markdown("### Natural scene tagging")
    st.radio("Story pages", PAGES, key="page")
    st.caption("BAI1033 Final Project\n\nGroup 4 SceneSort: Chen Zi Yau, Yeoh Yi Huang, Seow Nixon, Shi Zhiyi")

if R.get("quick_run"):
    st.error("These numbers come from a quick code check (QUICK_RUN), not from the full dataset. Do not present them.")

here = PAGES.index(st.session_state.page)
[page_problem, page_data, page_models, page_diagnosis, page_insights, page_recommendation][here]()

st.divider()
left, _, right = st.columns([1.4, 3, 1.4])
if here > 0:
    left.button(f"← {PAGES[here - 1]}", on_click=go, args=(-1,))
if here < len(PAGES) - 1:
    right.button(f"{PAGES[here + 1]} →", on_click=go, args=(1,), type="primary")

# Streamlit keeps the old scroll position, so start every newly opened page at its top
if st.session_state.get("shown") != here:
    st.session_state.shown = here
    try:
        st.html(f"<script>/* page {here + 1} */ document.querySelector('[data-testid=stMain]')?.scrollTo(0, 0)</script>",
                unsafe_allow_javascript=True)
    except TypeError:
        pass                                                   # Streamlit older than 1.52: no scrolling, nothing else changes
