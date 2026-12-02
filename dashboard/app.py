import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="HAR Dashboard", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
COLOR = {"WALKING": "#3b82f6", "WALKING_UPSTAIRS": "#8b5cf6", "WALKING_DOWNSTAIRS": "#ec4899",
         "SITTING": "#f59e0b", "STANDING": "#10b981", "LAYING": "#64748b"}
nice = lambda s: s.replace("_", " ").title()

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.hero {border-radius: 20px; padding: 28px 32px; color: #fff; display: flex; align-items: center; gap: 28px;
       box-shadow: 0 10px 30px rgba(0,0,0,.18);}
.hero .lbl {opacity: .85; font-size: 13px; letter-spacing: .12em; text-transform: uppercase;}
.hero .act {font-size: 40px; font-weight: 800; line-height: 1.1;}
.hero .conf {font-size: 18px; margin-top: 6px; opacity: .95;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600;
        background: rgba(255,255,255,.22); margin-top: 10px;}
div[data-testid="stMetric"] {background: rgba(128,128,128,.10); border-radius: 14px; padding: 14px 18px;}
</style>
""", unsafe_allow_html=True)


FILES = [os.path.join(MODEL_DIR, f) for f in
         ("human_activity_model.keras", "X_test.npy", "y_test.npy", "label_classes.npy")]


@st.cache_resource
def load(stamp):  # _stamp = file mtimes, so retraining in the notebook invalidates the cache
    paths = FILES
    if not all(map(os.path.exists, paths)):
        return None
    model = tf.keras.models.load_model(paths[0])
    X, y = np.load(paths[1]), np.load(paths[2])
    labels = [str(l) for l in np.load(paths[3], allow_pickle=True)]
    proba = model.predict(X, verbose=0)  # predict once, reuse everywhere
    return model, X, y, labels, proba


data = load(tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in FILES))
if data is None:
    st.error("Model artifacts not found. Run notebook/Human_Activity_Recognition.ipynb first.")
    st.stop()
model, X, y, labels, proba = data
pred = proba.argmax(1)
MOTION = np.linalg.norm(X[:, :, :3], axis=2).mean(1)  # average body-acceleration strength per window
TYPICAL = np.array([MOTION[y == k].mean() for k in range(len(labels))])  # typical value per activity


SENSORS = {"Body accelerometer": slice(0, 3), "Gyroscope": slice(3, 6), "Total accelerometer": slice(6, 9)}
SEG = 16  # 128 timesteps / 8 slices = 0.32 s each at 50 Hz


@st.cache_data(show_spinner=False)
def explain(i):
    """Occlusion: zero a slice of the window (zero = mean, inputs are standardized), measure the drop in
    confidence for the predicted class. ponytail: crude vs SHAP/Grad-CAM, but model-agnostic and 11 passes."""
    p = pred[i]
    variants = []
    for k in range(128 // SEG):
        v = X[i].copy(); v[k * SEG:(k + 1) * SEG] = 0; variants.append(v)
    for sl in SENSORS.values():
        v = X[i].copy(); v[:, sl] = 0; variants.append(v)
    drop = proba[i, p] - model.predict(np.array(variants), verbose=0)[:, p]
    return drop[:128 // SEG], drop[128 // SEG:]


def show_prediction(i, tag):
    t_drop, s_drop = explain(i)
    p, a = int(pred[i]), int(y[i])
    ok = p == a
    c = COLOR[labels[p]]
    st.markdown(f"""
<div class="hero" style="background: linear-gradient(135deg, {c}, {c}aa);">
  <div>
    <div class="lbl">Model prediction</div>
    <div class="act">{nice(labels[p])}</div>
    <div class="conf">{proba[i, p]*100:.1f}% confidence</div>
    <div class="badge">{'Correct' if ok else 'Incorrect'} - actual activity: {nice(labels[a])}</div>
  </div>
</div>""", unsafe_allow_html=True)

    left, right = st.columns([1, 2])
    with left:
        order = np.argsort(proba[i])
        fig = go.Figure(go.Bar(
            x=proba[i][order], y=[nice(labels[k]) for k in order], orientation="h",
            marker_color=[COLOR[labels[k]] for k in order],
            text=[f"{v*100:.1f}%" for v in proba[i][order]], textposition="outside"))
        fig.update_layout(title="Class probabilities", xaxis=dict(range=[0, 1.15], showgrid=False),
                          height=560, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch", key=f"prob_{tag}")
    with right:
        st.caption("**What the phone sensed.** Three sensors, 128 readings over 2.56 s. "
                   "Red shading marks the moments the model relied on most.")
        axes = st.toggle("Show X / Y / Z axes separately", key=f"raw_{tag}")
        panels = [("Body acceleration: how hard the body speeds up and slows down", slice(0, 3), False),
                  ("Rotation (gyroscope): how fast the phone twists", slice(3, 6), False),
                  ("Total acceleration (incl. gravity): which way the phone is tilted", slice(6, 9), True)]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                            subplot_titles=[p[0] for p in panels])
        t_s = np.arange(128) / 50
        for row, (title, sl, always_axes) in enumerate(panels, 1):
            if axes or always_axes:
                for ax, col in zip("XYZ", ("#ef4444", "#22c55e", "#3b82f6")):
                    fig.add_scatter(x=t_s, y=X[i][:, sl][:, "XYZ".index(ax)], name=ax, mode="lines",
                                    line=dict(color=col, width=1.8), legendgroup=ax,
                                    showlegend=row == 3, row=row, col=1)
            else:
                fig.add_scatter(x=t_s, y=np.linalg.norm(X[i][:, sl], axis=1), mode="lines", fill="tozeroy",
                                line=dict(color=c, width=2.5), showlegend=False, row=row, col=1)
        for k, d in enumerate(t_drop):  # darker band = model relied more on this moment
            fig.add_vrect(x0=k * SEG / 50, x1=(k + 1) * SEG / 50, line_width=0, layer="below", row="all", col=1,
                          fillcolor="#dc2626", opacity=float(np.clip(d / max(t_drop.max(), 1e-6), 0, 1)) * 0.35)
        fig.update_annotations(font_size=12, xanchor="left", x=0)
        fig.update_xaxes(title_text="Seconds", row=3, col=1)
        fig.update_yaxes(title_text="Strength" if not axes else "Level", row=1, col=1)
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0),
                          legend=dict(orientation="h", y=-0.12, title_text="Axis "))
        st.plotly_chart(fig, width="stretch", key=f"sig_{tag}")
        st.caption("Tip: walking shows repeating waves in the first two panels, while sitting, standing and "
                   "laying look flat. Laying and standing differ in the third panel because the phone is tilted differently.")

    st.subheader("Why did the model say this?")
    e1, e2 = st.columns([1, 1])
    names = list(SENSORS)
    with e1:
        fig = go.Figure(go.Bar(x=s_drop * 100, y=names, orientation="h", marker_color=c))
        fig.update_layout(title="Which sensor mattered", xaxis_title="Confidence lost without it (percentage points)",
                          height=240, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch", key=f"why_{tag}")
        st.caption("A bar to the left (negative) means hiding that sensor made the model more confident, so it was not helping.")
    with e2:
        top_s, top_t = int(s_drop.argmax()), int(t_drop.argmax())
        r = int(np.argsort(proba[i])[-2])  # runner-up class
        gap = (proba[i, p] - proba[i, r]) * 100
        st.markdown(f"""
1. **Movement level.** This window's average movement is **{MOTION[i]:.2f}**. Typical for
   {nice(labels[p])} is {TYPICAL[p]:.2f}; for the runner-up, {nice(labels[r])}, it is {TYPICAL[r]:.2f}.
2. **Sensor.** Hiding the **{names[top_s].lower()}** cuts confidence by {s_drop[top_s]*100:.1f} points, the most of any sensor.
3. **Moment.** The most influential part is **{top_t*SEG/50:.2f}s to {(top_t+1)*SEG/50:.2f}s** ({t_drop[top_t]*100:.1f} points).
4. **Margin.** {proba[i, p]*100:.1f}% for {nice(labels[p])} vs {proba[i, r]*100:.1f}% for {nice(labels[r])}:
   {'a clear call' if gap > 30 else 'a close call'}.""")
        if not ok:
            similar = abs(TYPICAL[a] - TYPICAL[p]) < 0.15 * TYPICAL.max()
            st.error(f"**Why it was wrong:** the actual activity was {nice(labels[a])} (typical movement "
                     f"{TYPICAL[a]:.2f}) but this window's movement ({MOTION[i]:.2f}) is "
                     f"{'also close to' if similar else 'nearer to'} {nice(labels[p])} ({TYPICAL[p]:.2f}). "
                     + ("These two activities look alike in the sensor data, so they are easy to confuse."
                        if similar else "The model followed the sensor pattern rather than the true label."))


st.title("Human Activity Recognition")
st.caption("CNN-LSTM · UCI HAR · 30 subjects · smartphone accelerometer + gyroscope · 50 Hz")

_acc = (pred == y).mean()
if _acc < 0.6 or len(np.unique(pred)) < len(labels) // 2:
    st.warning(f"Model health check: test accuracy is only {_acc*100:.1f}% and it predicts "
               f"{len(np.unique(pred))} of {len(labels)} activities. The model looks undertrained, "
               "so the predictions and explanations below are not meaningful. Retrain it in the notebook.")

tab_pred, tab_live, tab_train = st.tabs(["Predict", "Live replay", "Training"])

with tab_pred:
    f1, f2, f3 = st.columns([2, 1, 4])
    activity = f1.selectbox("Filter by actual activity", ["All"] + [nice(l) for l in labels])
    pool = np.arange(len(X)) if activity == "All" else \
        np.where(y == [nice(l) for l in labels].index(activity))[0]
    st.session_state.setdefault("pick", 0)
    f2.write("")
    if f2.button("Random sample", width="stretch"):
        st.session_state.pick = int(np.random.randint(len(pool)))
    pos = f3.slider("Sample", 0, len(pool) - 1, min(st.session_state.pick, len(pool) - 1))
    st.caption("The big card is the model's answer. The left chart shows how confident it is in each of the 6 "
               "activities (probabilities add up to 100%). The right chart is the raw sensor data the model "
               "was given. Compare the prediction with the actual activity to see whether it was right.")
    show_prediction(int(pool[pos]), 'pred')

with tab_live:
    st.caption("Press Play to feed the model one window after another, as if the phone were streaming live. "
               "Each bar below is one prediction, coloured by the activity the model chose. "
               "A red outline means that prediction was wrong.")
    st.session_state.setdefault("t", 0)
    c1, c2, c3 = st.columns([1, 1, 3])
    playing = c1.toggle("Play", value=False)
    speed = c3.select_slider("Seconds per window", [0.5, 1.0, 1.5, 2.0, 3.0], value=1.0)
    if c2.button("Restart"):
        st.session_state.t = 0

    @st.fragment(run_every=speed if playing else None)
    def live():
        if playing:
            st.session_state.t = (st.session_state.t + 1) % len(X)
        b1, b2, b3 = st.columns([1, 1, 6])
        b1.button("Previous", key="prev", width="stretch",
                  on_click=lambda: st.session_state.update(t=max(0, st.session_state.t - 1)))
        b2.button("Next", key="next", width="stretch",
                  on_click=lambda: st.session_state.update(t=min(len(X) - 1, st.session_state.t + 1)))
        t = b3.slider("Window number (drag to jump anywhere; turn Play off to hold)", 0, len(X) - 1, key="t")
        show_prediction(t, 'live')
        lo = max(0, t - 29)
        idx = np.arange(lo, t + 1)
        fig = go.Figure()
        for k, l in enumerate(labels):
            m = pred[idx] == k
            fig.add_bar(x=idx[m], y=np.ones(m.sum()), name=nice(l), marker_color=COLOR[l],
                        marker_line_color=["#dc2626" if pred[n] != y[n] else COLOR[l] for n in idx[m]],
                        marker_line_width=3,
                        customdata=[nice(labels[y[n]]) for n in idx[m]],
                        hovertemplate="Window %{x}<br>Predicted: " + nice(l) + "<br>Actual: %{customdata}<extra></extra>")
        fig.update_layout(title="Last 30 predictions (red outline = wrong)", height=180, bargap=0.05,
                          margin=dict(l=0, r=0, t=40, b=0), yaxis=dict(visible=False),
                          xaxis_title="Window number", legend=dict(orientation="h", y=-0.5))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Window {t + 1} / {len(X)}")

    live()

with tab_train:
    hp = os.path.join(MODEL_DIR, "history.json")
    if not os.path.exists(hp):
        st.info("No training history found. Re-run the notebook to create model/history.json.")
    else:
        h = json.load(open(hp))
        st.caption("How the model improved while training. Accuracy should rise and loss should fall. "
                   "If the validation line (data held out during training) stays close to the training line, "
                   "the model is generalising rather than memorising.")
        c = st.columns(3)
        c[0].metric("Training accuracy (final)", f"{h['accuracy'][-1]*100:.1f}%")
        c[1].metric("Validation accuracy (final)", f"{h['val_accuracy'][-1]*100:.1f}%")
        c[2].metric("Test accuracy", f"{(pred == y).mean()*100:.1f}%")
        l, r = st.columns(2)
        for col, key, title in ((l, "accuracy", "Accuracy"), (r, "loss", "Loss")):
            fig = go.Figure([go.Scatter(x=list(range(1, len(h[key]) + 1)), y=h[key], name="Training"),
                             go.Scatter(x=list(range(1, len(h[key]) + 1)), y=h["val_" + key], name="Validation")])
            fig.update_layout(title=title, xaxis_title="Epoch", height=340, legend=dict(orientation="h", y=-0.25),
                              margin=dict(l=0, r=0, t=40, b=0))
            col.plotly_chart(fig, width="stretch", key=f"curve_{key}")
