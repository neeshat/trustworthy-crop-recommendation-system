
import os, json
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import crop_cascade_lib as ccl

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="CSAC | Certified Crop Advisor", page_icon="🌾", layout="wide")


@st.cache_resource
def load_summary():
    return json.load(open(os.path.join(HERE, "summary.json")))


@st.cache_resource
def load_bundle(key):
    return joblib.load(os.path.join(HERE, f"bundle_{key}.joblib"))


summary = load_summary()
st.title("🌾 CSAC: Certified Sensor-Acquisition Cascade for Crop Recommendation")
st.caption("Measure cheap sensors first. Pay for laboratory tests only when the recommendation is not yet safe to certify. "
           "Two finite-sample certificates: (1) bounded accuracy loss versus using every sensor, (2) conformal coverage at the stopping stage.")

with st.sidebar:
    st.header("Settings")
    ds_key = st.selectbox("Dataset / region", list(summary["datasets"].keys()), format_func=lambda k: summary["datasets"][k]["pretty"])
    eps = st.select_slider("Tolerated accuracy loss vs all sensors (eps)", options=summary["eps_modes"], value=0.03)
    alpha = st.select_slider("Conformal error level alpha (set covers the right crop w.p. >= 1 - alpha)", options=summary["alphas"], value=0.02)

B = load_bundle(ds_key)
cm = B["modes"][str(eps)]
K = cm.K
classes = B["classes"]
tab_adv, tab_cert, tab_ev, tab_about = st.tabs(["Advisor", "Certificates", "Evidence", "About"])

with tab_adv:
    st.subheader(f"Crop advisor - {B['pretty']}")
    lam = cm.taus[0] if len(cm.taus) else float("inf")
    if np.isinf(lam):
        st.info("At this tolerance no early exit could be certified on the calibration data, so all sensor tiers are used.")
    else:
        st.write(f"Certified confidence threshold lambda = **{lam:.3g}** (stop early only if the calibrated top-crop probability is at least lambda).")
    row, have = {}, [True] * K
    for k in range(K):
        feats_new = [f for f in cm.stage_features[k] if k == 0 or f not in cm.stage_features[k - 1]]
        cost_new = sum(B["costs"][f] for f in feats_new)
        with st.expander(f"Tier {k + 1}: {', '.join(feats_new)}   (cost units: {cost_new})", expanded=(k == 0)):
            if k > 0:
                have[k] = st.checkbox(f"I have measured tier {k + 1}", value=False, key=f"have_{ds_key}_{eps}_{k}")
            cols = st.columns(min(3, len(feats_new)))
            for i, f in enumerate(feats_new):
                meta = B["feature_meta"][f]
                with cols[i % len(cols)]:
                    if meta["type"] == "cat":
                        row[f] = st.selectbox(f, meta["values"], key=f"in_{ds_key}_{f}")
                    else:
                        row[f] = st.number_input(f, min_value=float(meta["min"]), max_value=float(meta["max"]),
                                                 value=float(meta["median"]), key=f"in_{ds_key}_{f}")
    if st.button("Recommend", type="primary"):
        final = None
        for k in range(K):
            if k > 0 and not have[k]:
                feats_new = [f for f in cm.stage_features[k] if f not in cm.stage_features[k - 1]]
                st.warning(f"Not yet certifiable at tier {k}. Please measure tier {k + 1} ({', '.join(feats_new)}) and tick the box above.")
                break
            r = cm.stage_result(k, pd.DataFrame([row]), alpha)
            st.write(f"**Stage {k + 1}**: top crop = {classes[r['top1']]}, confidence = {r['confidence']:.3f} -> "
                     f"{'STOP' if r['stop'] else 'not confident enough, next tier needed'}")
            if r["stop"]:
                final = r
                break
        if final is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Recommended crop", classes[final["top1"]])
            c2.metric("Sensing cost used", f"{final['cost_so_far']:.0f} / {final['full_cost']:.0f}",
                      delta=f"-{100 * (1 - final['cost_so_far'] / final['full_cost']):.0f}% vs all sensors", delta_color="inverse")
            c3.metric("Certified set size", len(final["set"]))
            st.success(f"With probability >= {1 - alpha:.0%} the suitable crop is in: **{', '.join(classes[i] for i in final['set'])}**")
            pr = pd.DataFrame({"crop": classes, "probability": final["probs"]}).sort_values("probability", ascending=False).head(8)
            st.altair_chart(alt.Chart(pr).mark_bar().encode(x="probability:Q", y=alt.Y("crop:N", sort="-x")))

with tab_cert:
    st.subheader("What is certified?")
    st.markdown(f"""
* **Accuracy-gap certificate (Learn-then-Test):** with confidence {1 - summary['delta']:.0%} over the calibration sample, the probability that the cascade's
  decision differs from the decision of the full-sensor model is **at most {eps:.0%}**. Hence accuracy is at most {eps:.0%} below the all-sensor accuracy.
* **Coverage certificate (Mondrian conformal):** conditional on the stopping stage (merged where data are scarce), the returned set contains the suitable crop
  with probability **at least {1 - alpha:.0%}** (exchangeability assumed).
""")
    tr = pd.DataFrame(summary["tradeoff"][ds_key])
    st.dataframe(tr)
    ch = alt.Chart(tr).mark_line(point=True).encode(x=alt.X("eps:Q", title="tolerated accuracy loss eps"),
                                                    y=alt.Y("saving_pct:Q", title="certified sensing-cost saving (%)"),
                                                    tooltip=["eps", "saving_pct", "macro_f1", "coverage", "set_size"])
    st.altair_chart(ch)

with tab_ev:
    st.subheader("Held-out evidence (cross-validation)")
    main = pd.DataFrame(summary["main"])
    st.dataframe(main[main["Dataset"] == B["pretty"]])
    fdir = os.path.join(HERE, "figures")
    for fn in ["fig08_cost_performance_tradeoff.png", "fig09_exit_and_stage_coverage.png", "fig18_certificate_validity.png"]:
        if os.path.exists(os.path.join(fdir, fn)):
            st.image(os.path.join(fdir, fn), caption=fn)

with tab_about:
    st.markdown("""
**Method.** Sensors are grouped into cost tiers. Stage *k* uses tiers 1..k. A calibrated-confidence gate stops the cascade; the gate threshold is selected
with **Learn-then-Test** so the accuracy loss relative to the full-sensor decision is certified. Prediction sets come from **Mondrian split-conformal prediction
whose categories are exit stages**. Model family and hyper-parameters were found with NSGA-III. Limitations: guarantees assume exchangeability; they degrade
under covariate shift (recalibrate locally); costs are relative assumptions.
""")
