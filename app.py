"""Clinician web interface (Streamlit). Run with run_app.bat, then open http://localhost:8501"""
import pandas as pd
import streamlit as st

from xai import config, core, db, pipeline

st.set_page_config(page_title="XAI Chest X-ray", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Loading model (first time only)...")
def model_for(key):
    return pipeline.get_model(key)


st.title("Explainable AI: Multi-Disease Chest X-ray Analysis")
st.caption("DenseNet-121 / ResNet-50 multi-label CNN with Grad-CAM, Integrated Gradients and LIME. "
           "Research prototype, not for clinical use.")

with st.sidebar:
    st.header("Settings")
    opts = core.available_models()
    model_label = st.selectbox("Model", list(opts))
    model_key = opts[model_label]
    methods = st.multiselect("Explanation methods", ["Grad-CAM", "Integrated Gradients", "LIME"],
                             default=["Grad-CAM", "Integrated Gradients", "LIME"])
    top_k = st.slider("Explain top findings", 1, 3, 2)
    st.caption(f"Device: **{core.device()}**  ·  LIME samples: {config.LIME_SAMPLES}")

tab_analyse, tab_history, tab_feedback = st.tabs(["Analyse", "History", "Feedback log"])

with tab_analyse:
    c1, c2 = st.columns([1, 2])
    with c1:
        patient = st.text_input("Patient reference (optional, no real names)")
        up = st.file_uploader("Upload chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
        go = st.button("Analyse", type="primary", disabled=up is None or not methods)

    if go:
        model_for(model_key)
        with st.spinner("Predicting and generating explanations..."):
            try:
                st.session_state["result"] = pipeline.analyse(up.getvalue(), patient, model_key, tuple(methods), top_k)
            except ValueError as e:
                st.error(str(e))

    r = st.session_state.get("result")
    if r:
        with c1:
            st.image(r["image"], caption=f"Study #{r['study_id']} (preprocessed 224×224)", width="stretch")
            st.caption(f"{r['model']} · {r['device']} · prediction {r['seconds']['prediction']} s, "
                       f"total {r['seconds']['total']} s")
            if r["report_path"]:
                st.download_button("Download PDF report", open(r["report_path"], "rb").read(),
                                   file_name=r["report_path"].name, mime="application/pdf")
        with c2:
            st.subheader("Predictions")
            df = pd.DataFrame({"Finding": [k.replace("_", " ") for k in r["predictions"]],
                               "Score": list(r["predictions"].values())})
            df["Result"] = df["Score"].map(lambda p: "Likely present" if p >= config.POSITIVE_THRESHOLD else "—")
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

        for ex in r["explanations"]:
            st.subheader(f"Why {ex.label.replace('_', ' ')}? (score {ex.prob:.2f})")
            cols = st.columns(len(ex.maps))
            for col, (name, img) in zip(cols, ex.maps.items()):
                col.image(img, caption=name, width="stretch")

        st.divider()
        st.subheader("Clinician feedback")
        with st.form("fb"):
            lab = st.selectbox("Finding", list(r["predictions"]))
            verdict = st.radio("Prediction is", ["correct", "incorrect", "unsure"], horizontal=True)
            comment = st.text_input("Comment (optional)")
            if st.form_submit_button("Save feedback"):
                db.add_feedback(r["study_id"], lab, verdict, comment)
                st.success("Saved. Feedback is stored for the next training cycle.")

with tab_history:
    rows = db.recent_studies(50)
    if rows:
        st.dataframe(pd.DataFrame(rows)[["id", "created_at", "patient_ref", "model", "report_path"]],
                     hide_index=True, width="stretch")
    else:
        st.info("No studies yet.")

with tab_feedback:
    fb = db.feedback_rows()
    if fb:
        st.dataframe(pd.DataFrame(fb)[["study_id", "created_at", "label", "verdict", "comment"]],
                     hide_index=True, width="stretch")
    else:
        st.info("No feedback yet.")
