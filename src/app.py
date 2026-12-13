import streamlit as st
import joblib
import numpy as np
from genai_helper import generate_analysis

model = joblib.load('../model/model.pkl')
tfidf= joblib.load('../model/tfidf.pkl')

st.set_page_config(
    page_title="IT Ticket Classifier", 
    page_icon="🎫"
)

st.title("🎫 Intelligent IT Ticket Classifier")
st.write(
    """
    Enter a support ticket description and
    predict the responsible department.
    """
)

ticket = st.text_area(
    "Ticket Description",
    height=200
)

if st.button("Classify"):
    if ticket.strip() == "":
        st.warning("Please enter a ticket description.")
    else:

        vector = tfidf.transform([ticket])

        prediction = model.predict(vector)[0]

        probabilities = model.predict_proba(vector)[0]

        confidence = np.max(probabilities)

        st.success(
            f"Predicted Department: {prediction}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2%}"
        )
        # Low confidence warning
        if confidence < 0.40:
            st.warning(
                "⚠️ Low confidence prediction. Manual review recommended."
           )
        
        top3_idx = np.argsort(probabilities)[::-1][:3]

        st.subheader("Top Predictions")

        for idx in top3_idx:
            dept = model.classes_[idx]
            prob = probabilities[idx]

            st.write(
               f"**{dept}** ({prob:.2%})"
            )

            st.progress(float(prob))

        with st.spinner("Generating AI Analysis..."):
            analysis = generate_analysis(
            ticket,
            prediction,
            confidence
            )
        st.subheader("🤖 AI Analysis")
        st.write(analysis)