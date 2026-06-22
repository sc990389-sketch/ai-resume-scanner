import streamlit as st
import pickle

st.set_page_config(
    page_title="Resume Screening AI",
    page_icon="📄"
)

st.title("Resume Screening AI System")

tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
model = pickle.load(open("rf_classifier.pkl", "rb"))

resume_text = st.text_area(
    "Paste Resume Text Here",
    height=250
)

if st.button("Search"):

    if resume_text.strip() == "":

        st.warning("Please enter resume text")

    else:

        vector = tfidf.transform([resume_text])

        prediction = model.predict(vector)[0]

        st.markdown(
            f"""
            <div style="
            background:#0d6efd;
            color:Red;
            padding:20px;
            border-radius:10px;
            text-align:center;
            font-size:25px;
            ">
            Predicted Category : {prediction}
            </div>
            """,
            unsafe_allow_html=True
        )