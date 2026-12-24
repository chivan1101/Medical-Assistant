from urllib.parse import quote_plus

import streamlit as st


st.set_page_config(
    page_title="Medical Assistant",
    page_icon="+",
    layout="centered",
)

TOPICS = {
    "The common cold": {
        "answer": (
            "Colds are caused by viruses and often improve on their own. "
            "Antibiotics do not treat viral infections. Symptoms can overlap "
            "with other illnesses, and this demo cannot determine their cause."
        ),
        "url": "https://medlineplus.gov/commoncold.html",
    },
    "Better sleep": {
        "answer": (
            "Sleep needs differ by age and person. Keeping a regular sleep "
            "schedule is one general habit that may support healthy sleep. "
            "Talk with a healthcare professional about persistent sleep problems."
        ),
        "url": "https://medlineplus.gov/sleepdisorders.html",
    },
    "Nutrition": {
        "answer": (
            "Nutrition needs vary with a person's age, health, and other "
            "circumstances. MedlinePlus provides general information; a "
            "healthcare professional can help with individual needs."
        ),
        "url": "https://medlineplus.gov/nutrition.html",
    },
}

st.title("Medical Assistant")
st.caption("A simple guide to trusted, general health information")
st.info(
    "This demo provides general educational information, not diagnoses or "
    "personalized medical advice. If someone may be in immediate danger or "
    "has severe symptoms, contact local emergency services."
)

st.subheader("Search health information")
st.write(
    "Enter a topic to find information from MedlinePlus, a service of the "
    "U.S. National Library of Medicine. Do not include names or other "
    "identifying details."
)

with st.form("health_information_search"):
    question = st.text_input(
        "What would you like to learn about?",
        placeholder="For example: seasonal allergies",
    )
    submitted = st.form_submit_button("Search")

if submitted:
    query = question.strip()
    if not query:
        st.warning("Enter a health topic to search.")
    else:
        search_url = f"https://medlineplus.gov/search/?query={quote_plus(query)}"
        st.link_button("View MedlinePlus search results", search_url)
        st.caption("Your search is sent to MedlinePlus when you open the results.")

st.divider()
st.subheader("Quick answers")
topic = st.selectbox("Choose a topic", ["Select a topic", *TOPICS])
if topic != "Select a topic":
    st.write(TOPICS[topic]["answer"])
    st.link_button("Read more on MedlinePlus", TOPICS[topic]["url"])

st.caption(
    "This demo does not save submitted questions. Information is for general "
    "education and is not a substitute for care from a qualified professional."
)
