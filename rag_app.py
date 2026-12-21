import os
import streamlit as st
from rag_assistant import JobMarketRAG

st.set_page_config(page_title="Job Market RAG Assistant", page_icon="🔎", layout="wide")
st.title("🔎 Data Science Job Market — RAG Assistant")
st.write("Ask questions about the job postings. Answers use retrieved records and cite their original postings.")
st.caption("RAG build: dataset-count fix v2")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key and "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
if not api_key:
    st.warning("Add GEMINI_API_KEY to your environment or Streamlit secrets to enable generated answers.")

@st.cache_resource(show_spinner="Loading postings and building the FAISS index…")
def load_rag():
    return JobMarketRAG()

try:
    rag = load_rag()
except Exception as exc:
    st.error(f"Assistant initialisation failed: {exc}")
    st.stop()

st.caption(f"Indexed {len(rag.records):,} unique job postings.")
question = st.text_input("Your question", placeholder="Which skills appear in machine learning engineer postings?")
top_k = st.slider("Postings to retrieve", 3, 10, 5)

if st.button("Ask", type="primary", disabled=not question.strip() or not api_key):
    with st.spinner("Retrieving evidence and generating answer…"):
        try:
            q = question.lower().strip()
            total_count_terms = (
                "total number of unique job postings",
                "total number of job postings",
                "number of unique job postings",
                "how many unique job postings",
                "how many job postings",
                "total number of records",
                "how many records",
                "dataset size",
                "total postings",
            )
            if any(term in q for term in total_count_terms):
                count = len(rag.records)
                result = {
                    "answer": f"The dataset contains {count:,} unique job postings.",
                    "sources": [],
                    "answer_type": "dataset_aggregation",
                    "records_counted": count,
                }
            else:
                result = rag.answer(question, top_k=top_k, api_key=api_key)
            st.subheader("Answer")
            st.markdown(result["answer"])
            st.subheader("Source postings")
            for s in result["sources"]:
                with st.expander(f"[{s['citation']}] {s['title']} — {s['company']} (score {s['similarity']:.3f})"):
                    st.write(f"**Location:** {s['location']}, {s['country']}")
                    st.write(f"**Level:** {s['level']} | **Work arrangement:** {s['job_type']}")
                    st.write(f"**Skills:** {s['skills']}")
                    st.markdown(f"[Open original posting]({s['url']})")
        except Exception as exc:
            st.error(f"Could not answer: {exc}")

with st.expander("Example questions"):
    st.markdown("""
    - What skills are listed for machine learning engineer roles?
    - Which companies have postings for data analysts?
    - What job levels appear in the retrieved postings?
    - What work arrangements are shown in the postings?
    - Which locations are associated with data engineering roles?
    """)
