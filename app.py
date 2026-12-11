
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Data Science Job Market Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Science Job Market Analysis")
st.markdown(
    "Explore job opportunities, employer requirements "
    "and in-demand data science skills."
)

# Load datasets
@st.cache_data
def load_data():
    postings = pd.read_csv("job_postings (1).csv")
    skills = pd.read_csv("job_skills (1).csv")
    return postings, skills

try:
    postings, skills = load_data()
except Exception as e:
    st.error(f"Unable to load datasets: {e}")
    st.stop()

# Clean data
postings["job_location"] = (
    postings["job_location"].fillna("Unknown")
)
postings["job_title"] = (
    postings["job_title"].fillna("Unknown")
)
postings["search_country"] = (
    postings["search_country"].fillna("Unknown")
)

# Sidebar filters
st.sidebar.header("Dashboard Filters")

countries = sorted(
    postings["search_country"].unique().tolist()
)

selected_countries = st.sidebar.multiselect(
    "Select country",
    countries,
    default=countries
)

levels = sorted(
    postings["job_level"].dropna().unique().tolist()
)

selected_levels = st.sidebar.multiselect(
    "Select job level",
    levels,
    default=levels
)

filtered = postings[
    postings["search_country"].isin(selected_countries)
]

if selected_levels:
    filtered = filtered[
        filtered["job_level"].isin(selected_levels)
    ]
else:
    filtered = filtered.iloc[0:0]

# Summary metrics
col1, col2, col3 = st.columns(3)

col1.metric("Total Job Postings", f"{len(filtered):,}")

col2.metric(
    "Companies",
    f"{filtered['company'].nunique():,}"
)

col3.metric(
    "Countries",
    f"{filtered['search_country'].nunique():,}"
)

st.divider()

# Job titles
st.subheader("Most Common Job Titles")

top_titles = filtered["job_title"].value_counts().head(10)

st.bar_chart(top_titles)

# Locations
st.subheader("Top Job Locations")

top_locations = filtered["job_location"].value_counts().head(10)

st.bar_chart(top_locations)

# Skills analysis
st.subheader("Most Demanded Skills")

merged = filtered.merge(
    skills,
    on="job_link",
    how="inner"
)

skill_data = (
    merged["job_skills"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

skill_counts = skill_data[
    skill_data != ""
].value_counts().head(15)

st.bar_chart(skill_counts)

# Job level
st.subheader("Job Level Distribution")

st.bar_chart(filtered["job_level"].value_counts())

# Job type
st.subheader("Employment Type Distribution")

st.bar_chart(filtered["job_type"].value_counts())

# Data preview
with st.expander("Explore job posting data"):
    st.dataframe(filtered.head(100))

st.caption(
    "Developed by Christopher Wambua Muendo | "
    "Data Science Job Market Analysis"
)
