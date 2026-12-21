"""Cited RAG assistant for the Data Science Job Market Analysis project."""
import os
from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd
from google import genai
from sentence_transformers import SentenceTransformer

POSTINGS_FILE = os.getenv("JOB_POSTINGS_FILE", "job_postings (1).csv")
SKILLS_FILE = os.getenv("JOB_SKILLS_FILE", "job_skills (1).csv")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@dataclass
class Posting:
    citation: str
    score: float
    title: str
    company: str
    location: str
    country: str
    level: str
    job_type: str
    skills: str
    url: str
    text: str


class JobMarketRAG:
    def __init__(self, postings_path=POSTINGS_FILE, skills_path=SKILLS_FILE):
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        self.records = self._load_records(postings_path, skills_path)
        if not self.records:
            raise ValueError("No postings loaded. Check the CSV paths.")
        self.documents = [r["text"] for r in self.records]
        vectors = self.encoder.encode(
            self.documents, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @staticmethod
    def _load_records(postings_path, skills_path):
        postings = pd.read_csv(postings_path)
        skills = pd.read_csv(skills_path)
        required_p = {"job_link", "job_title", "company"}
        required_s = {"job_link", "job_skills"}
        if not required_p.issubset(postings.columns):
            raise ValueError(f"Postings file needs columns: {sorted(required_p)}")
        if not required_s.issubset(skills.columns):
            raise ValueError(f"Skills file needs columns: {sorted(required_s)}")

        skills = skills.groupby("job_link", as_index=False)["job_skills"].agg(
            lambda s: ", ".join(str(v) for v in s.dropna().unique())
        )
        merged = postings.merge(skills, on="job_link", how="left")
        merged = merged.drop_duplicates("job_link").reset_index(drop=True)

        records = []
        for _, row in merged.iterrows():
            def val(column):
                value = row.get(column, "Unknown")
                return str(value) if pd.notna(value) else "Unknown"

            item = {
                "url": val("job_link"), "title": val("job_title"),
                "company": val("company"), "location": val("job_location"),
                "country": val("search_country"), "level": val("job_level"),
                "job_type": val("job_type"), "skills": val("job_skills"),
                "first_seen": val("first_seen"),
            }
            item["text"] = (
                f"Job title: {item['title']}. Company: {item['company']}. "
                f"Location: {item['location']}. Country: {item['country']}. "
                f"Experience level: {item['level']}. Work arrangement: {item['job_type']}. "
                f"Skills: {item['skills']}. First seen: {item['first_seen']}. "
                f"Posting URL: {item['url']}."
            )
            records.append(item)
        return records

    def retrieve(self, question, top_k=5):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        q = self.encoder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        k = min(max(1, int(top_k)), len(self.records))
        scores, indices = self.index.search(q, k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
            if idx < 0:
                continue
            r = self.records[int(idx)]
            results.append(Posting(
                f"P{rank}", float(score), r["title"], r["company"], r["location"],
                r["country"], r["level"], r["job_type"], r["skills"], r["url"], r["text"]
            ))
        return results

    def dataset_aggregation_answer(self, question):
        """Return exact full-dataset counts for common ranking questions."""
        q = question.lower().strip()

        # Answer dataset-size questions directly from the deduplicated records.
        total_count_phrases = [
            "total number of unique job postings",
            "total number of job postings",
            "number of unique job postings",
            "how many unique job postings",
            "total number of records",
            "how many records",
            "dataset size",
            "total postings",
        ]
        # Treat the unqualified wording as a dataset-size question only when it
        # does not ask about a specific country, company, role, or other subset.
        if q.strip(" ?.!") == "how many job postings" or any(
            phrase in q for phrase in total_count_phrases
        ):
            count = len(self.records)
            return {
                "answer": f"The dataset contains {count:,} unique job postings.",
                "sources": [],
                "answer_type": "dataset_aggregation",
                "records_counted": count,
            }

        # Exact counts for common country-specific questions.
        country_aliases = {
            "united states": {"united states", "us", "usa", "u.s.", "u.s.a."},
            "united kingdom": {"united kingdom", "uk", "u.k.", "great britain"},
            "canada": {"canada"},
            "australia": {"australia"},
        }
        asks_for_count = any(term in q for term in ("how many", "number of", "count"))
        if asks_for_count:
            for country_name, aliases in country_aliases.items():
                if country_name in q or any(alias in q for alias in aliases):
                    matched = [
                        r for r in self.records
                        if str(r.get("country", "")).strip().lower() in aliases
                    ]
                    if matched:
                        display_name = {
                            "united states": "the United States",
                            "united kingdom": "the United Kingdom",
                        }.get(country_name, country_name.title())
                        count = len(matched)
                        return {
                            "answer": f"There are {count:,} job postings from {display_name}.",
                            "sources": [],
                            "answer_type": "dataset_aggregation",
                            "records_counted": count,
                        }

        # Exact counts for a named company (for example, "from Jobs for Humanity").
        # This must run before the generic retrieval fallback so a specific company
        # count is calculated across every deduplicated posting.
        if asks_for_count:
            normalized_question = " ".join(
                "".join(ch.lower() if ch.isalnum() else " " for ch in q).split()
            )
            company_matches = []
            for record in self.records:
                company = str(record.get("company", "")).strip()
                normalized_company = " ".join(
                    "".join(ch.lower() if ch.isalnum() else " " for ch in company).split()
                )
                if normalized_company and normalized_company in normalized_question:
                    company_matches.append(company)
            if company_matches:
                target_company = max(company_matches, key=len)
                count = sum(
                    1 for record in self.records
                    if str(record.get("company", "")).strip().casefold()
                    == target_company.casefold()
                )
                return {
                    "answer": f"There are {count:,} job postings from {target_company}.",
                    "sources": [],
                    "answer_type": "dataset_aggregation",
                    "records_counted": count,
                }

        def counts_for(values):
            values = pd.Series(values, dtype="object").dropna().astype(str).str.strip()
            values = values[~values.str.lower().isin(["", "unknown", "nan", "none"])]
            return values.value_counts()

        if any(w in q for w in ["skill", "technology", "technologies", "tool", "programming language"]):
            values = []
            for record in self.records:
                values.extend(x.strip() for x in str(record.get("skills", "")).split(",") if x.strip())
            label, counts = "skills", counts_for(values)
        elif any(w in q for w in ["company", "companies", "employer", "organization", "organisation", "firm"]):
            label, counts = "companies", counts_for(r.get("company") for r in self.records)
        elif "country" in q or "countries" in q:
            label, counts = "countries", counts_for(r.get("country") for r in self.records)
        elif any(w in q for w in ["location", "city", "where"]):
            label, counts = "locations", counts_for(r.get("location") for r in self.records)
        elif any(w in q for w in ["job title", "titles", "position", "role"]):
            label, counts = "job titles", counts_for(r.get("title") for r in self.records)
        elif any(w in q for w in ["experience level", "seniority", "job level"]):
            label, counts = "experience levels", counts_for(r.get("level") for r in self.records)
        elif any(w in q for w in ["work arrangement", "job type", "remote", "onsite", "on-site", "hybrid"]):
            label, counts = "work arrangements", counts_for(r.get("job_type") for r in self.records)
        else:
            return None

        if counts.empty:
            answer = f"No usable {label} values were found."
        else:
            answer = f"Across all {len(self.records):,} unique job postings, the most frequent {label} are:\n"
            answer += "\n".join(f"- {name}: {int(count):,}" for name, count in counts.head(10).items())
            answer += "\n\nThese are full-dataset counts, not top-k retrieval examples."

        return {
            "answer": answer,
            "sources": [],
            "answer_type": "dataset_aggregation",
            "records_counted": len(self.records),
        }

    def answer(self, question, top_k=5, api_key=None):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        aggregate = self.dataset_aggregation_answer(question)
        if aggregate is not None:
            return aggregate
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in your environment or Streamlit secrets.")
        sources = self.retrieve(question, top_k)
        if not sources:
            return {"answer": "No relevant postings were retrieved.", "sources": []}

        context = "\n\n".join(
            f"[{s.citation}] Similarity={s.score:.3f}\n{s.text}" for s in sources
        )
        client = genai.Client(api_key=key)
        prompt = (
            "You answer questions using only the supplied job-posting records. "
            "Cite factual claims with the exact labels [P1], [P2], etc. "
            "If evidence is insufficient, say so. Never invent a posting, company, "
            "skill, location, date, or count. Top-k retrieved records are examples, "
            "not a reliable basis for a full-dataset total.\n\n"
            f"Question: {question}\n\nRetrieved evidence:\n{context}\n\n"
            "Answer concisely, with inline posting citations."
        )
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config={"temperature": 0.1}
        )
        answer = response.text or "No answer was generated."
        return {
            "answer": answer,
            "sources": [{
                "citation": s.citation, "similarity": round(s.score, 4),
                "title": s.title, "company": s.company, "location": s.location,
                "country": s.country, "level": s.level, "job_type": s.job_type,
                "skills": s.skills, "url": s.url
            } for s in sources]
        }
