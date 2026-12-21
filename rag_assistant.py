"""Cited RAG assistant for the Data Science Job Market Analysis project."""
import os
from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd
from openai import OpenAI
from sentence_transformers import SentenceTransformer

POSTINGS_FILE = os.getenv("JOB_POSTINGS_FILE", "job_postings (1).csv")
SKILLS_FILE = os.getenv("JOB_SKILLS_FILE", "job_skills (1).csv")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHAT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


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

    def answer(self, question, top_k=5, api_key=None):
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Set GROQ_API_KEY in your environment or Streamlit secrets.")
        sources = self.retrieve(question, top_k)
        if not sources:
            return {"answer": "No relevant postings were retrieved.", "sources": []}

        context = "\n\n".join(
            f"[{s.citation}] Similarity={s.score:.3f}\n{s.text}" for s in sources
        )
        client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": (
                    "You answer questions using only the supplied job-posting records. "
                    "Cite factual claims with the exact labels [P1], [P2], etc. "
                    "If evidence is insufficient, say so. Never invent a posting, company, "
                    "skill, location, date, or count. Top-k retrieved records are examples, "
                    "not a reliable basis for a full-dataset total."
                )},
                {"role": "user", "content": (
                    f"Question: {question}\n\nRetrieved evidence:\n{context}\n\n"
                    "Answer concisely, with inline posting citations."
                )}
            ]
        )
        answer = response.choices[0].message.content or "No answer was generated."
        return {
            "answer": answer,
            "sources": [{
                "citation": s.citation, "similarity": round(s.score, 4),
                "title": s.title, "company": s.company, "location": s.location,
                "country": s.country, "level": s.level, "job_type": s.job_type,
                "skills": s.skills, "url": s.url
            } for s in sources]
        }
