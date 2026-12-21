"""Run the 15-question RAG evaluation and save answers/citation checks."""
import csv
import re
from pathlib import Path
from rag_assistant import JobMarketRAG

QUESTIONS = Path("evaluation/test_questions.csv")
OUTPUT = Path("evaluation/rag_test_results.csv")

def main():
    rag = JobMarketRAG()
    with QUESTIONS.open(newline="", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))

    rows = []
    for number, test in enumerate(tests, start=1):
        question = test["question"]
        print(f"[{number}/{len(tests)}] {question}")
        try:
            result = rag.answer(question, top_k=5)
            answer = result["answer"]
            sources = result["sources"]
            citation_labels = {s["citation"] for s in sources}
            used_labels = set(re.findall(r"\[(P\d+)\]", answer))
            valid_citations = bool(used_labels) and used_labels.issubset(citation_labels)
            rows.append({
                "question": question,
                "answer": answer,
                "source_postings": " | ".join(
                    f"{s['citation']}: {s['title']} — {s['company']} ({s['url']})"
                    for s in sources
                ),
                "citation_check": "PASS" if valid_citations else "REVIEW",
                "failure_notes": "",
                "fix_applied": "",
                "reviewer_verdict": "Pending manual review",
            })
        except Exception as exc:
            rows.append({
                "question": question, "answer": f"ERROR: {exc}",
                "source_postings": "", "citation_check": "ERROR",
                "failure_notes": "Execution error; investigate before interpreting.",
                "fix_applied": "", "reviewer_verdict": "Failed",
            })

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} evaluation records to {OUTPUT}")
    print("Manually review relevance, factual correctness, and at least one failure before reporting results.")

if __name__ == "__main__":
    main()
