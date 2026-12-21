# Data Science Job Market Analysis

## Project Links

- **Project portfolio:** https://wambuachris38.github.io/data-science-job-market-analysis/
- **Interactive dashboard:** https://data-science-job-market-analysis-dcd6fgvplsqrpsgwx8uwdy.streamlit.app/
- **Live RAG assistant:** https://data-science-job-market-analysis-rag.streamlit.app/
- **Source code and notebooks:** https://github.com/wambuachris38/data-science-job-market-analysis

## Project Overview

This project explores the data science job market using job posting data to identify in-demand technical skills and understand employment trends.

The analysis uses Python and data analysis libraries to extract insights that can help job seekers, students and aspiring data professionals understand employer skill requirements.

## Problem Statement

The data science industry is evolving rapidly, making it difficult for aspiring professionals to identify which technical skills employers demand most.

This project analyses job market data to highlight important skills and provide evidence-based insights into employment trends.

## Dataset

The project uses three datasets:

- `job_postings.csv` – Job posting information.
- `job_skills.csv` – Skills associated with job advertisements.

The project uses the job postings and skills datasets. A separate `job_summary.csv` was not available during the project and was not used in the analysis.

**Dataset source:** [Insert the original Kaggle dataset URL]

**Dataset licence:** [Insert the verified licence and attribution requirements before publishing.]

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- Streamlit

## Methodology

1. Dataset collection and extraction.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Identification of the most demanded skills.
5. Visualization of job market trends.
6. Interpretation of findings.

## Key Findings

The initial analysis identified the following highly demanded skills:

| Skill | Job postings mentioning skill |
|---|---:|
| Python | 4,801 |
| SQL | 4,606 |
| Communication | 2,498 |
| Data Analysis | 2,181 |
| Machine Learning | 1,966 |
| AWS | 1,740 |

The merged dataset contained 12,217 records.

These figures are from the initial analysis and should be reproduced against the final dataset before publication.

## Evaluation

The analysis examines dataset completeness, duplicate records, skill frequencies and consistency of the extracted results.

Initial checks identified:
- 12,217 merged records.
- One missing job location.
- Zero duplicate records.
- Job posting dates ranging from 12 January 2024 to 17 January 2024.

The project also includes a job-level classification experiment. A LinearSVC model achieved 0.8482 accuracy, 0.7406 balanced accuracy and 0.6851 macro F1 on the evaluated split. The dataset is imbalanced, so accuracy alone is not sufficient to judge performance.

## Limitations

- The dataset represents a limited collection of job advertisements.
- Findings may not represent the entire global employment market.
- Job advertisements may contain incomplete information.
- Skill frequency does not necessarily indicate salary or hiring probability.
- The analysis reflects the period covered by the dataset.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/wambuachris38/data-science-job-market-analysis.git
```

Enter the project folder:

```bash
cd data-science-job-market-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook
```

## Live Dashboard


Explore the deployed interactive dashboard:

[Launch Data Science Job Market Analysis](https://data-science-job-market-analysis-dcd6fgvplsqrpsgwx8uwdy.streamlit.app/).

## Author

**Christopher Wambua Muendo**

Aspiring Data Analyst | Educator-in-Training | Technology Enthusiast

[GitHub Profile](https://github.com/wambuachris38)

[LinkedIn Profile](https://www.linkedin.com/in/topher-twenty-0a042b437/)

---

This project was developed as part of my data science learning journey.

