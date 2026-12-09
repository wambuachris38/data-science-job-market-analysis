# Data Science Job Market Analysis

## Project Overview

This project explores data science job postings to identify employment trends, in-demand technical skills, popular job titles, hiring companies, geographical distribution, experience levels and work arrangements.

The project uses Python and data analysis techniques to transform raw job-posting data into meaningful insights about the data science employment market.

## Project Objectives

- Identify the most frequently advertised data science job titles.
- Determine the most active hiring companies.
- Explore geographical distribution of job opportunities.
- Analyse job experience levels and work arrangements.
- Identify the most demanded technical and professional skills.
- Assess dataset quality and perform data cleaning.

## Dataset

**Source:** [Kaggle – Data Science Job Postings and Skills](https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills)

The merged dataset contains:
- 12,217 job postings.
- 17 columns.
- Data covering 12–17 January 2024.
- Job titles, companies, locations, job levels, job types, skills and job summaries.

## Tools and Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- GitHub

## Methodology

1. Dataset acquisition and extraction.
2. Data loading and merging using Pandas.
3. Data quality assessment.
4. Data cleaning and preprocessing.
5. Exploratory Data Analysis (EDA).
6. Data visualization.
7. Interpretation and documentation of findings.

## Key Findings

### Most Advertised Job Titles
Senior Data Engineer ranked first with 285 postings, followed by Senior Data Analyst with 163 postings.

### Leading Hiring Companies
Jobs for Humanity recorded the highest number of listings, with 732 postings.

### Job Locations
New York led with 280 postings, followed by Chicago and London, each with 232 postings.

### Experience Levels
Mid-senior positions accounted for 10,919 postings, while associate positions accounted for 1,298.

### Work Arrangements
Onsite jobs dominated with 12,188 postings. Remote and hybrid opportunities were considerably fewer.

### Most Demanded Skills

| Skill | Frequency |
|---|---:|
| Python | 4,801 |
| SQL | 4,606 |
| Communication | 2,498 |
| Data Analysis | 2,181 |
| Machine Learning | 1,966 |
| AWS | 1,740 |
| Tableau | 1,685 |

## Data Quality Assessment

- Total records: 12,217
- Total columns: 17
- Missing values identified: 1
- Duplicate records: 0
- Missing job location handled using "Unknown".
- Date columns converted into datetime formats.

## Project Structure

```text
data-science-job-market-analysis/
│
├── README.md
├── week1_data_foundation (1).ipynb
├── working_note.md
└── charts/
```

## Limitations

The dataset covers a short period, 12–17 January 2024. Therefore, the findings represent the available dataset rather than the entire global data science job market.

## Conclusion

The analysis highlights the importance of Python, SQL, data analysis, machine learning and communication skills in data-related employment. It also reveals a strong representation of mid-senior and onsite positions within the dataset.

## Author

**Christopher Wambua**

GitHub: [@wambuachris38](https://github.com/wambuachris38)

Project: Data Science Job Market Analysis
