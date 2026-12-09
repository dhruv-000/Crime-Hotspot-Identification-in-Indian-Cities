# Crime Hotspot Identification in Indian Cities

## Problem statement

This mini-project groups reported crime incidents by city, time of day, and crime type. The clusters and simple risk profiles can help a student demonstrate how data analysis might support patrol planning. The included dataset is synthetic and should not be treated as real crime statistics.

## Team

| Member | Module | Roll number |
| --- | --- | --- |
| Krishna Bhedage | Data cleaning | AD3119 |
| Vishwajeet Baing | EDA | AD3110 |
| Abhishek Dawalbaje | Clustering | AD3139 |
| Himanshu Badole | PCA and patrol allocation | AD3108 |
| Dhruv Gosavi | Runner and app | AD3162 |

## Project structure

```text
app.py
train_all.py
src/                 cleaning, EDA, clustering, PCA, sample generator
data/                raw and generated CSV files
models/              saved sklearn and PCA models, cluster profiles
outputs/plots/        EDA, elbow, silhouette, and PCA figures
notebooks/exploration.ipynb
```

## Run it

Install the packages and train the pipeline. If `data/indian_crimes.csv` is missing, the runner creates a 3,000-row sample file.

```bash
pip install -r requirements.txt
python train_all.py
streamlit run app.py
```

Replace the sample input with the Kaggle CSV using the same column names to explore a real dataset. The priority labels and van counts are a classroom example, not operational police recommendations.
## Notebook walkthrough

Open [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb) for an easy-to-follow explanation of the dataset, data quality checks, cleaning, exploratory plots, K-Means clustering, PCA visualization, and cluster summaries. Run the cells from top to bottom from the project folder (or open the notebook in Jupyter). The notebook uses the same functions as `train_all.py`.

The included 3,000-row dataset is synthetic sample data. Its clusters and classroom patrol priority labels are for demonstrating the workflow only; they are not official crime statistics or real operational recommendations.
