# Crime Hotspot Identification in Indian Cities

This project groups crime incidents by city, time of day, and crime type using K-Means. The clusters and charts are a classroom example for studying patrol planning.

## Team

| Member | Roll number | Work |
| --- | --- | --- |
| Krishna Bhedage | AD3119 | Data import and cleaning |
| Vishwajeet Baing | AD3110 | EDA |
| Abhishek Dawalbaje | AD3139 | Clustering |
| Himanshu Badole | AD3108 | PCA and patrol allocation |
| Dhruv Gosavi | AD3162 | Runner and Streamlit app |

## Files

- `train_all.py` runs the training steps.
- `app.py` contains the Streamlit dashboard.
- `src/` contains cleaning, EDA, clustering, and PCA modules.
- `notebooks/exploration.ipynb` shows the project steps.
- `data/crime_dataset_india.csv` is the input dataset (40,160 records, 14 columns).
- `data/`, `models/`, and `outputs/plots/` contain project inputs and regenerated results.

The training pipeline reads `data/crime_dataset_india.csv`, cleans the occurrence date/time fields, and regenerates the cleaned data, EDA plots, clustering model, PCA model, and cluster profiles. The dashboard map includes coordinates for each city in this dataset.

## Run

```bash
.venv/bin/python train_all.py
.venv/bin/streamlit run app.py
```
