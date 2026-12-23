# Student Performance — ML Beginner Project

Clean, explore and prepare a Student Performance dataset, step by step.

**Goal:** Take a messy raw file (`students_raw.csv`, 206 rows × 9 columns) and turn it into a clean, well-understood, ML-ready dataset, while discovering what influences a student's final exam score.

**Topics practised:** Python (Pandas, NumPy, Matplotlib), Data Preprocessing, EDA and Feature Engineering.

## Project Steps

| Step | What was done | Topic |
|---|---|---|
| 1 | Load and inspect the raw data | Python for ML (Pandas) |
| 2 | Remove duplicates, fix inconsistent text | Data Preprocessing: cleaning |
| 3 | Fill missing values (median / mode) | Data Preprocessing: missing values |
| 4 | Detect and cap outliers (IQR rule) | Data Preprocessing: outliers |
| 5 | Explore with statistics and charts | EDA |
| 6 | Create, encode, scale and select features | Feature Engineering |

## Key Findings

- 6 duplicate rows removed → **200 students**
- Missing values filled → **0 missing**
- 7 study-hour outliers capped (including impossible 40/35/60-hour entries)
- **Study hours** correlate most with the final score (~0.58), then previous score (~0.45) and attendance (~0.28)
- Students with internet at home average ~73.4 marks vs ~69.7 without
- The engineered **engagement** feature (study_hours × attendance_pct / 100) is the strongest predictor (~0.64)
- Final dataset: **`students_ready.csv` — 200 rows × 9 columns**, scaled and encoded, ready for modelling

## Files

- `Student_Performance_ML_Beginner.ipynb` — Jupyter notebook with all steps, outputs and charts
- `main.py` — same project as a Python script (run in VS Code)
- `students_raw.csv` — raw input dataset
- `students_ready.csv` — cleaned, ML-ready output dataset
- `output.txt` — console output of running `main.py`

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

Or open `Student_Performance_ML_Beginner.ipynb` in Jupyter Notebook / VS Code and run all cells.

## Author

Sri Aswin

## Output

Running `python main.py` prints every step's result (raw shape, missing values,
duplicates removed, outlier limits, correlations, final dataset shape) and saves
charts (box plot, histograms, correlation heat-map, scatter plot, feature
correlation). The full console output is saved in `output.txt`, and all charts
with outputs are also visible inside the notebook
`Student_Performance_ML_Beginner.ipynb`.
