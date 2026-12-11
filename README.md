
# SteamScope

An end-to-end machine learning and game discovery platform
that analyzes the Steam video game market, estimates game
popularity, and identifies potentially underrated games.

Built with Python, scikit-learn, Streamlit, and Plotly.

## Overview

SteamScope analyzes 81,715 Steam game entries to investigate
the relationships between pricing, genres, player reviews,
and game popularity.

The project combines exploratory data analysis, statistical
hypothesis testing, regression modeling, and a custom
recommendation algorithm within an interactive web application.

## Application Preview

### Market Analytics

![Market Analytics](screenshots/market_analytics.png?v=2)

### Popularity Estimator

![Popularity Estimator](screenshots/popularity_estimator.png?v=2)

### Hidden Gems Discovery

![Hidden Gems](screenshots/hidden_gems.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

## Features

### Market Analytics
- Interactive pricing and ownership distributions
- Genre-based market comparisons
- Review score and popularity analysis
- Dynamic genre filtering

### Popularity Estimator
- Random Forest regression models
- Basic and engagement-enhanced feature configurations
- Interactive ownership estimation
- Custom game characteristics as model inputs

### Hidden Gems Discovery
- Out-of-sample popularity estimation
- Bayesian-inspired review score adjustment
- Custom ranking algorithm combining quality,
  popularity gap, and obscurity
- 4,912 potential hidden gem candidates
- Interactive filtering, game search, and Steam store links

### Model Performance
- Regression model comparisons
- Feature importance analysis
- Five-fold cross-validation
- Evaluation metrics and model limitations

## Results

Six regression configurations were evaluated using an
80/20 train-test split.

| Model | Test R² | RMSE |
|---|---:|---:|
| Dummy Baseline | ~0.0000 | 1.2354 |
| Simple Linear Regression | 0.5424 | 0.8357 |
| Linear Regression - Basic | 0.1789 | 1.1194 |
| Linear Regression - Enhanced | 0.6188 | 0.7627 |
| Random Forest - Basic | 0.3118 | 1.0248 |
| Random Forest - Enhanced | **0.7458** | **0.6228** |

Regression metrics are calculated on log-transformed
estimated ownership.

### Best Model Evaluation

- Test R²: 0.7458
- Five-fold cross-validation R²: 0.7415 ± 0.0077
- Median absolute ownership error: 3,334
- Predictions within a factor of two: 80.93%
- RMSE reduction against baseline: 49.6%

Adding player engagement features improved Random Forest
R² from 0.3118 to 0.7458, demonstrating the predictive
importance of review volume and concurrent player counts.

## Hidden Gems Algorithm

The recommendation engine identifies highly rated games
whose recorded ownership is lower than expected based on
their characteristics.

The algorithm consists of:

1. Generate out-of-sample ownership predictions using
   five-fold cross-validation.
2. Calculate the gap between expected and recorded ownership.
3. Adjust review scores to account for review count.
4. Screen potentially unreliable ownership estimates.
5. Rank candidates using a weighted percentile score.

### Scoring Function

Hidden Gem Score = 100 × (0.5Q + 0.3G + 0.2O)

Where:

- Q: Adjusted review quality percentile
- G: Popularity gap percentile
- O: Obscurity percentile

The second iteration of the algorithm introduced additional
data reliability checks and obscurity constraints, reducing
the candidate pool from 8,115 to 4,912 games.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Machine Learning | scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Development | Jupyter, VS Code, Git |

## Project Structure

```text
SteamScope/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── model_games.csv
│   ├── hidden_gems_v2.csv
│   └── model_results.csv
├── models/
│   ├── basic_rf.joblib
│   └── enhanced_rf.joblib
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_visualization.ipynb
│   ├── 03_regression_modeling.ipynb
│   └── 04_hidden_gems.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Installation

Python 3.13.5 was used during development.

### 1. Clone the repository

```bash
git clone https://github.com/williamliu-ml/SteamScope.git
cd SteamScope
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.


## Dataset

SteamScope uses the Steam Games Dataset published by
FronkonGames on Hugging Face.

- Source: https://huggingface.co/datasets/FronkonGames/steam-games-dataset
- Publisher: FronkonGames
- License: MIT
- DOI: 10.57967/hf/0511
- Original dataset: 154,221 records
- Cleaned dataset: 145,781 records
- Final application dataset: 81,715 records

The dataset was cleaned, filtered, and transformed for
statistical analysis, machine learning, and game discovery.

The original dataset is excluded from version control
due to its file size. Processed datasets are included
to support application deployment.

To reproduce the analysis, download games.csv from the
original dataset repository, place it in the location
specified by the data exploration notebook, and execute
the notebooks sequentially.

## Limitations

- Ownership labels are estimated range midpoints rather
  than exact player counts.
- The models estimate existing popularity rather than
  forecasting future commercial success.
- Extremely popular games can produce large prediction errors.
- Related game editions may affect validation performance.
- Hidden Gem Scores are heuristic rankings rather than
  validated measures of game quality.
- Prices and review statistics reflect the dataset snapshot,
  not live Steam data.

## Future Improvements

- Automated Steam data updates
- Genre-specific recommendation models
- Personalized game recommendations
- Improved ownership data validation
- Group-based validation for related game editions

## Author

William Liu

M.S. Electrical and Computer Engineering,
University of California San Diego

## Acknowledgments

- FronkonGames for collecting and publishing the dataset.
- Valve and Steam for the underlying game metadata.
- Game artwork belongs to its respective rights holders.

SteamScope is an independent educational project and
is not affiliated with Valve or Steam.