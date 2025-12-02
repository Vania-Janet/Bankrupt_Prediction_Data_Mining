# Bank Bankruptcy Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Latest-orange.svg)](https://scikit-learn.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Latest-yellow.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

Advanced machine learning system for predicting bank failures using FDIC (Federal Deposit Insurance Corporation) data. This project implements a robust ensemble learning approach combining Logistic Regression, HistGradientBoosting, and CatBoost to achieve **97.89% ROC-AUC** with strong recall on the minority class (bank failures).

### Key Features

- **Anti-Leakage Architecture**: Bank ID-based data splitting prevents temporal data leakage
- **Sliding Window Feature Engineering**: Captures quarterly trends across 4-period windows
- **Ensemble Learning**: Voting Classifier with optimized soft voting
- **Class Imbalance Handling**: Sophisticated techniques for rare event prediction (0.45% failure rate)
- **Business-Focused Metrics**: F2-Score optimization prioritizing recall over precision

---

## Project Structure

```
Bankrupt_Prediction_Data_Mining/
│
├── README.md                              # Project documentation
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── .env.example                           # Environment variables template
├── .gitignore                             # Git ignore rules
│
├── pipeline_notebooks/                    # Main analysis pipeline
│   ├── 01-building_dataset.ipynb          # Data collection from FDIC API
│   ├── 02-bank_bankruptcy_EDA.ipynb       # Exploratory Data Analysis
│   ├── 03-ML_modelling.ipynb              # Model training & evaluation
│   ├── 04-explainability.ipynb            # SHAP/LIME explanations
│   ├── 05-svb_validation.ipynb            # Silicon Valley Bank case study
│   │
│   ├── data/                              # Datasets (not in git)
│   │   ├── FDIC_data.csv                  # Main dataset (~136MB)
│   │   ├── bank_names.csv                 # Bank ID to name mapping
│   │   └── svb_historical_data.csv        # SVB validation data
│   │
│   └── models/                            # Trained models (not in git)
│       ├── voting_clf.pkl                 # Ensemble classifier
│       ├── X_train.pkl                    # Training features
│       └── y_train.pkl                    # Training labels
│
└── scripts/                               # Utility scripts
    ├── hugging_face_upload.py             # Upload dataset to HF Hub
    ├── fetch_bank_names.py                # Download bank names from FDIC
    └── download_svb_data.py               # Download SVB historical data
```

---

## System Components

### 1. **Data Collection** (`01-building_dataset.ipynb`)

**Purpose**: Automated extraction and preprocessing of FDIC banking data.

**Key Functions**:
- **API Integration**: Connects to FDIC banks.data.fdic.gov API
- **Date Range**: 2001-01-01 to 2025-06-27
- **Data Points**: ~600,000+ quarterly bank observations
- **Features**: 20+ financial ratios and metrics

**Output**: `FDIC_data.csv` containing:
- Bank identifiers (IDRSSD)
- Quarterly timestamps
- Financial health indicators
- Failure labels

---

### 2. **Exploratory Analysis** (`02-bank_bankruptcy_EDA.ipynb`)

**Purpose**: Deep dive into data characteristics and patterns.

**Analyses Performed**:
1. **Distribution Analysis**
   - Class imbalance assessment (99.55% healthy vs 0.45% failed)
   - Feature distributions and outliers
   - Temporal patterns in failure rates

2. **Correlation Studies**
   - Identified multicollinearity (removed `ALLL_to_TL`)
   - Feature-target relationships
   - Heatmap visualization

3. **Statistical Profiling**
   - Missing value analysis
   - Data quality checks
   - Summary statistics

**Key Findings**:
- Severe class imbalance requires specialized handling
- Strong correlation between loan quality metrics and failures
- Temporal clustering of failures (2008-2010 financial crisis)

---

### 3. **Machine Learning Pipeline** (`03-ML_modelling.ipynb`)

**Purpose**: Complete ML workflow from feature engineering to ensemble deployment.

#### Data Preparation

**Sliding Window Transformation** (`create_data_batched`):
```
Quarter:    [t-3]  [t-2]  [t-1]  [t]
Features:   60 vars → 240 vars (4 periods × 60 features)
Label:      1 if ANY quarter shows failure, else 0
```

**Anti-Leakage Split**:
- Train/Val/Test split by unique bank IDs (IDRSSD)
- Ensures temporal integrity
- Prevents lookahead bias

**Batched Processing**:
- Processes 500 banks per batch
- Vectorized operations for efficiency
- Handles 600k+ records without memory overflow

#### Models Implemented

| Model | Type | Key Parameters | ROC-AUC | F2-Score @ 0.9 |
|-------|------|----------------|---------|----------------|
| **Logistic Regression** | Linear Baseline | `C=0.01`, `class_weight='balanced'` | 0.968 | 0.426 |
| **Random Forest** | Tree Ensemble | `n_estimators=300`, `max_depth=20` | 0.968 | 0.419 |
| **HistGradientBoosting** | Gradient Boosting | `learning_rate=0.1`, `max_iter=200` | 0.971 | 0.439 |
| **CatBoost** | Gradient Boosting | `iterations=300`, `auto_class_weights` | 0.971 | 0.428 |
| **Voting Classifier** | Ensemble | LR+HGB+CAT, weights=[1,2,2] | **0.979** | **0.443** |

#### Ensemble Architecture

**Design Decision**: Mixed Scaling Strategy
- **Problem**: LR requires scaled features, tree models don't
- **Solution**: `Pipeline(StandardScaler → LogisticRegression)`
- **Benefit**: Each model receives optimal input format

```python
from sklearn.pipeline import make_pipeline

lr_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=0.01, class_weight='balanced')
)

voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr_pipeline),      # Scales internally
        ('hgb', hgb_final),       # Uses raw data
        ('catboost', catboost_final)  # Uses raw data
    ],
    voting='soft',
    weights=[1, 2, 2]  # Higher weight to gradient boosting
)
```

#### Threshold Optimization

**Strategy**: F2-Score Maximization (β=2)
- **Why F2?**: Weights recall 4× more than precision
- **Business Logic**: Missing a failure costs $500M, false alarm costs $1M
- **Optimal Threshold**: 0.9 (vs default 0.5)

**Results @ Threshold 0.9**:
- **Recall**: 54.0% (154/285 failures detected)
- **Precision**: 25.7% (446 false positives)
- **ROI**: 17,165% ($76.55B net benefit)

---

### 4. **Explainability** (`04-explainability.ipynb`)

**Purpose**: Interpret model predictions using modern XAI techniques.

**Methods Implemented**:
- **SHAP**: Global and local feature importance
- **LIME**: Instance-level explanations
- **LLM Integration**: Natural language explanations (requires OpenAI API key)

---

### 5. **Real-World Validation** (`05-svb_validation.ipynb`)

**Purpose**: Validate model on Silicon Valley Bank (failed March 2023).

**Key Results**:
- First HIGH alert: September 2021 (80.5% probability)
- **18 months before actual failure**
- Model was trained WITHOUT SVB data (true out-of-sample test)

---

### 6. **Dataset Publication** (`scripts/hugging_face_upload.py`)

**Purpose**: Share processed dataset with research community.

**Functionality**:
- Uploads to HuggingFace Hub: `vania-janet/FDIC-data`
- Provides reproducible research foundation
- Enables external validation

---

## Performance Summary

### Final Model Metrics (Voting Classifier)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **ROC-AUC** | 0.9789 | Excellent discrimination between classes |
| **PR-AUC** | 0.3006 | Strong performance on minority class |
| **Recall @ 0.9** | 54.0% | Detects over half of actual failures |
| **Precision @ 0.9** | 25.7% | 1 in 4 alerts is a real failure |
| **F2-Score** | 0.443 | Best balance for high-cost rare events |

### Business Impact

```
Assumptions:
- Cost of missed failure: $500,000,000
- Cost of false alarm: $1,000,000

Results (on 63,281 test observations):
Failures Detected: 154/285 (54.0%)
False Positives: 446
Failures Missed: 131

Benefit:  154 × $500M = $77.0B
Cost:     446 × $1M   = $0.45B
─────────────────────────────────
Net Value:              $76.55B
ROI:                    17,165%
```

---

## Getting Started

### Prerequisites

```bash
python >= 3.8
pandas >= 1.3.0
numpy >= 1.21.0
scikit-learn >= 1.0.0
catboost >= 1.0.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
huggingface-hub >= 0.10.0
```

### Installation

```bash
# Clone repository
git clone https://github.com/Vania-Janet/Bankrupt_Prediction_Data_Mining.git
cd Bankrupt_Prediction_Data_Mining

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Obtaining the Dataset

**Important**: `FDIC_data.csv` (136MB) is not included in this repository due to GitHub's file size limits.

#### Option 1: Download from HuggingFace Hub (Recommended)

```python
from huggingface_hub import hf_hub_download

file_path = hf_hub_download(
    repo_id="vania-janet/FDIC-data",
    filename="FDIC_data.csv",
    repo_type="dataset",
    local_dir="."
)
```

#### Option 2: Build from Source

```bash
jupyter notebook building_datasets.ipynb
# Follow the notebook instructions to query FDIC API
```

See [DATA_README.md](DATA_README.md) for detailed dataset information.

### Usage

#### 1. Run Full Pipeline

```bash
# Open main notebook
jupyter notebook "ML Modelling - con balanced.ipynb"

# Execute all cells sequentially
# Training time: ~15-30 minutes (CPU)
```

#### 2. Quick Prediction

```python
import pandas as pd
import joblib

# Load trained model
voting_clf = joblib.load('models/voting_classifier.pkl')

# Prepare your data (240 features from 4-quarter window)
new_data = pd.read_csv('new_bank_data.csv')

# Predict
proba = voting_clf.predict_proba(new_data)[:, 1]
high_risk = new_data[proba > 0.9]  # Threshold = 0.9

print(f"High-risk banks identified: {len(high_risk)}")
```

#### 3. Explore Data

```bash
# Open EDA notebook
jupyter notebook "bank_bankruptcy_EDA.ipynb"

# View correlation matrices, distributions, etc.
```

---

## Technical Highlights

### Anti-Leakage Design

**Problem**: Traditional random splits can leak future information.

**Solution**:
```python
# Split by bank ID, not by rows
unique_ids = df['IDRSSD'].unique()
train_ids, test_ids = train_test_split(unique_ids, test_size=0.2)

train = df[df['IDRSSD'].isin(train_ids)]
test = df[df['IDRSSD'].isin(test_ids)]
```

**Benefit**: Simulates real-world deployment where model sees new banks.

### Memory-Efficient Batching

**Challenge**: 600k rows × 4 quarters × 60 features = 144M data points

**Approach**:
```python
def create_data_batched(df, batch_size=500):
    for batch_ids in chunks(unique_ids, batch_size):
        batch_df = df[df['IDRSSD'].isin(batch_ids)]
        yield process_batch(batch_df)  # Lazy evaluation
```

**Result**: Peak RAM < 4GB (vs 16GB+ without batching)

### Class Weight Calibration

**Imbalance**: 285 failures / 63,281 total = 0.45%

**Strategy**:
- `class_weight='balanced'` for LR
- `auto_class_weights` for CatBoost
- Cost-sensitive threshold tuning (0.9)

---

## Model Comparison

### ROC Curves

```
           LR    RF    HGB   CAT   VOTE
ROC-AUC  0.968 0.968 0.971 0.971  0.979
PR-AUC   0.254 0.248 0.294 0.315  0.301
```

### Recall-Precision Trade-off

| Threshold | Recall | Precision | F2-Score |
|-----------|--------|-----------|----------|
| 0.5 | 86.7% | 11.9% | 0.384 |
| 0.7 | 75.4% | 16.7% | 0.443 |
| 0.8 | 65.6% | 19.6% | 0.446 |
| **0.9** | **54.0%** | **25.7%** | **0.443** | |

**Winner**: Threshold 0.9 - Best F2-Score with acceptable recall.

---

## Future Enhancements

- [ ] **Deep Learning**: LSTM for sequential modeling of quarterly data
- [ ] **Explainability**: SHAP values for regulatory compliance
- [ ] **Real-Time API**: Flask/FastAPI deployment for live predictions
- [ ] **Feature Selection**: Recursive Feature Elimination to reduce dimensionality
- [ ] **Hyperparameter Tuning**: Bayesian optimization for ensemble weights
- [ ] **External Data**: Incorporate macroeconomic indicators (GDP, interest rates)

---

## References

- **FDIC Data**: [banks.data.fdic.gov](https://banks.data.fdic.gov)
- **Dataset**: [HuggingFace Hub - vania-janet/FDIC-data](https://huggingface.co/datasets/vania-janet/FDIC-data)
- **Research**: Based on methodologies from banking risk management literature

---

## Contributors

- **Vania Janet** - *Lead Developer & Data Scientist*
  - GitHub: [@Vania-Janet](https://github.com/Vania-Janet)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Federal Deposit Insurance Corporation (FDIC) for public data access
- Scikit-learn and CatBoost communities for excellent documentation
- Academic research on bank failure prediction methodologies

---

## Contact

For questions, suggestions, or collaboration opportunities:

- **Email**: [your-email@example.com](mailto:your-email@example.com)
- **LinkedIn**: [Your LinkedIn Profile](https://linkedin.com/in/yourprofile)
- **Issues**: [GitHub Issues](https://github.com/Vania-Janet/Bankrupt_Prediction_Data_Mining/issues)

---

<div align="center">

**If this project helped you, please star the repository!**

Made with love by Vania Janet, Imanol Mendoza y Mauricio Acosta

</div>
