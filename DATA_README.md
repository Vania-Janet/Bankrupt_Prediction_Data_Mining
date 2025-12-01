# 📊 Dataset Information

## FDIC_data.csv (Not included in repository)

**Size:** 136 MB  
**Reason for exclusion:** Exceeds GitHub's 100MB file size limit

### 🔗 How to Obtain the Dataset

The dataset is available through two methods:

#### Option 1: HuggingFace Hub (Recommended)
```bash
# Install huggingface-hub
pip install huggingface-hub

# Download the dataset
from huggingface_hub import hf_hub_download

file_path = hf_hub_download(
    repo_id="vania-janet/FDIC-data",
    filename="FDIC_data.csv",
    repo_type="dataset"
)
```

#### Option 2: Build from Source
Run the data collection notebook to generate the dataset yourself:
```bash
jupyter notebook building_datasets.ipynb
```

This will:
- Query FDIC API (2001-2025)
- Extract 600,000+ quarterly bank observations
- Calculate financial ratios
- Generate `FDIC_data.csv` in the project root

### 📋 Dataset Structure

**Rows:** ~600,000  
**Columns:** 23

| Column | Type | Description |
|--------|------|-------------|
| `IDRSSD` | int | Unique bank identifier |
| `date` | datetime | Quarterly reporting date |
| `CERT` | int | FDIC certificate number |
| `ASSET` | float | Total assets |
| `log_TA` | float | Log of total assets |
| `NI_to_TA` | float | Net income to total assets |
| `Equity_to_TA` | float | Equity to total assets |
| `NPL_to_TL` | float | Non-performing loans to total loans |
| `REO_to_TA` | float | Real estate owned to total assets |
| `ALLL_to_TL` | float | Allowance for loan losses to total loans |
| `core_deposits_to_TA` | float | Core deposits to total assets |
| `brokered_deposits_to_TA` | float | Brokered deposits to total assets |
| `liquid_assets_to_TA` | float | Liquid assets to total assets |
| `loss_provision_to_TL` | float | Loss provision to total loans |
| `ROA` | float | Return on assets |
| `ROE` | float | Return on equity |
| `NIM` | float | Net interest margin |
| `assets_growth` | float | Quarter-over-quarter asset growth |
| `Failure` | int | Binary label (1=failed, 0=healthy) |

### ⚠️ Important Notes

- Place `FDIC_data.csv` in the project root directory after downloading
- The notebook `ML Modelling - con balanced.ipynb` expects the file at `./FDIC_data.csv`
- Do not commit this file to Git (it's in `.gitignore`)

### 📊 Quick Stats

- **Total observations:** 600,000+
- **Unique banks:** 18,000+
- **Time period:** 2001-Q1 to 2025-Q2
- **Failure rate:** 0.45% (severe class imbalance)
- **Missing values:** <2% (handled during preprocessing)
