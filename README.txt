# ML Breast Cancer Project using Random Forest Feature Selection

## Project Structure
```
ML_BreastCancer_Project/
├── dataset/
│   └── wdbc.data           # Breast Cancer Wisconsin dataset
├── code/
│   └── rf_feature_selection.py  # RF model, feature selection, plots
├── results/
│   ├── rf_confusion_matrix.png
│   └── rf_feature_importance.png
├── report/
│   └── Case_Study_BreastCancer.pdf
└── README.txt
```

## Setup
1. Download dataset: `wget https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data -P dataset/`
2. Install dependencies: `pip install pandas scikit-learn matplotlib seaborn`
3. Run: `python code/rf_feature_selection.py`

## Usage
The script loads `wdbc.data`, preprocesses, trains Random Forest, performs feature selection, generates plots in `results/`.

## Results
- Feature importance plot
- Confusion matrix

