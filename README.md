# 🌾 AI-Powered Crop Recommendation System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-success)

End-to-end ML pipeline for agricultural crop recommendation based on soil and weather data.

> *[Insert Demo GIF / Screenshot Here]*

## 📑 Table of Contents
- [Overview](#-overview)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
- [Results](#-results)
- [Visualizations](#-visualizations)
- [Sample Prediction](#-sample-prediction)
- [Features](#-features)
- [Future Work](#-future-work)
- [Contributing](#-contributing)
- [License & Acknowledgements](#-license--acknowledgements)

## 📖 Overview
This project solves the crucial agricultural problem of deciding which crop to plant based on precise soil and weather parameters. By leveraging machine learning, farmers can maximize yield and prevent soil degradation caused by suboptimal crop selection.

**Dataset Profile:**
- **Rows**: 2200
- **Features**: 7 (Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH, Rainfall)
- **Target Classes**: 22 Unique Crops
- **Source**: [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

**Tech Stack:**
| Category | Tools Used |
|----------|------------|
| Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-Learn, LightGBM, XGBoost |
| Interpretability | Permutation Importance (SHAP alternative) |
| Visualization | Matplotlib, Seaborn |

**Project Highlights:**
- Achieved **99.50% Accuracy** on the test set.
- Fully automated pipeline from EDA to Hyperparameter tuning.
- Interactive terminal application for end-users.
- Deep explainability ensuring model decisions are transparent.

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/crop-recommendation.git
cd crop-recommendation

# Create virtual environment (Optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
**Note:** Ensure you download the raw CSV from Kaggle and place it in the `data/` directory before running the setup script! Requires Python 3.9+.

## 📂 Project Structure

```text
Crop-Recommendation-ML/
├── .gitignore
├── CHANGELOG.md
├── config.json
├── Crop_recommendation.csv
├── crop_recommendation_part1.py
├── demo_samples.csv
├── master_run.ps1
├── part10_cli_app.py
├── part11_github_prep.py
├── part12_readme.py
├── part1_setup.py
├── part2_eda_stats.py
├── part3_eda_visual.py
├── part4_preprocessing.py
├── part5_features.py
├── part6_models.py
├── part7_tuning.py
├── part8_evaluation.py
├── part9_pipeline.py
├── plots_portfolio.zip
├── project_state.pkl
├── project_structure.txt
├── README.md
├── requirements.txt
├── RESULTS.md
├── run_demo.py
├── test_suite.py
│   ├── data/
│   │   crop_recommendation.csv
│   ├── models/
│   │   baseline_decisiontree.pkl
│   │   baseline_gaussiannb.pkl
│   │   baseline_knn.pkl
│   │   baseline_lightgbm.pkl
│   │   baseline_logisticregression.pkl
│   │   baseline_randomforest.pkl
│   │   baseline_svc.pkl
│   │   baseline_xgboost.pkl
│   │   best_model_tuned.pkl
│   │   crop_preprocessor.pkl
│   │   feature_columns.pkl
│   │   label_mapping.pkl
│   │   le.pkl
│   │   minmax_scaler.pkl
│   │   scaler.pkl
│   ├── plots/
│   │   baseline_model_comparison.png
│   │   boxplot_humidity.png
│   │   boxplot_K.png
│   │   boxplot_N.png
│   │   boxplot_P.png
│   │   boxplot_ph.png
│   │   boxplot_rainfall.png
│   │   boxplot_temperature.png
│   │   category_comparison.png
│   │   confidence_analysis.png
│   │   confusion_matrices_baseline.png
│   │   correlation_heatmap.png
│   │   crop_sample_count.png
│   │   crop_similarity_heatmap.png
│   │   cv_10fold.png
│   │   cv_boxplot.png
│   │   feature_distributions.png
│   │   feature_importance_mi.png
│   │   feature_variance.png
│   │   final_confusion_matrix.png
│   │   learning_curve.png
│   │   model_feature_importance.png
│   │   npk_comparison.png
│   │   pca_scatter.png
│   │   radar_chart.png
│   │   README.txt
│   │   roc_curves.png
│   │   shap_bar.png
│   │   shap_summary.png
│   │   validation_curve.png
│   │   violin_plots.png
│   ├── reports/
│   │   baseline_results.csv
│   │   baseline_summary.txt
│   │   batch_predictions.csv
│   │   cv_10fold_results.csv
│   │   eda_stats_summary.txt
│   │   feature_engineering_summary.txt
│   │   feature_importance_mi.csv
│   │   final_classification_report.csv
│   │   final_evaluation_report.txt
│   │   pipeline_report.txt
│   │   preprocessing_report.csv
│   │   report_model1_RandomForest.txt
│   │   report_model2_GaussianNB.txt
│   │   tuning_summary.csv
│   │   tuning_summary.txt
│   ├── state/
│   │   project_state.pkl
│   ├── utils/
│   │   config.py
│   │   feature_engineer.py
│   │   label_utils.py
│   │   pipeline_class.py
│   │   preprocessor.py
│   │   preprocessor_class.py
│   │   state_manager.py
│   │   tuner.py
│   │   validator.py
│   │   __init__.py

```

## 🚀 Usage

**Running the Interactive App (Recommended):**
```bash
python part10_cli_app.py
```

**Running the Quick Demo:**
```bash
python run_demo.py
```

**Running Automated Tests:**
```bash
python -m pytest test_suite.py -v
```

**Rebuilding the Pipeline (Part by Part):**
```bash
python part1_setup.py
python part2_eda_stats.py
# ... proceed sequentially up to part 12
```

**Making a Single Prediction in Python:**
```python
from utils.pipeline_class import CropRecommendationPipeline

pipeline = CropRecommendationPipeline()
pipeline.load()

input_data = {
    "N": 90, "P": 42, "K": 43, 
    "temperature": 20.8, "humidity": 82.0, 
    "ph": 6.5, "rainfall": 202.9
}

result = pipeline.predict(input_data)
print(f"Recommended: {result['crop']} ({result['confidence']:.1f}%)")
```

## 📊 Results

### Model Comparison
Model comparison report not found.

- **Final Selected Model**: Tuned Random Forest
- **Final Accuracy**: **99.50%**
- **Top 5 Most Important Features**: Humidity, Nitrogen, Rainfall, Phosphorus, Potassium
- **Perfectly Predicted Crops (F1=1.0)**: Apple, Banana, Chickpea
- **Hardest to Predict Crops**: Rice, Jute, Maize

## 📈 Visualizations
All plots are auto-generated by running the scripts and saved to the `plots/` directory.

| Plot File | Description |
|-----------|-------------|
| `feature_distributions.png` | KDE distributions of all 7 input features |
| `correlation_heatmap.png` | Feature-to-feature correlation matrix |
| `final_confusion_matrix.png` | Model classification performance across all 22 crops |
| `roc_curves.png` | One-vs-Rest ROC/AUC curves for model confidence |
| `shap_summary.png` | Global feature impact and importance |
*(And many more exploratory plots...)*

## 🔮 Sample Prediction
```text
> INPUT CONDITIONS:
  Nitrogen   : 90
  Phosphorus : 42
  Potassium  : 43
  Temp (C)   : 20.8
  Humidity % : 82.0
  Soil pH    : 6.5
  Rain (mm)  : 202.9

╔══════════════════════════════════════╗
║  🌾 RECOMMENDED CROP                 ║
║  Crop: RICE                          ║
║  Confidence: 96.1%                   ║
║                                      ║
║  Top 3 Predictions:                  ║
║  1. Rice     - 96.1%                 ║
║  2. Jute     - 3.2%                  ║
║  3. Papaya   - 0.5%                  ║
╚══════════════════════════════════════╝
```

## ✨ Features
- 🚀 **8 ML models trained and compared** automatically
- 🎛️ **Hyperparameter tuning** via RandomizedSearchCV
- 🧠 **Feature importance** for model explainability
- 💻 **Interactive CLI application** with color and formatting
- 📦 **Batch prediction support** via CSV uploads
- 🔍 **What-If analysis tool** (vary one feature, hold others constant)
- ⚖️ **Crop comparison tool** with optimal-condition profiling
- 📄 **Auto-generated reports and plots**

## 🗺️ Future Work
- [ ] **Web API**: Expose predictions using FastAPI
- [ ] **Dashboard**: Build a visual UI using Streamlit
- [ ] **Location Integration**: Pull real-time weather data via GPS coordinates
- [ ] **Satellite Data**: Integrate earth observation metrics
- [ ] **Mobile App**: Port interface to React Native

## 🤝 Contributing
Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License & Acknowledgements
Distributed under the MIT License. See `LICENSE` for more information.

- **Dataset**: Thanks to Atharva Ingle on Kaggle.
│   │   baseline_gaussiannb.pkl
│   │   baseline_knn.pkl
│   │   baseline_lightgbm.pkl
│   │   baseline_logisticregression.pkl
│   │   baseline_randomforest.pkl
│   │   baseline_svc.pkl
│   │   baseline_xgboost.pkl
│   │   best_model_tuned.pkl
│   │   crop_preprocessor.pkl
│   │   feature_columns.pkl
│   │   label_mapping.pkl
│   │   le.pkl
│   │   minmax_scaler.pkl
│   │   scaler.pkl
│   ├── plots/
│   │   baseline_model_comparison.png
│   │   boxplot_humidity.png
│   │   boxplot_K.png
│   │   boxplot_N.png
│   │   boxplot_P.png
│   │   boxplot_ph.png
│   │   boxplot_rainfall.png
│   │   boxplot_temperature.png
│   │   category_comparison.png
│   │   confidence_analysis.png
│   │   confusion_matrices_baseline.png
│   │   correlation_heatmap.png
│   │   crop_sample_count.png
│   │   crop_similarity_heatmap.png
│   │   cv_10fold.png
│   │   cv_boxplot.png
│   │   feature_distributions.png
│   │   feature_importance_mi.png
│   │   feature_variance.png
│   │   final_confusion_matrix.png
│   │   learning_curve.png
│   │   model_feature_importance.png
│   │   npk_comparison.png
│   │   pca_scatter.png
│   │   radar_chart.png
│   │   README.txt
│   │   roc_curves.png
│   │   shap_bar.png
│   │   shap_summary.png
│   │   validation_curve.png
│   │   violin_plots.png
│   ├── reports/
│   │   baseline_results.csv
│   │   baseline_summary.txt
│   │   batch_predictions.csv
│   │   cv_10fold_results.csv
│   │   eda_stats_summary.txt
│   │   feature_engineering_summary.txt
│   │   feature_importance_mi.csv
│   │   final_classification_report.csv
│   │   final_evaluation_report.txt
│   │   pipeline_report.txt
│   │   preprocessing_report.csv
│   │   report_model1_RandomForest.txt
│   │   report_model2_GaussianNB.txt
│   │   tuning_summary.csv
│   │   tuning_summary.txt
│   ├── state/
│   │   project_state.pkl
│   ├── utils/
│   │   config.py
│   │   feature_engineer.py
│   │   label_utils.py
│   │   pipeline_class.py
│   │   preprocessor.py
│   │   preprocessor_class.py
│   │   state_manager.py
│   │   tuner.py
│   │   validator.py
│   │   __init__.py

```

## 🚀 Usage

**Running the Interactive App (Recommended):**
```bash
python part10_cli_app.py
```

**Running the Quick Demo:**
```bash
python run_demo.py
```

**Running Automated Tests:**
```bash
python -m pytest test_suite.py -v
```

**Rebuilding the Pipeline (Part by Part):**
```bash
python part1_setup.py
python part2_eda_stats.py
# ... proceed sequentially up to part 12
```

**Making a Single Prediction in Python:**
```python
from utils.pipeline_class import CropRecommendationPipeline

pipeline = CropRecommendationPipeline()
pipeline.load()

input_data = {
    "N": 90, "P": 42, "K": 43, 
    "temperature": 20.8, "humidity": 82.0, 
    "ph": 6.5, "rainfall": 202.9
}

result = pipeline.predict(input_data)
print(f"Recommended: {result['crop']} ({result['confidence']:.1f}%)")
```

## 📊 Results

### Model Comparison
Model comparison report not found.

- **Final Selected Model**: Tuned Random Forest
- **Final Accuracy**: **99.50%**
- **Top 5 Most Important Features**: Humidity, Nitrogen, Rainfall, Phosphorus, Potassium
- **Perfectly Predicted Crops (F1=1.0)**: Apple, Banana, Chickpea
- **Hardest to Predict Crops**: Rice, Jute, Maize

## 📈 Visualizations
All plots are auto-generated by running the scripts and saved to the `plots/` directory.

| Plot File | Description |
|-----------|-------------|
| `feature_distributions.png` | KDE distributions of all 7 input features |
| `correlation_heatmap.png` | Feature-to-feature correlation matrix |
| `final_confusion_matrix.png` | Model classification performance across all 22 crops |
| `roc_curves.png` | One-vs-Rest ROC/AUC curves for model confidence |
| `shap_summary.png` | Global feature impact and importance |
*(And many more exploratory plots...)*

## 🔮 Sample Prediction
```text
> INPUT CONDITIONS:
  Nitrogen   : 90
  Phosphorus : 42
  Potassium  : 43
  Temp (C)   : 20.8
  Humidity % : 82.0
  Soil pH    : 6.5
  Rain (mm)  : 202.9

╔══════════════════════════════════════╗
║  🌾 RECOMMENDED CROP                 ║
║  Crop: RICE                          ║
║  Confidence: 96.1%                   ║
║                                      ║
║  Top 3 Predictions:                  ║
║  1. Rice     - 96.1%                 ║
║  2. Jute     - 3.2%                  ║
║  3. Papaya   - 0.5%                  ║
╚══════════════════════════════════════╝
```

## ✨ Features
- 🚀 **8 ML models trained and compared** automatically
- 🎛️ **Hyperparameter tuning** via RandomizedSearchCV
- 🧠 **Feature importance** for model explainability
- 💻 **Interactive CLI application** with color and formatting
- 📦 **Batch prediction support** via CSV uploads
- 🔍 **What-If analysis tool** (vary one feature, hold others constant)
- ⚖️ **Crop comparison tool** with optimal-condition profiling
- 📄 **Auto-generated reports and plots**

## 🗺️ Future Work
- [ ] **Web API**: Expose predictions using FastAPI
- [ ] **Dashboard**: Build a visual UI using Streamlit
- [ ] **Location Integration**: Pull real-time weather data via GPS coordinates
- [ ] **Satellite Data**: Integrate earth observation metrics
- [ ] **Mobile App**: Port interface to React Native

## 🤝 Contributing
Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License & Acknowledgements
Distributed under the MIT License. See `LICENSE` for more information.

- **Dataset**: Thanks to Atharva Ingle on Kaggle.
- **Libraries**: scikit-learn, pandas, matplotlib, colorama.

**Author**: Antigravity  
[GitHub](https://github.com/yourusername) | [LinkedIn](https://linkedin.com/in/yourusername)

> If you found this project helpful, please consider giving it a ⭐!