<div align="center">

# 🚦 RoadSafe AI

### Predicting Road Traffic Collision Severity Using Machine Learning

A data-driven study of road, environmental and temporal conditions associated with severe collisions in Great Britain.

**French University in Armenia (UFAR)**  
Faculty of Computer Science and Applied Mathematics · Machine Learning · 2026–2027

**Academic Supervisors:** Dr. Varazdat Avetisyan and Varuzhan Baghdasaryan

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Colab](https://img.shields.io/badge/Open_in_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing)

[Research Notebook](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing) · [Source Dataset](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) · [Streamlit App Setup](#-getting-started)

</div>

---

| 📊 Collision records | 🧩 Final predictors | 🤖 Trained models | 🏆 Selected model |
| :---: | :---: | :---: | :---: |
| **101,525** | **15** | **3 + baseline** | **Random Forest** |

## 📖 Project Overview

Road traffic collisions can have very different consequences depending on road characteristics, environmental conditions and other contextual factors. RoadSafe AI investigates whether machine learning can distinguish slight collisions from serious or fatal collisions using recorded collision-level information.

The project combines exploratory data analysis, feature engineering, supervised classification, hyperparameter tuning and model interpretation in a reproducible workflow. A Streamlit application accompanies the analysis.

> **Research question:** Can contextual road, environmental and temporal information improve the identification of severe collisions beyond a majority-class baseline?

The model estimates severity **conditional on a recorded injury collision**. It does not predict whether a collision will occur or establish causal relationships.

## 🎯 Project Objectives

- Explore the distribution and characteristics of reported road traffic collisions.
- Identify patterns associated with severe collision outcomes.
- Prepare coded numerical and categorical data while reducing data leakage.
- Develop and compare classification models against a baseline.
- Tune models through cross-validation and evaluate them on unseen data.
- Interpret model behavior and identify its limitations.

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Technology Stack](#-technology-stack)
- [Methodology](#-methodology)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Feature Engineering](#-feature-engineering)
- [Machine Learning Models](#-machine-learning-models)
- [Hyperparameter Optimization](#-hyperparameter-optimization)
- [Model Evaluation](#-model-evaluation)
- [Model Explainability](#-model-explainability)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Limitations and Future Work](#-limitations-and-future-work)
- [References](#-references)

---

## 📊 Dataset

The project uses the 2025 STATS19 collision-level dataset published by the UK Department for Transport. It contains police-reported personal injury collisions on public roads in Great Britain.

| Attribute | Description |
| :--- | :--- |
| Original observations | 101,525 |
| Original columns | 44 |
| Final predictors | 15 |
| Task | Binary classification |
| Class 0 | Slight collision |
| Class 1 | Serious or fatal collision |
| Data types | Numerical and categorical |
| Source | [GOV.UK Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) |

### Target Distribution

| Class | Observations | Proportion |
| :--- | ---: | ---: |
| Slight | 74,881 | 73.76% |
| Severe (serious or fatal) | 26,644 | 26.24% |
| **Total** | **101,525** | **100.00%** |

The dataset is imbalanced. Consequently, accuracy alone is not sufficient to evaluate severe-class detection.

**Dataset file:** `dft-road-casualty-statistics-collision-2025.csv`

## 💻 Technology Stack

| Technology | Purpose |
| :--- | :--- |
| Python | Core programming language |
| Pandas & NumPy | Data manipulation and numerical computations |
| Matplotlib & Seaborn | Exploratory analysis and visualization |
| Scikit-learn | Preprocessing, model training, tuning and evaluation |
| Google Colab | Notebook development and experimentation |
| Joblib | Trained pipeline storage |
| Streamlit | Interactive application |

## 🔬 Methodology

The workflow separates model development from independent evaluation. All learned preprocessing is fitted within the training pipeline.

![Workflow: STATS19 data preparation, stratified split, training cross-validation, model selection, final evaluation and interpretation](methodology.png)

### Data Preprocessing

- Recoding missing and variable-specific unknown values.
- Removing a feature with extensive missingness.
- Validating date and time fields.
- Median imputation and standardization for speed limit.
- Explicit missing-category encoding and one-hot encoding for categorical predictors.
- Excluding target-derived, casualty, police-attendance and identifier variables to reduce leakage.

Trainable preprocessing transformations are fitted inside Scikit-learn pipelines using training data only.

### Data Splitting

| Partition | Proportion | Observations |
| :--- | ---: | ---: |
| Training | 80% | 81,220 |
| Test | 20% | 20,305 |

The split is stratified, with random seed 42. Five-fold stratified cross-validation on the training partition is used for model selection.

## 📈 Exploratory Data Analysis

The analysis examines severity patterns across:

- Speed limits and road types
- Urban and rural areas
- Lighting, weather and road surface conditions
- Hour of day, month and day of week
- Interactions between speed limits and lighting

![Exploratory analysis of target distribution and severe collision proportions in rural, urban, unlit and daylight conditions](eda.png)

Selected training-set observations:

| Comparison | Severe proportion |
| :--- | ---: |
| Rural area | 30.7% |
| Urban area | 23.9% |
| Darkness without lighting | 35.5% |
| Daylight | 25.4% |

These are descriptive proportions among recorded collisions, not estimates of collision risk or causal effects.

## 🧩 Feature Engineering

The final model uses 15 predictors.

| Feature group | Variables |
| :--- | :--- |
| Temporal | Day of week, month, hour, weekend indicator |
| Road and junction | First road class, road type, speed limit, junction detail, junction control, pedestrian crossing |
| Environment | Light conditions, weather conditions, road surface conditions, carriageway hazards |
| Location | Urban or rural area |

Month, hour and weekend status are derived from recorded date and time fields.

## 🤖 Machine Learning Models

| Model | Approach |
| :--- | :--- |
| Dummy Classifier | Majority-class prediction baseline |
| Logistic Regression | Regularized linear classification |
| Decision Tree | Nonlinear rule-based classification |
| Random Forest | Ensemble of decision trees |

## 🔍 Hyperparameter Optimization

GridSearchCV with five-fold stratified cross-validation is used to optimize the trained classifiers. Average Precision (AP) is the primary selection metric.

| Model | Selected settings |
| :--- | :--- |
| Logistic Regression | C = 0.1; no class weighting |
| Decision Tree | Balanced class weights; max depth = 20; min samples leaf = 100 |
| Random Forest | Balanced class weights; max depth = 20; min samples leaf = 50 |

## 📉 Model Evaluation

The models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC and Average Precision. Precision, recall and F1 refer to the severe class.

| Model | Test accuracy | Precision | Recall | F1 | CV AP | Test AP | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 73.76% | 0.00% | 0.00% | 0.0000 | 0.2624 | 0.2624 | 0.5000 |
| Logistic Regression | 73.77% | 75.00% | 0.06% | 0.0011 | 0.3356 | 0.3363 | 0.5988 |
| Decision Tree | 56.94% | 31.13% | 52.88% | 0.3919 | 0.3267 | 0.3222 | 0.5834 |
| **Random Forest** | 58.17% | 32.34% | **54.36%** | **0.4055** | **0.3449** | **0.3425** | **0.6051** |

![Average precision comparison across classifiers and the Random Forest confusion matrix](results.png)

### Best Model — Random Forest

Random Forest is selected because it achieves the highest mean cross-validated AP, not the highest accuracy. It identifies more severe collisions at the default decision threshold, but predictive discrimination remains modest.

| Actual / Predicted | Slight | Severe |
| :--- | ---: | ---: |
| Slight | 8,914 | 6,062 |
| Severe | 2,432 | 2,897 |

The model detects 2,897 of 5,329 severe test cases, with 32.34% severe-class precision.

> **Key insight:** The majority-class baseline achieves 73.76% accuracy but detects no severe collisions. Random Forest increases test AP from 0.2624 to 0.3425. This demonstrates why class-sensitive metrics matter when evaluating imbalanced datasets. The improvement is modest, and the model requires further validation before any practical use.

## 🧠 Model Explainability

Permutation importance is used to assess the contribution of original input features to Average Precision. The leading features are:

- Road type
- Urban or rural area
- Speed limit

Feature importance expresses predictive contribution and must not be interpreted as evidence of causation.

## 📁 Repository Structure

```text
roadsafe-ai/
├── README.md          # Project documentation
├── methodology.png    # Modeling workflow
├── eda.png            # Exploratory visualizations
├── results.png        # Model performance visualization
├── app.py             # Streamlit application
├── codes.json         # Feature code mappings
├── model.joblib       # Exported fitted model pipeline
└── requirements.txt   # Application dependencies
```

The full research notebook is available in [Google Colab](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing).

## 🚀 Getting Started

### Option 1 — Google Colab

1. Open the [research notebook](https://colab.research.google.com/drive/1BIhhOvFbfW4NO9xAWB5WGNCbn7M0QSM9?usp=sharing).
2. Download the 2025 collision CSV from the [official dataset source](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
3. Upload it to Colab or update the data path in the notebook.
4. Run the cells in order using **Runtime → Run all**.

### Option 2 — Run the Streamlit App Locally

```bash
git clone https://github.com/ofelya-13/roadsafe-ai.git
cd roadsafe-ai
pip install -r requirements.txt
streamlit run app.py
```

For predictions, use the fitted pipeline exported from the research notebook. Only load trusted model files. The dashboard can run without the model, but prediction requires it.

## 🔮 Limitations and Future Work

- The analysis covers one year of recorded injury collisions, not all road incidents.
- Vehicle characteristics, driver behavior and traffic exposure are not included.
- The random train-test split does not establish generalization to future years.
- The model's ranking improvement is modest and its default threshold has a substantial false-positive rate.
- Future work includes temporal and geographic validation, probability calibration, threshold optimization and multiclass severity prediction.

**Research prototype:** This project is intended for academic analysis, not operational emergency or road-safety decisions.

## 📚 References

- [Department for Transport — Road Safety Open Data and Data Guide](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
- [Scikit-learn: Machine Learning in Python — Pedregosa et al. (2011)](https://www.jmlr.org/papers/v12/pedregosa11a.html)
- [Average Precision — Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
- [GridSearchCV — Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

---

<div align="center">

### 👩‍💻 Author

**Ofelya Gizhlaryan**

Computer Science and Applied Mathematics  
French University in Armenia (UFAR)

[GitHub](https://github.com/ofelya-13)

</div>
