# 🌍 Air Quality Index (AQI) Classification Using Decision Tree

## 📌 Project Overview

This project focuses on analyzing and classifying **Air Quality Index (AQI)** levels using a **Decision Tree–based machine learning approach**. The model predicts whether air quality is **Low** or **High** based on key air pollutants such as **PM2.5, PM10, NO₂, and CO**.

A major highlight of this project is the **manual construction of a Decision Tree**, where core mathematical concepts like **Entropy, Gini Index, Information Gain, and Threshold Optimization** are implemented from scratch. This provides both theoretical clarity and practical insight into how decision trees work internally.

---

## 📊 Dataset Description

* **Source:** Kaggle – City Day-wise Air Quality Data (India)
* **File Used:** `city_day.csv`
* **Type:** Real-world environmental dataset
* **Records:** City-wise daily air quality observations

### Selected Attributes

| Attribute  | Description                                                    |
| ---------- | -------------------------------------------------------------- |
| PM2.5      | Fine particulate matter (≤2.5 μm), major health risk indicator |
| PM10       | Coarse particulate matter (≤10 μm)                             |
| NO₂        | Nitrogen dioxide concentration                                 |
| CO         | Carbon monoxide concentration                                  |
| AQI_Bucket | Categorical AQI label provided in dataset                      |

For this project, AQI categories are simplified into:

* **Low AQI:** Good, Satisfactory, Moderate
* **High AQI:** Poor, Very Poor, Severe

---

## ⚙️ Data Preprocessing

* Missing numerical values handled using **median imputation**
* Missing AQI labels handled using **mode imputation**
* **Outlier detection and treatment** using the **Interquartile Range (IQR)** method on PM2.5
* AQI converted into **binary classification** (Low / High)

---

## 🧠 Algorithm Used: Manual Decision Tree Construction

### Why Decision Tree?

* Highly interpretable and rule-based
* Easy to visualize and explain
* Handles non-linear relationships effectively
* Suitable for environmental and health-related analysis

### Algorithm Steps

1. Compute **entropy** of the dataset
2. Test multiple thresholds for each feature
3. Calculate **information gain** for every split
4. Select feature–threshold pair with maximum gain
5. Recursively split left and right subsets
6. Stop when entropy is low or minimum samples are reached
7. Assign majority class as leaf node

---

## 📐 Mathematical Foundations

### Entropy

Measures uncertainty in the dataset:

H(S) = − Σ pᵢ log₂(pᵢ)

### Gini Index

Measures impurity of a node:

Gini(S) = 1 − Σ pᵢ²

### Information Gain

Reduction in entropy after a split:

IG = H(parent) − Σ (|child| / |parent|) · H(child)

### Hybrid Impurity (Innovation)

Hybrid = α · Entropy + (1 − α) · Gini

---

## 📈 Model Evaluation Metrics

* **Accuracy:** Overall correctness
* **Precision:** Reliability of predictions
* **Recall:** Ability to identify actual AQI risk cases
* **Confusion Matrix:** Detailed class-wise performance

Both **manual Decision Tree** and **Scikit-learn Decision Tree (Entropy & Gini)** models were evaluated and compared.

---

## 📊 Visualizations Included

* AQI Class Distribution
* Information Gain vs Threshold Plot
* Feature Contribution Bar Chart
* Boxplot after Outlier Treatment
* Decision Tree using Gini Criterion
* Decision Tree using Entropy Criterion

---

## 🛠 Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Google Colab

---

## 🚀 How to Run the Project

1. Clone the repository

```bash
git clone https://github.com/123spandu/Air-Quality-Index-AQI-Classification-Using-Decision-Tree.git 
```

2. Upload `city_day.csv` to Google Colab or local environment
3. Run the notebook/script step-by-step
4. View outputs, plots, and decision tree visualizations

---

## 📌 Key Findings

* **PM2.5 is the most influential pollutant** affecting AQI
* Decision Trees provide transparent and explainable rules
* Manual implementation closely matches sklearn results

---

## 🔮 Future Scope

* Multi-class AQI prediction
* Real-time AQI forecasting using IoT data
* Ensemble methods (Random Forest, Gradient Boosting)
* Integration with health impact analysis

---

## 📚 References

* Kaggle AQI Dataset
* WHO Air Quality Guidelines
* Scikit-learn Documentation
* Machine Learning Mastery – Decision Trees

---

## 👤 Author

**Spandana N**
MCA / RV College of Engineering


---

⭐ *If you find this project useful, please give it a star!*
