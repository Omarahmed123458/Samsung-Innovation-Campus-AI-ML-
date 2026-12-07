# Salary Prediction — SIC8

## Overview

A machine learning classification project developed as part of the Samsung Innovation Campus 8 AI & ML track.

The project aims to predict whether an individual's annual income exceeds $50K using demographic and employment-related information.

## Project Objectives

- Explore and prepare the income dataset.
- Perform data cleaning and preprocessing.
- Train and evaluate multiple machine learning classification models.
- Compare model performance and select the best-performing approach.
- Develop an interactive application for making predictions.

## Machine Learning Approach

Four classification models were evaluated during the project.

XGBoost achieved the best performance among the evaluated models.

The trained model and preprocessing components are included in the application directory.

## Application

The project includes a Streamlit application that uses the trained model to generate predictions.

## Repository Structure

```text
Salary-Prediction/
├── notebooks/
│   └── Project 2 Team 18 (1).ipynb
├── app/
│   ├── app.py
│   ├── model.pkl
│   ├── pipieline.py
│   ├── preproccesor.pkl
│   └── schemas
└── README.md
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit

## Notes

This folder contains selected project materials. Original filenames have been preserved.

The model and preprocessing artifacts are serialized files generated during the project.

---

Part of the [Samsung Innovation Campus 8 — AI & ML](../../README.md) portfolio.
