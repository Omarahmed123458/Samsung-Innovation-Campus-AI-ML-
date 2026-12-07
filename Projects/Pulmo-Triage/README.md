# Pulmo-Triage — Multimodal Radiology Triage Assistant

## Overview

Pulmo-Triage is a multimodal AI system developed as part of the Samsung Innovation Campus 8 AI & ML graduation project.

The system combines chest X-ray images with clinical notes to identify potential medical findings, assign triage priorities, and generate traceable clinical summaries.

It integrates computer vision and natural language processing to support the interpretation of chest X-rays and assist with prioritizing cases.

## Project Architecture

The project includes several components:

- **Vision Model:** A CheXNet-based architecture using DenseNet-121 for chest X-ray analysis.
- **Text Model:** NLP models that process clinical notes and extract relevant information.
- **Multimodal Fusion:** Combines image and text representations using early and late fusion approaches.
- **Explainability:** Uses techniques including SHAP, Grad-CAM, and Integrated Gradients to help interpret model predictions.
- **Triage System:** Assigns priority levels based on identified findings.
- **Deployment:** Provides an application interface for interacting with the system.

## My Contributions

My contributions to the project included:

- **Data Exploration, Cleaning, and Preprocessing:** Worked on exploring and preparing the dataset for model development.
- **Image Model:** Contributed to the development of the image-based model.
- **SHAP-Based Image Explainability:** Worked on applying SHAP to identify and visualize the image regions that contributed to the model's predictions, helping make the image model's decisions more interpretable within the deployed application.

## Technologies and Methods

- Python
- Deep Learning
- Computer Vision
- DenseNet-121 / CheXNet
- Natural Language Processing
- SHAP
- Grad-CAM
- Integrated Gradients
- Multimodal Learning
- FastAPI
- Streamlit

## Original Repository

The complete team project, including source code, notebooks, and implementation details, is available here:

[Pulmo-Triage — GitHub Repository](https://github.com/basmalamoataz/Pulmo-Triage)

---

*This project was developed for educational and research purposes and is not intended to replace professional medical diagnosis.*