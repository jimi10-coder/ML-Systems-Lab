# AI-Powered Sports Equipment Recommendation System

## 1. Project Overview

This project aims to develop an AI-powered recommendation system that helps users find suitable sports equipment based on their selected sport, budget and personal preferences.

The system will use content-based recommendation techniques to analyze product information and recommend relevant products.

This project is developed as an individual final project for the ML Systems course.

## 2. Project Objectives

- Develop a recommendation system for multiple sports.
- Filter products based on sport and budget.
- Recommend products based on user preferences.
- Build an interactive web application.
- Evaluate recommendation quality and system performance.
- Optimize the system to reduce inference latency and model size.

## 3. Supported Sports

1. Running
2. Football
3. Basketball
4. Fitness and Gym
5. Cycling
6. Tennis
7. Swimming
8. Boxing
9. Hiking
10. Volleyball

## 4. Dataset

The proposed dataset is Amazon Sports and Outdoors 2023.

Dataset source:
https://huggingface.co/datasets/smartcat/Amazon_Sports_and_Outdoors_2023

The dataset contains product information such as titles, descriptions, prices, ratings and product features.

The dataset selection is currently pending approval and clarification of usage rights. Synthetic data will be used for initial development.

## 5. Recommendation Methodology

The initial recommendation approach will use:

- Content-based recommendation
- TF-IDF vectorization
- Cosine Similarity
- Sport and budget filtering
- Product ranking

## 6. Technologies

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| Pandas | Data preparation |
| NumPy | Numerical calculations |
| PyArrow | Parquet file processing |
| Scikit-learn | Recommendation algorithm |
| FastAPI | Backend development |
| Uvicorn | Backend server |
| Streamlit | User interface |
| Pytest | Automated testing |
| HTTPX | API testing |
| Git and GitHub | Version control |

## 7. Evaluation Metrics

Recommendation quality:

- Precision@K
- Recall@K
- NDCG@K

System performance:

- Inference latency
- Model size
- Product index size
- Memory usage

Performance targets:

- Inference latency: 50 ms or less.
- Model size: 5 MB or less.

## 8. Project Structure

- `data/` — Dataset storage
- `src/` — Data processing and recommendation engine
- `app/` — Application interface and backend
- `tests/` — Automated tests
- `results/` — Experiment results
- `docs/` — Project documentation
- `requirements.txt` — Python dependencies
- `README.md` — Project overview

## 9. Installation

Create a Python 3.11 virtual environment and install the required dependencies using the requirements.txt file.

Detailed execution instructions will be added during development.

## 10. Project Status

Currently under development.

The initial project structure and Python environment have been prepared. Dataset preparation, recommendation engine development, application development and evaluation will be completed in the following phases.