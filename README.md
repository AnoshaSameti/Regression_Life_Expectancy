# Regression_Life_Expectancy
# Life Expectancy Prediction using Linear & Polynomial Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Library-NumPy-orange)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Library-Pandas-brightgreen)](https://pandas.pydata.org/)

This project implements **Multiple Linear Regression** and **Single-Variable Polynomial Regression** from scratch using **NumPy** and **Pandas**, without relying on machine learning libraries such as Scikit-learn's regression models.

The objective is to predict the **Life Expectancy** of a country using the **Life Expectancy Dataset**.

---

## Project Overview

The project is divided into two main parts:

### Part 1 – Multiple Linear Regression

A multiple linear regression model is implemented from scratch using gradient descent.

Main steps include:

- Loading and preprocessing the dataset
- Removing unnecessary features
- Encoding categorical variables (`Status`)
- Handling missing values
- Splitting the dataset into training and testing sets
- Feature normalization (Min-Max Scaling)
- Implementing:
  - Prediction function
  - Mean Squared Error cost function
  - Gradient computation
  - Gradient Descent optimization
- Evaluating the model on unseen test data

---

### Part 2 – Single Variable Polynomial Regression

A nonlinear regression model is implemented using one input feature (**Adult Mortality**) to predict life expectancy.

The project includes:

- Data visualization
- Polynomial fitting using:
  - Degree 2
  - Degree 3
  - Degree 4
  - Degree 5
- Manual implementation of:
  - Prediction function
  - Cost function
  - Gradient computation
  - Gradient Descent
- Comparison of polynomial degrees
- Model evaluation using:
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Error (MAE)

---

## Dataset

The dataset contains health, economic, and demographic indicators collected from countries around the world.

Examples of features include:

- Status (Developed / Developing)
- Adult Mortality
- Infant Deaths
- Alcohol Consumption
- GDP
- Population
- Schooling
- BMI
- HIV/AIDS
- Income Composition of Resources
- Total Expenditure

Target Variable:

- **Life Expectancy**

---

## Learning Objectives

This project demonstrates:

- Data preprocessing
- Feature encoding
- Data normalization
- Multiple Linear Regression
- Polynomial Regression
- Gradient Descent optimization
- Cost function implementation
- Model evaluation
- Regression analysis without using machine learning regression libraries

---

## Notes

- The multiple linear regression model is implemented entirely from scratch.
- Only `LabelEncoder` from Scikit-learn is used for encoding categorical data.
- No regression models from machine learning libraries are used.
- Polynomial regression is demonstrated using multiple polynomial degrees to compare model behavior and fitting performance.
