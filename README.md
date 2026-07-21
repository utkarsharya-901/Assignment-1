# Medical Insurance Cost Prediction

## Objective
The objective of this assignment is to develop a Multiple Linear Regression model to estimate the medical insurance charges of customers based on their personal and health-related attributes.

## Dataset Link
Medical Cost Personal Insurance Dataset: [Kaggle Link](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Libraries Used
* Pandas (Data manipulation and analysis)
* NumPy (Numerical computing)
* Scikit-learn (Machine Learning and evaluation metrics)
* Matplotlib (Data visualization)

## Methodology
1. **Data Understanding:** Loaded the dataset to identify numerical (age, bmi, children), categorical (sex, smoker, region) features, and the target variable (charges).
2. **Data Preprocessing:** Checked for missing values (none found), encoded categorical variables using One-Hot Encoding, and split the data into 80% training and 20% testing sets.
3. **Model Development:** Trained a Multiple Linear Regression model using the training data.
4. **Evaluation:** Tested the model using MAE, MSE, and R² metrics, and visualized performance using an Actual vs. Predicted scatter plot.

## Results
* **Mean Absolute Error (MAE):** 4181.19
* **Mean Squared Error (MSE):** 33596915.85
* **R² Score:** 0.7836 (78.36%)

## Conclusion
This project successfully predicted medical insurance costs with reasonable accuracy. The key finding is that smoking status is the most dominant factor drastically increasing insurance charges, followed by BMI and age. One limitation of Linear Regression for this problem is its assumption of a strictly linear relationship between variables. Real-world health costs often compound non-linearly, causing the model to underestimate charges for extreme, high-risk patients.
