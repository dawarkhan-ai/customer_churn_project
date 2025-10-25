# **Customer Churn Prediction**

## **Project Overview**
This project predicts whether a customer is likely to churn (leave the company) based on their account information and usage patterns.
The goal is to help companies identify at-risk customers and take preventive measures to retain them.

## **Dataset**
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Number of records: around 7,000
Columns include: Gender, SeniorCitizen, Partner, Dependents, Tenure, Services, Charges, Contract type, Payment method, etc.

## **Project Structure**
```
customer_churn_project/
    data/
        -Telco-Customer-Churn.csv        (original dataset)
        -processed_data.csv              (cleaned dataset)
    models/
        -churn_model.pkl                 (trained Random -Forest model)
        scaler.pkl                      (StandardScaler)
    src/
        -data_preprocessing.py           (cleaning & preprocessing)
        -model_training.py               (training & evaluation)
    app/ or app_streamlit/
        -app.py                          (web application - Flask or Streamlit)
    requirements.txt
    README.md
```

## **Steps to Run the Project**

1. Setup
Create virtual environment: python -m venv venv
Activate virtual environment: venv\Scripts\activate  (Windows)
Install required libraries: pip install -r requirements.txt

2. Data Preprocessing
Run: python src/data_preprocessing.py

3. Model Training
Run: python src/model_training.py

4. Run Web Application
Flask App:
cd app
  python app.py
  Open browser at: http://127.0.0.1:5000/

Streamlit App:
  cd app_streamlit
  streamlit run app.py
  Browser opens automatically

## Live Demo
Try the interactive Customer Churn Predictor here:

[Access Live App] https://customer-churn-prediction-ai.streamlit.app/

How to Use:
1. Open the link above in your browser.
2. Fill in the input fields (Gender, Tenure, Charges, etc.).
3. Click "Predict" to see if the customer is likely to churn.



## **Libraries Used**
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- Flask / Streamlit
- joblib

## **Features**
- Data Cleaning & Preprocessing
- Logistic Regression & Random Forest Model Training
- Scaled & Encoded Features
- Web App for User Input & Prediction
- Local Deployment ready, can be deployed on Heroku / Streamlit Cloud

## **Future Improvements**
- Add probability output (e.g., 75% chance to churn)
- Visualize feature importance & charts in app
- Deploy publicly for portfolio demonstration
- Add CSS styling / better UI in Flask

**Author**
Sanu - CSE-AIML Student
