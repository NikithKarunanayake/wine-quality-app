# Wine Quality Prediction - Streamlit App

This project predicts the quality of red wine based on chemical properties using Machine Learning models.  
Built with **Python**, **Scikit-learn**, and **Streamlit**.

## Features
- Data exploration with summary statistics
- Interactive visualizations
- Real-time wine quality prediction
- Model comparison with accuracy, precision, recall, and F1-score
- Confusion matrix heatmap

## Files
- `app.py` - Streamlit application
- `model.pkl` - Trained best model (Random Forest)
- `winequality-red.csv` - Dataset
- `requirements.txt` - Dependencies

## How to run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py