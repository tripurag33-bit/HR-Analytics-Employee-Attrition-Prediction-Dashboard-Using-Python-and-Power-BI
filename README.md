# HR Analytics & Employee Attrition Prediction

Portfolio project for HR workforce analysis and a baseline attrition classifier.

## Files
- `HR_Attrition_Analysis.ipynb`: EDA, visualization, preprocessing, model training and evaluation.
- `hr_attrition_model.py`: runnable Python workflow.
- `generate_dataset.py`: creates a simulated dataset.
- `power_bi_measures.dax`: example DAX measures.
- `requirements.txt`: dependencies.
- `dashboard_images/`: add exported dashboard screenshots here.

## Run
```bash
pip install -r requirements.txt
python generate_dataset.py
python hr_attrition_model.py
```
Open the notebook with Jupyter for the step-by-step analysis.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter, Power BI.

**Data note:** The included generator creates simulated data for learning. It is not real employee data. Do not use this model for actual hiring, promotion, termination, or other employment decisions.
