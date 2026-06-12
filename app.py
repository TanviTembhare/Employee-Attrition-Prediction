from flask import Flask, render_template, request 
import joblib 
import warnings 
warnings.filterwarnings('ignore')


model = joblib.load( 'employee_attrition_model.pkl' )

scaler = joblib.load( 'scaler.pkl' )

app = Flask(__name__)

@app.route('/') 
def home(): 
    return render_template( 'index.html' )

@app.route('/predict', methods=['POST']) 
def predict(): 
    age = int( request.form['Age'] ) 
    
    distance = int( request.form['DistanceFromHome'] ) 
    
    income = float( request.form['MonthlyIncome'] ) 
    
    years = int( request.form['YearsAtCompany'] ) 
    
    satisfaction = int( request.form['JobSatisfaction'] ) 
    
    balance = int( request.form['WorkLifeBalance'] ) 
    
    overtime = request.form['OverTime'] 
    
    if overtime == 'Yes': 
        overtime = 1 
    
    else: 
        overtime = 0 
        
    sample_data = [[ age, distance, income, years, satisfaction, balance, overtime ]] 
    
    sample_data = scaler.transform( sample_data ) 
    
    prediction = model.predict( sample_data ) 
    
    if prediction[0] == 1: 
        result = "Employee is Likely To Leave" 
        
    else: 
        result = "Employee is Likely To Stay" 
        
    return render_template( 
        'index.html', prediction=result ) 

if __name__ == '__main__': 
    
    app.run(debug=True)