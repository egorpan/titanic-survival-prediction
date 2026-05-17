from fastapi import FastAPI
from pydantic import BaseModel
from catboost import CatBoostClassifier 

app = FastAPI()

model = CatBoostClassifier()
model.load_model('titanic_model.cbm')

class Passenger(BaseModel):
    Pclass: int
    Sex: int
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Embarked: int   

@app.post('/predict')
def predict(passenger: Passenger):
    data = [[
        passenger.Pclass,
        passenger.Sex,
        passenger.Age,
        passenger.SibSp,
        passenger.Parch,
        passenger.Fare,
        passenger.Embarked
    ]]

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]
    
    return {
        'survived': int(prediction),
        'probability': round(float(probability), 3)
    }