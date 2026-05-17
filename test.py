import requests

response = requests.post('http://localhost:8000/predict', json={
    "Pclass": 1,
    "Sex": 0,
    "Age": 65,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 100,
    "Embarked": 0
})

print(response.json())