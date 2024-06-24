from fastapi import FastAPI
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import warnings
from pydantic import BaseModel

# app = FastAPI()
app = FastAPI(swagger_ui_parameters={"syntaxHighlight": False})


class IDisease_recommender(BaseModel):
    symptoms: list

@app.post("/disease_recommender")
def disease_recommender(disease_recommender_props : IDisease_recommender):
    symptomDiseaseDataset = pd.read_csv("./data/dataset.csv").sort_index()
    symptomPrecautionDataset = pd.read_csv("./data/symptom_precaution.csv")
    symptomDescriptionDataset = pd.read_csv("./data/symptom_Description.csv")
    symptomSeverityDataset = pd.read_csv("./data/Symptom-severity.csv")

    symptomDiseaseDataset.fillna("empty", inplace=True)
    symptomDiseaseDataset.head()

    symptomsList = set()
    diseaseList = list()

    for col in symptomDiseaseDataset.columns[1:]:
        for i in symptomDiseaseDataset[col].unique():
            i = i.strip()
            symptomsList.add(i)

    diseaseList.append(symptomDiseaseDataset[symptomDiseaseDataset.columns[0]])
    symptomsList.discard("empty")
    symptomsList = sorted(symptomsList)
    diseaseList = [disease.str.strip() for disease in diseaseList]

    # print(symptomsList)
    binary_matrix = pd.DataFrame(0, index=symptomDiseaseDataset.index, columns=list(symptomsList))
    binary_matrix.tail()

    for i, row in symptomDiseaseDataset.iterrows():
        for symptom in row[1:]:
            if symptom != 'empty':
                # print(symptom.strip())
                binary_matrix.at[i, symptom.strip()] = 1
    binary_matrix['Disease'] = symptomDiseaseDataset['Disease']

    # Data spliting
    x = binary_matrix.drop(columns='Disease')
    y = binary_matrix['Disease']

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Initialize and train the Random Forest classifier
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = rf_classifier.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    classification_report_output = classification_report(y_test, y_pred)

    # print(f'Accuracy: {accuracy}')
    # print(f'Classification Report:\n{classification_report_output}')

    # Suppress the specific warning
    warnings.filterwarnings(action='ignore', category=UserWarning, module='sklearn')

    # Initialize an array with all zeros
    predData = np.zeros(131, dtype=int)
    feature_names = binary_matrix.columns.tolist()[:-1]

    symptomsFromApi = disease_recommender_props.symptoms
    for i in symptomsFromApi:
        featureIndex = feature_names.index(i)
        predData[featureIndex] = 1

    predData_df = pd.DataFrame([predData], columns=feature_names)
    recommendedDisease = rf_classifier.predict(predData_df)

    diseasePrecautionIndex = symptomPrecautionDataset['Disease'].to_list().index(recommendedDisease[0])
    symptomPrecautions = symptomPrecautionDataset.iloc[diseasePrecautionIndex][1:].to_list()

    diseaseDescriptionIndex = symptomDescriptionDataset['Disease'].to_list().index(recommendedDisease[0])
    symptomDescriptions = symptomDescriptionDataset.iloc[diseaseDescriptionIndex][1:].to_list()

    print(recommendedDisease)
    print(symptomPrecautions)
    print(symptomDescriptions)

    response = {
        "recommendedDisease": recommendedDisease[0],
        "diseasePrecautions": symptomPrecautions,
        "diseaseDescription": symptomDescriptions
    }
    return response

