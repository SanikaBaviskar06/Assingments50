import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def main():

    # Step 1: Load Dataset

    data = load_breast_cancer()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    Y = data.target

    print("Dataset Shape:", X.shape)
    print("Features:", X.shape[1])
    print(X.head())

    # Step 2: Check Missing Values

    print("Missing Values:")
    print(X.isnull().sum().sum())

    # Step 3: Split Dataset
    
    X_train, X_test, Y_train, Y_test = train_test_split (
        X, Y, test_size=0.2, random_state=42
    )

    # Step 4: Feature Scaling

    scaler = StandardScaler()


    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Step 5: Train Model

    model = LogisticRegression()
    model.fit(X_train, Y_train)

    # Step 6: Prediction

    Y_pred = model.predict(X_test)

    # Step 7: Evaluation

    print("Accuracy:", accuracy_score(Y_test, Y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, Y_pred))

    print("Classification Report:")
    print(classification_report(Y_test, Y_pred))

if __name__ == "__main__":
    main()