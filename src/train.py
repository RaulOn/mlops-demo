import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, required=True, help='Ruta a los datos')
    parser.add_argument('--model-output', type=str, required=True, help='Ruta de salida del modelo')
    args = parser.parse_args()

    # Cargar datos (ejemplo con Iris dataset)
    from sklearn.datasets import load_iris
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.DataFrame(iris.target, columns=['target'])

    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar modelo
    print("Entrenando modelo...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train.values.ravel())

    # Evaluar
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2f}")

    # Guardar modelo
    os.makedirs(args.model_output, exist_ok=True)
    model_path = os.path.join(args.model_output, 'model.pkl')
    joblib.dump(model, model_path)
    print(f"Modelo guardado en: {model_path}")

if __name__ == "__main__":
    main()