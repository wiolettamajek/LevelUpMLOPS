import argparse  # Do wczytywania argumentów z wiersza poleceń
import logging  # Do logowania postępów
import os

import joblib  # Do zapisywania modelu
import pandas as pd
from google.cloud import storage  # Do łączenia się z GCS
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ustawienie logowania, aby widzieć, co robi skrypt
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --- Główne funkcje ---

def load_data(gcs_path):
    """Wczytuje dane CSV bezpośrednio z GCS."""
    log.info(f"Wczytywanie danych z: {gcs_path}")
    # Pandas potrafi czytać bezpośrednio z GCS, jeśli podasz ścieżkę gs://
    # i masz zainstalowaną bibliotekę gcsfs
    df = pd.read_csv(gcs_path)
    return df

def build_pipeline():
    """Buduje pipeline scikit-learn do przetwarzania i trenowania."""
    
    # Definiujemy, które kolumny są numeryczne, a która kategoryczna
    # 'total_bedrooms' ma braki, 'ocean_proximity' to tekst
    numeric_features = [
        'longitude', 'latitude', 'housing_median_age', 'total_rooms',
        'total_bedrooms', 'population', 'households', 'median_income'
    ]
    categorical_features = ['ocean_proximity']

    # Tworzymy pipeline dla cech numerycznych:
    # 1. Uzupełnij braki (np. w 'total_bedrooms') medianą
    # 2. Wystandaryzuj wartości (przeskaluj)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Tworzymy pipeline dla cech kategorycznych:
    # 1. Zamień tekst na wektory 0/1 (One-Hot Encoding)
    # 2. handle_unknown='ignore' zignoruje nowe kategorie w przyszłości
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Łączymy oba transformery w jeden 'ColumnTransformer'
    # Określamy, który transformer ma być zastosowany do których kolumn
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Tworzymy finalny pipeline:
    # 1. Zastosuj 'preprocessor' (przetwarzanie danych)
    # 2. Wytrenuj model 'RandomForestRegressor'
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    
    return model_pipeline

def upload_to_gcs(local_path, gcs_path):
    """Wgrywa lokalny plik do GCS."""
    
    # Parsowanie ścieżki GCS na nazwę bucketa i nazwę pliku docelowego
    # np. gs://moj-bucket/foldery/model.joblib
    # bucket_name = 'moj-bucket'
    # blob_name = 'foldery/model.joblib'
    if not gcs_path.startswith('gs://'):
        raise ValueError("Ścieżka GCS musi zaczynać się od 'gs://'")
        
    path_parts = gcs_path.replace('gs://', '').split('/', 1)
    bucket_name = path_parts[0]
    blob_name = path_parts[1] if len(path_parts) > 1 else ''

    log.info(f"Wgrywanie pliku {local_path} do gs://{bucket_name}/{blob_name}")
    
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    
    blob.upload_from_filename(local_path)
    log.info("Wgrywanie zakończone.")

# --- Główna logika skryptu ---

def main(args):
    # 1. Wczytaj dane
    df = load_data(args.input_path)

    # 2. Podziel dane na cechy (X) i cel (y)
    # Naszym celem jest 'median_house_value'
    X = df.drop('median_house_value', axis=1)
    y = df['median_house_value']

    # 3. Podziel na zbiór treningowy i testowy
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    log.info(f"Podzielono dane: {len(X_train)} wierszy treningowych, {len(X_test)} testowych.")

    # 4. Zbuduj pipeline
    pipeline = build_pipeline()

    # 5. Trenuj model (cały pipeline)
    log.info("Rozpoczynanie treningu modelu...")
    pipeline.fit(X_train, y_train)
    log.info("Trening zakończony.")

    # 6. Oceń model (opcjonalnie, ale dobra praktyka)
    score = pipeline.score(X_test, y_test)
    log.info(f"Wynik R^2 na zbiorze testowym: {score:.4f}")

    # 7. Zapisz model lokalnie (tymczasowo)
    local_model_path = '/tmp/model.joblib'
    joblib.dump(pipeline, local_model_path)
    log.info(f"Model zapisany lokalnie w: {local_model_path}")

    # 8. Wgraj model do GCS
    upload_to_gcs(local_model_path, args.model_output_path)


if __name__ == '__main__':
    # Definiujemy argumenty, które skrypt musi przyjąć
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input-path',
        type=str,
        required=True,
        help='Ścieżka GCS do pliku housing.csv (np. gs://bucket/data/housing.csv)'
    )
    parser.add_argument(
        '--model-output-path',
        type=str,
        required=True,
        help='Ścieżka GCS, gdzie ma być zapisany model (np. gs://bucket/models/model.joblib)'
    )
    
    arguments = parser.parse_args()
    main(arguments)