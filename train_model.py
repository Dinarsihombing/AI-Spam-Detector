
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Membaca dataset
data = pd.read_csv("data/dataset_spam.csv")

X = data["pesan"]
y = data["label"]

print("JUMLAH DATA:", len(data))
print("\nDISTRIBUSI LABEL:")
print(y.value_counts())

# 2. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 3. Menyiapkan beberapa model
models = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

hasil_model = []

# 4. Training dan perbandingan model
for nama, algoritma in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("model", algoritma)
    ])

    pipeline.fit(X_train, y_train)

    # Evaluasi cross-validation pada data training
    skor_cv = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=3,
        scoring="f1_macro"
    ).mean()

    # Evaluasi pada data testing
    prediksi = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, prediksi)
    f1 = f1_score(y_test, prediksi, average="macro")

    hasil_model.append({
        "nama": nama,
        "pipeline": pipeline,
        "cv_score": skor_cv,
        "accuracy": accuracy,
        "f1": f1
    })

    print("\n==============================")
    print("MODEL:", nama)
    print("Cross Validation F1:", round(skor_cv, 3))
    print("Accuracy Testing:", round(accuracy * 100, 2), "%")
    print("F1-Score Testing:", round(f1, 3))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, prediksi))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, prediksi))

# 5. Memilih model berdasarkan Cross Validation
model_terbaik = max(
    hasil_model,
    key=lambda hasil: hasil["cv_score"]
)

# 6. Menyimpan model terbaik
joblib.dump(
    model_terbaik["pipeline"],
    "models/best_model.joblib"
)

print("\n==============================")
print("MODEL TERBAIK:", model_terbaik["nama"])
print("CV F1-SCORE:", round(model_terbaik["cv_score"], 3))
print("MODEL BERHASIL DISIMPAN!")
