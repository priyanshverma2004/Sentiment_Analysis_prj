# ===============================
# 1️⃣ Import Libraries
# ===============================
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix
)

# ===============================
# 2️⃣ Load Dataset
# ===============================
df = pd.read_csv("sentiment_dataset_1000.csv")

print("Dataset Preview:")
print(df.head())

# Features and Target
X = df["text"]
y = df["sentiment"]

# ===============================
# 3️⃣ Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # keeps positive/negative balance
)

# ===============================
# 4️⃣ Create Models Using Pipeline
# ===============================

# 🔹 Logistic Regression Model
lr_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression())
])

# 🔹 Naive Bayes Model
nb_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", MultinomialNB())
])

# ===============================
# 5️⃣ Train Models
# ===============================
lr_model.fit(X_train, y_train)
nb_model.fit(X_train, y_train)

# ===============================
# 6️⃣ Predictions
# ===============================
lr_pred = lr_model.predict(X_test)
nb_pred = nb_model.predict(X_test)

# ===============================
# 7️⃣ Evaluation
# ===============================

print("\n===== Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print(confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

print("\n===== Naive Bayes =====")
print("Accuracy:", accuracy_score(y_test, nb_pred))
print(confusion_matrix(y_test, nb_pred))
print(classification_report(y_test, nb_pred))

# ===============================
# 8️⃣ Save Best Model
# ===============================

# Compare accuracy
lr_acc = accuracy_score(y_test, lr_pred)
nb_acc = accuracy_score(y_test, nb_pred)

if lr_acc >= nb_acc:
    joblib.dump(lr_model, "sentiment_model.pkl")
    print("\n✅ Logistic Regression saved as best model.")
else:
    joblib.dump(nb_model, "sentiment_model.pkl")
    print("\n✅ Naive Bayes saved as best model.")
