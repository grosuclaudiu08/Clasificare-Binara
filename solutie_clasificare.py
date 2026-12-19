import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PowerTransformer, PolynomialFeatures
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")

# Citirea datelor
df_train = pd.read_csv("train.csv")
df_test = pd.read_csv("test.csv")

print("Train shape:", df_train.shape)
print("Test shape:", df_test.shape)

print("\nDistributie defect in train:")
print(df_train["defect"].value_counts())
procente_clase = df_train["defect"].value_counts(normalize=True) * 100
print(procente_clase.round(2))

test_ids = df_test["id"]
X = df_train.drop(columns=["id", "defect"])
y = df_train["defect"]
X_test = df_test.drop(columns=["id"])

num_cols = [
    "temperatura_c",
    "presiune_kpa",
    "vibratii_mm_s",
    "viteza_rpm",
    "umiditate_pct",
    "durata_ciclu_s",
    "curent_motor_a",
    "uzura_scula_um",
    "temperatura_ambientala_c",
    "consum_auxiliar_wh"
]
cat_cols = ["material", "linie_productie"]


# Impartirea in set de antrenare 80% si validare 20% inainte de preprocesare
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print("\nValori lipsa in X_train:")
missing_train = X_train.isnull().sum()
print(missing_train[missing_train > 0])

print("\nSkewness pe X_train:")
asimetrie = X_train[num_cols].skew()
print(asimetrie.round(3))

# Verificam importanta variabilelor pe X_train cu un Random Forest
pipe_check_num = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler())
])

pipe_check_cat = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
])

prep_check = ColumnTransformer([
    ("num", pipe_check_num, num_cols),
    ("cat", pipe_check_cat, cat_cols)
])

X_train_check = prep_check.fit_transform(X_train)

rf_check = RandomForestClassifier(n_estimators=100, random_state=42)
rf_check.fit(X_train_check, y_train)

feature_names = num_cols + ["material_M2", "material_M3", "linie_L2", "linie_L3", "linie_L4"]
scoruri_rf = rf_check.feature_importances_

importances = []
for i in range(len(feature_names)):
    importances.append((feature_names[i], scoruri_rf[i]))

importances.sort(key=lambda x: x[1], reverse=True)

print("\nImportanta coloanelor pe X_train:")
for col, val in importances:
    print(col, "->", round(val, 4))

# Preprocesarea datelor (pastram cele 7 coloane relevante si eliminam cele 5 de zgomot)
selected_num = [
    "temperatura_c",
    "presiune_kpa",
    "vibratii_mm_s",
    "viteza_rpm",
    "umiditate_pct",
    "durata_ciclu_s"
]
selected_cat = ["material"]

num_pipe = Pipeline([
    ("power", PowerTransformer(method="yeo-johnson")),
    ("imputer", KNNImputer(n_neighbors=15)),
    ("scaler", StandardScaler())
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, selected_num),
    ("cat", cat_pipe, selected_cat)
], remainder="drop")


# Selectarea modelului si a hiperparametrilor pe X_train
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# SVM polinomial de grad 3
svm_simplu = SVC(kernel="poly", degree=3, C=1.0, coef0=2.0, random_state=42)
svm_baseline = Pipeline([
    ("prep", preprocessor),
    ("svm", svm_simplu)
])

cv_baseline = cross_validate(svm_baseline, X_train, y_train, cv=kfold, scoring="accuracy")
medie_svm_simplu = cv_baseline["test_score"].mean()
print("\nScor mediu CV pe X_train SVM: ", round(medie_svm_simplu, 4))

# Termeni polinomiali + selectie L1 + VotingClassifier (SVM + LogisticRegression)
model_l1 = LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear", random_state=42)
selector_termeni = SelectFromModel(model_l1)

clf_svm = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
clf_lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42)

voting_clf = VotingClassifier(
    estimators=[
        ("svm", clf_svm),
        ("logreg", clf_lr)
    ],
    voting="soft"
)

model_pipe = Pipeline([
    ("prep", preprocessor),
    ("poly", PolynomialFeatures(degree=3, include_bias=False)),
    ("scaler_poly", StandardScaler()),
    ("selector", selector_termeni),
    ("clf", voting_clf)
])

param_grid = {
    "poly__degree": [2, 3],
    "selector__threshold": ["mean", "1.25*mean", "1.5*mean"],
    "clf__svm__C": [0.5, 1.0]
}

print("\nRuleaza GridSearchCV")
grid = GridSearchCV(
    model_pipe,
    param_grid=param_grid,
    cv=kfold,
    scoring="accuracy",
    n_jobs=1
)
grid.fit(X_train, y_train)

print("Parametri gasiti:", grid.best_params_)
print("Scor mediu CV pe X_train:", round(grid.best_score_, 4))


# Evaluare pe setul de validare 20% si cu 5-Fold Cross-Validation
best_model = grid.best_estimator_

masca_termeni = best_model.named_steps["selector"].get_support()
n_selected = masca_termeni.sum()
n_total = len(masca_termeni)
print("Termeni pastrati dupa selectie:", n_selected, "din", n_total)

y_pred_train = best_model.predict(X_train)
y_pred_val = best_model.predict(X_val)

acc_train = accuracy_score(y_train, y_pred_train)
acc_val = accuracy_score(y_val, y_pred_val)
cm = confusion_matrix(y_val, y_pred_val)

print("\nAcuratete train 80%:", round(acc_train * 100, 2), "%")
print("Acuratete validare 20%:", round(acc_val * 100, 2), "%")

print("\nMatrice de confuzie pe validare (0 = conforma, 1 = defecta):")
print(cm)

print("\nClassification report pe validare:")
print(classification_report(y_val, y_pred_val))

# Validare incrucisata 5-Fold pe tot train.csv
cv_results = cross_validate(
    best_model, X, y, cv=kfold, scoring="accuracy", return_train_score=True, n_jobs=1
)

train_mean = cv_results["train_score"].mean() * 100
train_std = cv_results["train_score"].std() * 100
val_mean = cv_results["test_score"].mean() * 100
val_std = cv_results["test_score"].std() * 100

scoruri_pliuri = []
for s in cv_results["test_score"]:
    scoruri_pliuri.append(round(float(s), 4))

print("Scoruri 5-Fold CV pe pliuri:", scoruri_pliuri)
print("Medie train CV:", round(train_mean, 2), "% +/-", round(train_std, 2), "%")
print("Medie validare CV:", round(val_mean, 2), "% +/-", round(val_std, 2), "%")


# Antrenare pe tot train.csv si salvare submission.csv
best_model.fit(X, y)
y_pred_test = best_model.predict(X_test)
y_pred_test = y_pred_test.astype(int)

submission = pd.DataFrame({
    "id": test_ids,
    "defect": y_pred_test
})
submission.to_csv("submission.csv", index=False)

print("\nS-a salvat submission.csv")
print(submission["defect"].value_counts())
