import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from feature_engine.selection import (
    DropDuplicateFeatures,
    DropConstantFeatures,
    DropDuplicateFeatures,
    DropCorrelatedFeatures,
    SmartCorrelatedSelection,
    SelectByShuffling,
    SelectBySingleFeaturePerformance,
    RecursiveFeatureElimination,
)
from sklearn.metrics import accuracy_score, f1_score,  classification_report, confusion_matrix
#### Data ingestion and investigation
df = pd.read_csv("adult11.csv")
print(df.head())
print(df.info())
print(df.columns)
print(df.describe())
print(df.nunique())
for col in df.select_dtypes(include="object"):
    print(col)
    print(df[col].unique())
print(df.isna().sum()) ## No na values in the dataset 
print((df == "?").sum())## missing values in workclass, occupation, native-country
df = df.replace("?", np.nan)
print(df.isna().sum())## missing values in workclass, occupation, native-country
print(df.duplicated().sum())
print(df[df.duplicated()])

#### Data cleaning
df = df.drop_duplicates()
print(df.duplicated().sum())
for col in df.columns:
    if (df[col].isna().sum() > 0):
        print(col)
        print(df[col].dtype)
### all three are objects: deciding on how to impute the missing values
imputer = SimpleImputer(strategy="most_frequent")
df[["workclass", "occupation", "native-country"]] = imputer.fit_transform(df[["workclass", "occupation", "native-country"]])
print(df.isna().sum()) ## no missing values after imputation
#### Checking for impossible numbers in the dataset
print(df[df["age"] < 0]) ## no impossible numbers in age: Empty dataframe
print(df[df["hours-per-week"] < 0]) ## no impossible numbers in hours-per-week: Empty dataframe
print(df["capital-gain"].min()) ## minimum value in capital-gain: 0
print(df["capital-loss"].min()) ## minimum value in capital-loss: 0
### No negative values in both capital-gain and capital-loss
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    print("\n", col)
    print(df[col].value_counts(dropna=False))
#### Columns look clean, no  need for ,strip()
print(pd.crosstab(df["education"], df["education-num"]))
#### Every number is with its corresponding education level
print(pd.crosstab(df["relationship"], df["gender"]))
#### Weird: there is a male who has a husband and 3 females who have a wife 
numerical_columns = df.select_dtypes(include="number").columns
for col in numerical_columns:
        Q1 = df[col].quantile(0.25)       # to see if there are outliers in the year,
        Q3 = df[col].quantile(0.75)          
        IQR = Q3 - Q1                       
        lower_bound = Q1 - 1.5 * IQR                   # any value below this is an outlier
        upper_bound = Q3 + 1.5 * IQR                   # any value above this is an outlier
        n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        print(f"{col}: found {n_outliers} outlier(s) -> bounds = [{lower_bound:.2f}, {upper_bound:.2f}]")    


#### Preprocessing
df.drop("education", axis=1, inplace=True) ## dropping education because it is redundant with education-num
df.drop("fnlwgt", axis=1, inplace=True) ## dropping fnlwgt because it is not useful for prediction
df["native-country"] = df["native-country"].apply(lambda x: ("United-States"if x == "United-States"
                                                             else "Other"if pd.notna(x)else np.nan))
df["capital-gain"] = np.log1p(df["capital-gain"])
df["capital-loss"] = np.log1p(df["capital-loss"])
X = df.drop("salary", axis=1)
y = df["salary"]
X_train, X_test, y_train, y_test = train_test_split(  X,   y,   test_size=0.2,   random_state=42,
    stratify=y
)
y_train = y_train.map({'>50K': 1, '<=50K': 0})
y_test = y_test.map({'>50K': 1, '<=50K': 0})
categorical_cols = X_train.select_dtypes(include="object").columns
numerical_cols = X_train.select_dtypes(include="number").columns
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_cat = encoder.fit_transform(X_train[categorical_cols])
X_test_cat = encoder.transform(X_test[categorical_cols])
scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[numerical_cols])
X_test_num = scaler.transform(X_test[numerical_cols])
X_train_processed = np.hstack([
    X_train_num,
    X_train_cat
])

X_test_processed = np.hstack([
    X_test_num,
    X_test_cat
])
pca = PCA(n_components=0.95)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_processed)
X_test_scaled = scaler.transform(X_test_processed)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("Original number of features:", X_train_processed.shape[1])
print("Features after PCA:", X_train_pca.shape[1])
print("Explained variance:", pca.explained_variance_ratio_.sum())

forest = RandomForestClassifier(n_estimators=300, max_depth = 10 ,class_weight="balanced", min_samples_leaf=2, random_state=42)
forest.fit(X_train_processed, y_train)
y_train_pred = forest.predict(X_train_processed)
y_test_proba = forest.predict_proba(X_test_processed)[:, 1]
threshold = 0.62
y_test_pred = (y_test_proba >= threshold).astype(int)
forest_f1_test = f1_score(y_test, y_test_pred)
forest_accuracy_test = accuracy_score(y_test, y_test_pred)
print("-" * 40)
print("Random Forest Classifier:")
print("F1 Score (Test):", forest_f1_test)
print("Accuracy (Test):", forest_accuracy_test)

cm = confusion_matrix(y_test, y_test_pred)

print(cm)
print(classification_report(y_test, y_test_pred))
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb.fit(X_train_processed, y_train)

y_test_pred = gb.predict(X_test_processed)

print(classification_report(y_test, y_test_pred))
print("F1:", f1_score(y_test, y_test_pred))
forest_pca = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

forest_pca.fit(X_train_pca, y_train)

y_pred = forest_pca.predict(X_test_pca)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
# svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
# svm.fit(X_train_scaled, y_train)
# y_pred = svm.predict(X_test_scaled)
# print("SVM classifier")
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("F1:", f1_score(y_test, y_pred))
lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

lr.fit(X_train_scaled, y_train)

y_pred = lr.predict(X_test_scaled)

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

tree = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)

tree.fit(X_train_processed, y_train)

y_pred = tree.predict(X_test_processed)

print("Decision Tree")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
nb = GaussianNB()

nb.fit(X_train_scaled, y_train)

y_pred = nb.predict(X_test_scaled)

print("Naive Bayes")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)

knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

print("KNN")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))