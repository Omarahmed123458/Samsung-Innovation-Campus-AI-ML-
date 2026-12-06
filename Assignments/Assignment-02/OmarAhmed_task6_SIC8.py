import pandas as pd
from sklearn.impute import SimpleImputer
with open("used_cars_data.csv") as file:
    df = pd.read_csv(file)

    duplicates=df.duplicated().sum()

    missing_values=df.isnull().sum()

    numerical_cols = df.select_dtypes(include=['number']).columns  # Exclude 'S.No' from numerical columns
    object_cols = df.select_dtypes(include=['object']).columns

    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)       # to see if there are outliers in the year,
        Q3 = df[col].quantile(0.75)          
        IQR = Q3 - Q1                       
        lower_bound = Q1 - 1.5 * IQR                   # any value below this is an outlier
        upper_bound = Q3 + 1.5 * IQR                   # any value above this is an outlier
        n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        print(f"{col}: found {n_outliers} outlier(s) -> bounds = [{lower_bound:.2f}, {upper_bound:.2f}]")      

    num_imputer = SimpleImputer(strategy='median')
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])
    #df['S.No'] = SimpleImputer(strategy='mean').fit_transform(df[['S.No']])  # Impute 'S.No' separately
    df[object_cols] = cat_imputer.fit_transform(df[object_cols])

    hot_encoding_dummies=pd.get_dummies(df[object_cols], drop_first=True)
    df=pd.concat([df[numerical_cols], hot_encoding_dummies], axis=1)
    print("DataFrame shape after one-hot encoding:", df.shape)
    print("Number of missing values in each column:\n", missing_values)
    print("Number of duplicate rows:", duplicates)
    print("Data types of each column:\n", df.dtypes)
    print("numerical columns:\n", df.select_dtypes(include=['number']).columns)
    print("categorical columns:\n", df.select_dtypes(include=['object']).columns)
    print("Missing values per column after imputation:")
    print(df.isnull().sum())
    print("DataFrame shape after preprocessing:", df.shape)
    df.to_csv("cleaned_used_cars_data.csv", index=False)