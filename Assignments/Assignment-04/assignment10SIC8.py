import pandas as pd  
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
df = pd.read_csv(url,names = [ "Pregnancies", "Glucose", 
"BloodPressure", "SkinThickness", "Insulin", "BMI", 
"DiabetesPedigreeFunction", "Age", "Outcome"])
print(df.head())
print(df.info())
columns = ["Glucose","Insulin","BloodPressure","SkinThickness","BMI"]
print((df[columns]==0).sum())

# checked for duplicates and there aren't any
X = df.drop('Outcome',axis = 1)
Y = df["Outcome"]
X_Train, X_Test, Y_train, Y_Test = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)#stratify: to keep the proportion of outcome the same in both
# Split first then impute to prevent data leakage

# Ran into an issue, the imputer only replaces NAN not 0 values so we have to transform zeroes to NAN 

X_Train[columns] = X_Train[columns].replace(0, np.nan)
X_Test[columns] = X_Test[columns].replace(0, np.nan)


# imputation : Here we have to seperate 0 and 1 as if the median of the 0 answer is 100 and the median of 1 is 170, getting both medians would give us a median that isnt good for any of them
X_Train0 = X_Train[Y_train==0]
X_Train1 = X_Train[Y_train==1]
median0 = X_Train0[columns].median()
median1 = X_Train1[columns].median()
X_Train.loc[Y_train==1,columns] = ( X_Train.loc[Y_train == 1, columns].fillna(median1))
X_Train.loc[Y_train==0,columns] = (X_Train.loc[Y_train==0,columns].fillna(median0))

X_Test.loc[Y_Test==0,columns]= ( X_Test.loc[Y_Test == 0, columns].fillna(median0))
X_Test.loc[Y_Test==1,columns] = (X_Test.loc[Y_Test == 1, columns].fillna(median1))

# Scaling 
scaler =  StandardScaler()
X_train_scaled = scaler.fit_transform(X_Train)# is fitted using the training and then transofrmed the training
X_test_scaled = scaler.transform(X_Test)

# Logistic regression: 
alpha = 0.01
itrs= 1000
def segmoid(z):
    return 1/(1+np.exp(-z))
number_of_features = X_train_scaled.shape[1]
weights  = np.zeros(number_of_features)
bias  = 0
loss_at_everyitr = []
m = X_train_scaled.shape[0] # number of examples: rows
for i in range (itrs):
    z = np.dot(X_train_scaled,weights)+bias  # multiply every coefficient by weight
    y_prob = segmoid(z)
    loss = (-1/m) * np.sum(Y_train*np.log(y_prob)+(1-Y_train)*np.log(1-y_prob))
    loss_at_everyitr.append(loss)
    dw = (1/m) * np.dot(X_train_scaled.T,(y_prob-Y_train))
    db = (1/m) * np.sum(y_prob-Y_train)
    weights-= alpha*dw
    bias-= alpha*db

plt.plot(range(1, itrs + 1), loss_at_everyitr)
plt.xlabel("Iteration")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss")
plt.show()
z_test = np.dot(X_test_scaled, weights) + bias
y_prob_test = segmoid(z_test)


## KNN test on scaled data
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, Y_train)
y_pred_knn = knn.predict(X_test_scaled)
Accuracy = accuracy_score(Y_Test,y_pred_knn)
f1score = f1_score(Y_Test,y_pred_knn)
print(f"Accuracy of scalled: {Accuracy:.3f}, F1score: {f1score:.3f}")

## KNN test on raw data
knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_Train,Y_train)
y_pred_unscalled = knn_unscaled.predict(X_Test)
Accuracy_un = accuracy_score(Y_Test,y_pred_unscalled)
f1score_un = f1_score(Y_Test,y_pred_unscalled)
print(f"Accuracy of unscalled: {Accuracy_un:.3f}, F1score: {f1score_un:.3f}")

print(f"Difference in accuracy = {Accuracy-Accuracy_un:.3f}, difference in f1score = {f1score-f1score_un:.3f}")