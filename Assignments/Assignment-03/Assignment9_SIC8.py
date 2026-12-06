import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import StandardScaler
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

discount = np.array( [2, 5, 8, 10, 15, 18, 22, 25, 30, 35] )
sales_array = np.array([105, 130, 158, 172, 210, 235, 268, 290, 325, 355])
w = 0
b = 0
sales = w*discount + b
initial_loss_function = np.mean((sales - sales_array)**2) # mean squared error
learning_Rate = 0.001
iterations = 10000
for i in range(iterations):
    sales = w*discount +b
    loss_function = np.mean((sales - sales_array)**2)
    w_gradient = np.mean(2*discount*(sales - sales_array)) ## derivative of loss function to get loss with respect to w 
    b_gradient = np.mean(2*(sales - sales_array))## derivative of loss function to get loss with respect to b
    w = w - learning_Rate * w_gradient 
    b = b - learning_Rate * b_gradient
print("The final value of w is: ", w)
print("The final value of b is: ", b)
print("The final value of loss function is: ", loss_function)
print("The initial value of loss function is: ", initial_loss_function)
print("-----------------------------------------------------------------------")
## I tried 1000 iterations and the loss function was 824.53 and was continuing to decrease, so i increased the number of iterations to 10000 
# The loss function now has reached convergence so this is the minimum point or the local minima of the loss function. The final value of loss function is 14.2925 
# As iterations proceed, the loss function decreases in value and the values of w and b are updated to minimize the loss function.
#  The final values of w and b represent the optimal parameters for the linear regression model that best fits the given sales data based on the discount values.

X = discount.reshape(-1, 1) # to change to 2d matrix so we tell the model that these are 10 samples of 1 feature
Y = sales_array.reshape(-1, 1) # to change to 2d matrix so we tell the model that these are 10 samples of 1 feature
model = linear_model.LinearRegression() # create a linear regression model
model.fit(X, Y) # fit the model to the data
print("The final value of w is: ", model.coef_[0][0])
print("The final value of b is: ", model.intercept_[0])
print("-----------------------------------------------------------------------")

## The values of w and b obtained from linear regression model are the same as the values obtained from gradient descent.
#  This shows that both methods are effective in finding the optimal parameters for linear regression.
degress = [1,2,4,9]
for i in degress:
    poly = PolynomialFeatures(degree=i, include_bias=False)
    X_poly = poly.fit_transform(X)
    model = linear_model.LinearRegression()
    model.fit(X_poly, Y)
    mae = mean_absolute_error(Y, model.predict(X_poly))
    mse = mean_squared_error(Y, model.predict(X_poly))
    rmse = np.sqrt(mse)
    r2 = r2_score(Y, model.predict(X_poly))
    print("For degree ", i, " the metrics are: ")
    print("The final value of w for degree ", i, " is: ", model.coef_[0][0])
    print("The final value of b for degree ", i, " is: ", model.intercept_[0])
    metrics_list = [mae, mse, rmse, r2]
    df = pd.DataFrame(metrics_list, index=['MAE', 'MSE', 'RMSE', 'R2'], columns=['Metrics'])
    print(df)
    print("-----------------------------------------------------------------------")

# Analysis of the metrics: 
# Using Degree of 1 (Linear Regression) gives a relatively low mean absolute error (MAE) and a high MSE value, however has approximately 1 R2 value, which is explain by underfitting of data as it assumes the relationship to be only linear and cannot catch the bending that happens
# Using Degree of 2 (Quadratic Regression) gives a lower MAE and MSE value, and a higher R2 value, which indicates that the model is able to capture the non-linear relationship in the data better than linear regression.
# Using Degree of 4 (Quartic Regression) gives a relatively lower MAE and a high MSE value, and an approximately 1 R2 value, which indicates that the model captures the nonlinear relationship worse than the quadratic which is explained by overfitting and catches noise along with the points
# Using Degree of 9 (Nonic Regression) gives a relatively high MAE and a very high MSE value, and an 0.89 R2 value, which indicates that the model captures the nonlinear relationship worse than the quadratic and 4 degrees which is explained by overfitting by catching noise along with the points

X_Train, X_Test = discount[:7].reshape(-1, 1), discount[7:].reshape(-1, 1)
Y_Train, Y_Test = sales_array[:7].reshape(-1, 1), sales_array[7:].reshape(-1, 1)
poly9 = PolynomialFeatures(degree=9, include_bias=False)
# With a real large dataset we would use train_test_split from sklearn to split the data into training and testing sets, but since we have a small dataset we will manually split it into training and testing sets.
X_Train_poly9 = poly9.fit_transform(X_Train)
X_Test_poly9 = poly9.transform(X_Test)
scaler = StandardScaler()
X_Train_scaled = scaler.fit_transform(X_Train_poly9)
X_Test_scaled = scaler.transform(X_Test_poly9)
alpha_values = [0.1,1,10]
results = []
for alpha in alpha_values:
    ridge = linear_model.Ridge(alpha=alpha)
    ridge.fit(X_Train_scaled, Y_Train)
    Y_train_pred = ridge.predict(X_Train_scaled)
    Y_test_pred = ridge.predict(X_Test_scaled)
    results.append({
    "mae_train" : mean_absolute_error(Y_Train, Y_train_pred),
    "mse_train" : mean_squared_error(Y_Train, Y_train_pred),
    "rmse_train" : np.sqrt(mean_squared_error(Y_Train, Y_train_pred)),
    "r2_train" : r2_score(Y_Train, Y_train_pred),
    "mae_test" : mean_absolute_error(Y_Test, Y_test_pred),
    "mse_test" : mean_squared_error(Y_Test, Y_test_pred) ,
    "rmse_test" : np.sqrt(mean_squared_error(Y_Test, Y_test_pred)),
    "r2_test" : r2_score(Y_Test, Y_test_pred)})
    df_3 = pd.DataFrame(results)
print(df_3)
# Based on the results, a penalty/alpha of 0.1 gives the best result, meaning a small penalty to only make the model regulate every time will give good results
# However increasing the penalty to 1 made the model create more errors, forcing the model more into being unfitted as it is minimizing coefficients, so a lower penalty is needed
# Increasing the penalty to 10 made the model decrease the coefficients so that the errors are very large, as the mse of the test case is more than 300000, which tells us
# that the model is underfitting a lot of points so the errors are so high
# the test errors are significantly larger than the training as there are only 7 data points given to train, and the polynomial function is to 9 degree so the model memorized a hard curve
# so when it applied it to the test, they were off by a lot 
#--------------------#
## Based on all of these insights, i would recommend a Degree 2 polynomial regression with easy regularization of 0.1 alpha, which would give the best results
# This is based on the fact that, any degree above 2 gives overfitting of data and below it is slightly underfitting
# also any alpha above 0.1 was a very harsh penalty that made the model minimize the coeffecints too much causing underfitting
# Final answer: Degree2, ridge regularization alpha = 0.1

# --------------------
# Shap Addition
shap_model = make_pipeline(
    PolynomialFeatures(degree = 2, include_bias=False),
    StandardScaler(),
    linear_model.Ridge(alpha = 0.1)
)
shap_model.fit(X,Y)
def predict_sales(discounts):
    discounts  = np.asarray(discounts).reshape(-1,1)
    return shap_model.predict(discounts)
explainer  = shap.Explainer(predict_sales, X, feature_names = ["discount"])
shap_values = explainer(X)
index = 7
prediction = predict_sales(X[index:index+1][0])
print(prediction )
shap.plots.waterfall(shap_values[index])
plt.show()