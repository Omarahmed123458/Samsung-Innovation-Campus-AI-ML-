import numpy as np
import pandas as pd
A = np.array([4.2,1,0.87,3.9])
B = np.array([3.8, 1, 0.91, 4.1])
M1 = np.array([[1, 2, 3],
               [4, 5, 6]]) # 2x3
M2 = np.array([[7, 8]
              ,[9, 10]
              ,[11, 12]])#3x2
dot_productAB = np.dot(A,B)
dot_product = A@B
print(dot_productAB-dot_product) # should be zero

Norm_A = np.linalg.norm(A)
Norm_B=np.linalg.norm(B)
print(f"Norm of A: {Norm_A}")
print(f"Norm of B: {Norm_B}")

first_product = M1@M2
second_product = M2@M1
print(first_product.shape) # Answer is 2x2
print(second_product.shape)# Answe is 3x3
# This happens because matrix multiplication yields a matrix of size of the rows of the first multiplied num and the columns of the second multiplied num 
# 3x1 @ 1x3 will yield : 3x3 however 1x3 @ 3x1 will yield 1x1 which is a num

M1_transpose = M1.T
square_matrix = M1@M1_transpose
print(square_matrix.shape)

##################################################################################################################################
R = np.array([ [5, 0, 3, 1],
 [4, 0, 0, 1],
 [1, 1, 0, 5]])

one_hot_encoding = pd.get_dummies(['Electronics', 'Fashion', 'Home', 'Electronics'])
print(one_hot_encoding)
one_hot_encoding2 = np.eye(3)#because there are only 3 unique
print(one_hot_encoding2)

W = np.array([
    [0.8, 0.2],
    [0.3, 0.9],
    [0.7, 0.4],
    [0.5, 0.6]
]) # 4x2

multiplication = R@W
print(multiplication)
print(multiplication.shape)
def top_userby_dimension(scores,dim_index):
    return np.argmax(scores[:,dim_index])
print(top_userby_dimension(multiplication,0))
print(top_userby_dimension(multiplication,1))

###############################################################
X = np.array([
    [1, 0.10, 2],
    [1, 0.25, 5],
    [1, 0.05, 1],
    [1, 0.40, 8]
])
Y = np.array([[120],[340],[90],[510]])
xt = X.T
XTX = xt @ X
Determinant = np.linalg.det(XTX)
condition_num = np.linalg.cond(XTX)
print("Normal XTX: ",XTX)
print(Determinant," ",condition_num)

B1 = np.linalg.inv(XTX) @ X.T @ Y
B2 = np.linalg.solve(XTX, X.T @ Y)
print(B1, B2)


X_bad = np.column_stack((X,X[:,1]*100))
print(X_bad)
XtX_bad = X_bad.T @ X_bad
det_bad = np.linalg.det(XtX_bad)
cond_bad = np.linalg.cond(XtX_bad)
print("Modified X^T X:")
print(XtX_bad)
print("Determinant:", det_bad)
print("Condition number:", cond_bad)