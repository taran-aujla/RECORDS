#(a) WAP to make a data frame or 2D array by reading an image or .csv or .xls file having real data.

#(b) WAP to fetch the any two columns or rows or vice versa, to compute the L2 norm, orthogonality, and inner product.

#Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df= pd.read_csv('/content/drive/MyDrive/students.csv')

#a)--->
print("Original DataFrame:")
print(df)

arr = df.to_numpy()

print("\n2D Array:")
print(arr)

print("\nShape of Array:", arr.shape)

#b)--->
A = df["Maths"].to_numpy()
B = df["Physics"].to_numpy()

print("Vector A (Maths):", A)
print("Vector B (Physics):", B)

norm_A = np.linalg.norm(A)
norm_B = np.linalg.norm(B)

print("\nL2 Norm of A:", norm_A)
print("L2 Norm of B:", norm_B)

inner_product = np.dot(A, B)

print("\nInner Product:", inner_product)

if inner_product==0:
    print("Vectors are Orthogonal")
else:
    print("Vectors are NOT Orthogonal")


