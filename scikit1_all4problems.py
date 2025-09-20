# Description: This script demonstrates how to use linear regression with scikit-learn.
# These code snippeets are from .ipynb files 

# load the necessary libraries
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# create the dataset
# years_of_experience=[1, 2, 3, 4, 5] # this will give error: Expected 2D array, got 1D array instead
# years_of_experience=pd.DataFrame([1, 2, 3, 4, 5], columns=['years']) 
# another way is to use reshape
years_of_experience=np.array([1, 2, 3, 4, 5]).reshape(-1, 1) # -1 means to infer the number of rows, 1 means one column

salaries = [1000, 2000, 3000, 4000, 5000]

model = LinearRegression()

# fit the model
model.fit(years_of_experience, salaries)

# make predictions
years_to_predict = np.array([6, 7, 8]).reshape(-1, 1)  
predictions = model.predict(years_to_predict)

# print the predictions
for year, salary in zip(years_to_predict.flatten(), predictions):
    print(f"Predicted salary for {year} years of experience: {salary:.2f}")

# ====================================================

# label encoding

from sklearn.preprocessing import LabelEncoder

# create a sample dataset
categories = ['dog', 'cat', 'fish', 'dog']

# create a label encoder
label = LabelEncoder()
# fit the label encoder
numeric_categories = label.fit_transform(categories) #fit will learn the mapping and transform will transform the categories to numbers
# it can be done in two steps as well, .fit and the .transform

print(numeric_categories)

""""
# Notes:
- Output: array([1, 0, 2, 1]) 
- this is the output and it is lexicographically sorted
- dog -> 1, cat -> 0, fish -> 2

- if the categories = ['dog', 'cat', 'fish', 'Dog']
- output: array([2, 1, 3, 0])
- it is case senditive and capital letters are condsidered first
"""

# to get the original categories back
original_categories = label.inverse_transform(numeric_categories)
print(original_categories)

# =====================================================

# One-hot encoding

from sklearn.preprocessing import OneHotEncoder

# create a sample dataset
colors = np.array(['red', 'blue', 'green', 'red', 'blue']).reshape(-1,1)

# create a one-hot encoder
encoder = OneHotEncoder()
# fit the one-hot encoder and transform the data
encoded_colors = encoder.fit_transform(colors)
encoded_colors.toarray()

"""
# Output:
array([[0., 0., 1.],
       [1., 0., 0.],
       [0., 1., 0.],
       [0., 0., 1.],
       [1., 0., 0.]])

# Notes:
colors = [['red', 'blue', 'green', 'red', 'blue']] 
- creates a (1,5) matrix which is not the expected input for OneHotEncoder
colors = np.array(['red', 'blue', 'green', 'red', 'blue']).reshape(-1,1)
- creates a (5,1) matrix — a column vector which is the expected input for OneHotEncoder
"""

# =====================================================

df = pd.read_csv('Churn_Modelling.csv')
# display the first few rows of the dataset
df.head() # first 5 rows of the dataset

df.info() # information about the dataset, data types, and non-null counts: this is a clean dataset with no missing values

df['Age'][0] = None
df.isnull().any() # check for missing values in the dataset, now it will return True for Age column
# fill missing values with the mean of the column
df['Age'].fillna(df['Age'].mean(), inplace=True) 
# check again for missing values
df.isnull().any() # now it will return False for all columns


