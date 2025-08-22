# Importing neccessary Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Importing the dataset
dataset = pd.read_csv('heart.csv')
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

#Testing the dataset
#print(X)
#print(Y)

# Data Preprocessing
from sklearn.preprocessing import LabelEncoder
le1 = LabelEncoder()
le2 = LabelEncoder()
le6 = LabelEncoder()
le8 = LabelEncoder()
le10 = LabelEncoder()
X[:, 1] = le1.fit_transform(X[:, 1])
X[:, 2] = le2.fit_transform(X[:, 2])
X[:, 6] = le6.fit_transform(X[:, 6])
X[:, 8] = le8.fit_transform(X[:, 8])
X[:, 10] = le10.fit_transform(X[:, 10])

#Testing Preprocessing
#print(X)
#print(Y)

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 0)
#print(X_train)
#print(X_test)
#print(Y_train)
#print(Y_test)

#Scaling the dataset
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.fit_transform(X_test)
#print(X_test)

#Training Dataset
#Logistic Regression
from sklearn.linear_model import LogisticRegression
model_logistic = LogisticRegression()
model_logistic.fit(X_train, Y_train)

#SVM
from sklearn.svm import SVC
model_svm = SVC()
model_svm.fit(X_train, Y_train)

#Kneighbors
from sklearn.neighbors import KNeighborsClassifier
model_kneighbors = KNeighborsClassifier(n_neighbors = 8)
model_kneighbors.fit(X_train, Y_train)

#Decision Tree
from sklearn.tree import DecisionTreeClassifier
model_tree = DecisionTreeClassifier()
model_tree.fit(X_train, Y_train)

#Random Forest
from sklearn.ensemble import RandomForestClassifier
model_random = RandomForestClassifier(n_estimators = 200)
model_random.fit(X_train, Y_train)

#XGBoost
from xgboost import XGBClassifier
model_xg = XGBClassifier()
model_xg.fit(X_train, Y_train)

#Predicted Values
Y_pred_logistic = model_logistic.predict(X_test)
Y_pred_svm = model_svm.predict(X_test)
Y_pred_kneighbors = model_kneighbors.predict(X_test)
Y_pred_tree = model_tree.predict(X_test)
Y_pred_random = model_random.predict(X_test)
Y_pred_xg = model_xg.predict(X_test)

#Testing Accuracy
from sklearn.metrics import accuracy_score
Logistic_Acc = accuracy_score(Y_test, Y_pred_logistic) #Comparing the predicted value with the actual value
SVM_Acc = accuracy_score(Y_test,Y_pred_svm)
KNeighbors_Acc = accuracy_score(Y_test,Y_pred_kneighbors)
DecTree_Acc = accuracy_score(Y_test,Y_pred_tree)
Random_Acc = accuracy_score(Y_test,Y_pred_random)
Xg_Acc = accuracy_score(Y_test,Y_pred_xg)

'''
print(Logistic_Acc) #0.8369565217391305 accuracy
print(SVM_Acc) # 0.8641304347826086
print(KNeighbors_Acc) # 0.8478260869565217
print(DecTree_Acc) # 0.7336956521739131
print(Random_Acc) # 0.842391304347826
print(Xg_Acc) # 0.7119565217391305
'''

#Plotting Accuracy 

plt.figure(figsize=(12,6))
plt.bar("Logistic Regression", Logistic_Acc, width=0.5)
plt.bar("KNeighbors", KNeighbors_Acc, width=0.5)
plt.bar("Support Vector Machine", SVM_Acc, width=0.5)
plt.bar("Decision Tree", DecTree_Acc, width=0.5)
plt.bar("Random Forest", Random_Acc, width=0.5)
plt.bar("XGBoost", Xg_Acc, width=0.5)
plt.xlabel('Machine Learning Algorithm')
plt.ylabel('Accuracy')
#plt.show()

#Single Prediction
# Age=50,sex=0(F),chestpain=0(ASY),RestingBP=105,cholestrol=250,FastingBS=1,RestingECG=(ST)2,MaxHR=175,ExerciseAngina=1(Y),oldpeak=1.9,ST_Slope=(Down) 0

result = model_svm.predict(sc.transform([[50,0,1,140,290,0,0,160,1,1,1]]))
if result == [0]:
    print("Person Does Not Have Heart Disease")
else:
    print("Person Has Heart Disease")
