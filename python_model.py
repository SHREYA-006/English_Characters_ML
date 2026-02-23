import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import os
import cv2

# data=pd.read_csv(r"C:\Users\Shreya Yadav\python\Sign Language\sign_mnist_train.csv")
# # print(data.columns)
# X = data.drop('label', axis= 1)
# Y = data['label']
# 
# # model_LR=LinearRegression()
# # model_LR.fit(X,Y)
# # outcome_predicted=model_LR.predict(X)
# # from sklearn.metrics import r2_score
# # accuracy_LR=r2_score(Y,outcome_predicted)
# # print("accuracy of LR=",accuracy_LR)
# 
# model_KNN=KNeighborsClassifier(n_neighbors=1)
# model_KNN.fit(X,Y)
# output=model_KNN.predict(X)
# accuracy=accuracy_score(Y,output)
# print("accuracy of KNN=",accuracy)
# 
# test_data=pd.read_csv(r"C:\Users\Shreya Yadav\python\Sign Language\sign_mnist_test.csv")
# X_test_data=test_data.drop('label',axis=1)
# X_test_data_row=X_test_data.iloc[1]
# test_output=model_KNN.predict([X_test_data_row])
# print(test_output)
# 
# plt.plot(X,Y)
# plt.show()

data=pd.read_csv(r"C:\Users\Shreya Yadav\python\English_characters\english.csv")
main_folder_path = r"C:\Users\Shreya Yadav\python\English_characters"
print(data.columns)
X=data['image']
Y=data['label']
image = []
label = []
for i in range(0, len(X)):
    image_path = str(X[i])
    image_label = str(Y[i])
    path = os.path.join(main_folder_path, image_path)
    img = cv2.imread(path)
    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (32, 32)) 
    img=img.flatten()
    image.append(img)
    label.append(image_label)
print("loop end")
model=KNeighborsClassifier(n_neighbors=1)
model.fit(image,label)
output=model.predict(image)
accuracy=accuracy_score(label,output)
print("accuracy of KNN=",accuracy)

import joblib as jb
jb.dump(model,"character_model.pkl")
print("model saved successfully")


