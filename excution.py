import joblib as jb
import pandas as pd
import os
import cv2

data=pd.read_csv(r"C:\Users\Shreya Yadav\python\English_characters\english.csv")
main_folder_path = r"C:\Users\Shreya Yadav\python\English_characters"
X=data['image']
image = []
original_img = []
for i in range(0, len(X)):
    image_path = str(X[i])
    path = os.path.join(main_folder_path, image_path)
    img = cv2.imread(path)
    original_img.append(img)
    img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (32, 32)) 
    img=img.flatten()
    image.append(img)
print("loop end")

model=jb.load("character_model.pkl")
sample_image=image[1]
sample_output=model.predict([sample_image])
print(sample_output)
    
cv2.imshow("image",original_img[1])
cv2.waitKey(0)