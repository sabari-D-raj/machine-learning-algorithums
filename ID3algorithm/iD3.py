import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score ,precision_score

data=pd.read_csv("ID3algorithm/data.csv")
print(data)
la=LabelEncoder()
for col in ["Outlook" ,"Temperature", "Humidity"   , "Wind" ,"Play Tennis"]:
    data[col]=la.fit_transform(data[col].astype(str).str.strip())
x=data[["Outlook" ,"Temperature" ,"Humidity"   , "Wind"]]
y=data["Play Tennis"]
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
model=DecisionTreeClassifier(criterion='entropy',random_state=42)
model.fit(xtrain,ytrain)
y_pred=model.predict(xtest)
print("\n actualclass   predicated class")
for i in range(len(ytest)):
    actual="yes" if ytest.iloc[i]==1 else "No"
    predict="yes" if y_pred[i]==1 else "No"
    print(actual,"   " ,predict)
plt.figure(figsize=(12,8))
plot_tree(model,feature_names=["Outlook" ,"Temperature" ,"Humidity","Wind"],class_names=["No","yes"],filled=True)
plt.show()