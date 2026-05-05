from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pandas as pd


df = pd.read_csv("newSample.csv");
y = df["Disease"]
X = df.drop(columns=["Disease"])

X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LogisticRegression(max_iter=1000);
model.fit(X_train,Y_train);

predictions = model.predict(X_test)
print("Accuracy: ",accuracy_score(Y_test,predictions))

