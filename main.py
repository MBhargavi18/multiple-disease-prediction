import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
diadata=pd.read_csv(r"C:\Users\harim\Downloads\diabetes.csv")
diadata.head()
Xd = diadata.drop(columns='Outcome', axis=1)
Yd= diadata['Outcome']

Xd_train,Xd_test,Yd_train,Yd_test=train_test_split(Xd,Yd,test_size=0.2,stratify=Yd,random_state=42)
dscaler = StandardScaler()

Xd_train = dscaler.fit_transform(Xd_train)
Xd_test = dscaler.transform(Xd_test)
modelran=RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_split=5,min_samples_leaf=2,random_state=42)
modelran.fit(Xd_train,Yd_train)
y_predran=modelran.predict(Xd_test)
accuracyd=accuracy_score(Yd_test,y_predran)
print("Accuracy:", accuracyd)

parkdata=pd.read_csv(r"C:\Users\harim\Downloads\Parkinsons_disease_dataset.csv")
Xp= parkdata.drop(columns=['name', 'status'], axis=1)
Yp = parkdata['status']


Xp_train,Xp_test,Yp_train,Yp_test=train_test_split(Xp,Yp,test_size=0.2,stratify=Yp,random_state=42)
pscaler = StandardScaler()

Xp_train = pscaler.fit_transform(Xp_train)
Xp_test = pscaler.transform(Xp_test)

modelpar=RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_split=5,min_samples_leaf=2,random_state=42)
modelpar.fit(Xp_train,Yp_train)
y_predpar=modelpar.predict(Xp_test)
accuracyd=accuracy_score(Yp_test,y_predpar)
print("Accuracy:", accuracyd)

heartdata = pd.read_csv(r"C:\Users\harim\Downloads\heart.csv")

Xh = heartdata.drop(columns='target', axis=1)
Yh = heartdata['target']
Xh_train, Xh_test, Yh_train, Yh_test = train_test_split(
    Xh,
    Yh,
    test_size=0.2,
    stratify=Yh,
    random_state=42
)
hscaler = StandardScaler()

Xh_train = hscaler.fit_transform(Xh_train)
Xh_test = hscaler.transform(Xh_test)
modelh=RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_split=5,min_samples_leaf=2,random_state=42)
modelh.fit(Xh_train,Yh_train)
y_predh=modelh.predict(Xh_test)
accuracyd=accuracy_score(Yh_test,y_predh)
print("Accuracy:", accuracyd)



import pickle

pickle.dump(modelran, open('diabetes_model.sav', 'wb'))
pickle.dump(dscaler, open('diabetes_scaler.sav', 'wb'))
pickle.dump(modelpar, open('parkinsons_model.sav', 'wb'))
pickle.dump(pscaler, open('parkinsons_scaler.sav', 'wb'))
pickle.dump(modelh, open('heart_model.sav', 'wb'))
pickle.dump(hscaler, open('heart_scaler.sav', 'wb'))



# print(diadata.columns)
# print(parkdata.columns)
# print(heartdata.columns)
# modellog=LogisticRegression(max_iter=1000)
# modellog.fit(Xd_train,Yd_train)
# y_predlog=modellog.predict(Xd_test)
# accuracylog=accuracy_score(Yd_test,y_predlog)
# print("Accuracy:", accuracylog)
#
#
# models=SVC(kernel='linear')
# models.fit(Xd_train,Yd_train)
# y_preds=models.predict(Xd_test)
# accuracys=accuracy_score(Yd_test,y_preds)
# print("Accuracy:", accuracys)
