import pandas as pd
import kagglehub
import os
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

#Data Collection, Data Info

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
print("Path to dataset files:", path)

df=pd.read_csv(os.path.join(path,"creditcard.csv"))

print(df.shape)
print(df.head())

df.info()
print("******")
print(df.isnull().sum())
print("*********")
print(df['Class'].value_counts())

# plotting the data

#class distribution chart
sns.countplot(x='Class', data=df)
plt.title('Class Distribution (0:Non Fraud, 1: Fraud)')
plt.show()

#Amount Distribution (log scale , since its heavily skewed)
plt.figure(figsize=(12,10))
sns.histplot(df['Amount'], bins=50, log_scale=(False,True))
plt.title('Transaction Amount Distribution')
plt.show()

#correlation heatmap
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), cmap='coolwarm', center=0)
plt.title('Feature Correlation Heat map')
plt.show()

#Data Preparation (Scaling Train/Test Split)

scaler=StandardScaler()
df['Amount_Scaled']=scaler.fit_transform(df[['Amount']])
df['Time_Scaled']=scaler.fit_transform(df[['Time']])

#drop unscaled
df= df.drop(['Amount','Time'], axis=1)

X=df.drop(['Class'], axis=1)
y=df['Class']

X_train, X_test, y_train, y_test, = train_test_split(
    X,y, test_size=0.3, random_state=42, stratify=y
)

print(X_train.shape, X_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())



#Train with logistic Regression

log_reg=LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train,y_train)

#Predict

y_pred=log_reg.predict(X_test)
y_pred_proba=log_reg.predict_proba(X_test)[:,1]

#Evaluate

print("Confusion Matrix: ")
print(confusion_matrix(y_test,y_pred))

print("\nClassification Report: ")
print(classification_report(y_test,y_pred))

print("\n ROC-AUC report: ")
print(roc_auc_score(y_test, y_pred_proba))




#Under Sample the majority Class in training data
rus=RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus=rus.fit_resample(X_train, y_train)

print("Before UnderSampling: ",y_train.value_counts().to_dict())
print("\n After undersapling: ",y_train_rus.value_counts().to_dict())

# Retrain logistic regression on balanced data
log_reg_rus = LogisticRegression(max_iter=1000, random_state=42)
log_reg_rus.fit(X_train_rus, y_train_rus)

y_pred_rus = log_reg_rus.predict(X_test)
y_pred_proba_rus = log_reg_rus.predict_proba(X_test)[:, 1]

print("\nConfusion Matrix (Undersampling + LogReg):")
print(confusion_matrix(y_test, y_pred_rus))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rus))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba_rus))


#Over Sample the data (SMOTE)

smote=SMOTE(random_state=42)

X_train_smote,y_train_smote=smote.fit_resample(X_train,y_train)

print("Before Smote: ", y_train.value_counts().to_dict())
print("After Smote: ", y_train_smote.value_counts().to_dict())

#Retrain
log_reg_smote=LogisticRegression(max_iter=1000, random_state=42)
log_reg_smote.fit(X_train_smote,y_train_smote)

y_pred_smote=log_reg_smote.predict(X_test)
y_pred_proba_smote=log_reg_smote.predict_proba(X_test)[:,1]

print("\nConfusion Matrix (SMOTE + LogReg):")
print(confusion_matrix(y_test, y_pred_smote))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_smote))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba_smote))

#RandomForest

rf_smote=RandomForestClassifier(n_estimators=100,random_state=42, n_jobs=-1)
rf_smote.fit(X_train_smote,y_train_smote)

y_pred_rf=rf_smote.predict(X_test)
y_pred_proba_rf=rf_smote.predict_proba(X_test)[:,1]

print("Confusion Matrix (SMOTE + Random Forest):")
print(confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba_rf))

importances = pd.Series(rf_smote.feature_importances_, index=X_train.columns)
importances = importances.sort_values(ascending=False)

plt.figure(figsize=(10,6))
importances.head(10).plot(kind='barh')
plt.title('Top 10 Feature Importances (Random Forest)')
plt.gca().invert_yaxis()
plt.show()

print(importances.head(10))