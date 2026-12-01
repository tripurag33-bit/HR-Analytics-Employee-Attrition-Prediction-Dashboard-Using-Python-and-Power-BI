import pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay

df=pd.read_csv('HR_Employee_Attrition_Synthetic.csv')
print(df.head()); print(df.info()); print(df.isna().sum())
X=df.drop(columns=['EmployeeID','Attrition']); y=(df.Attrition=='Yes').astype(int)
cat=X.select_dtypes(include='object').columns.tolist()
num=X.select_dtypes(exclude='object').columns.tolist()
prep=ColumnTransformer([
 ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
 ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
model=Pipeline([('prep',prep),('rf',RandomForestClassifier(n_estimators=180,max_depth=8,min_samples_leaf=4,class_weight='balanced',random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
print(classification_report(yte,pred)); print('ROC-AUC:',roc_auc_score(yte,prob))
sns.countplot(data=df,x='Attrition'); plt.title('Attrition distribution'); plt.tight_layout(); plt.savefig('attrition_distribution.png'); plt.show()
sns.countplot(data=df,x='Department',hue='Attrition'); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig('department_attrition.png'); plt.show()
sns.heatmap(confusion_matrix(yte,pred),annot=True,fmt='d',cmap='Blues'); plt.title('Confusion matrix'); plt.tight_layout(); plt.savefig('confusion_matrix.png'); plt.show()
RocCurveDisplay.from_predictions(yte,prob); plt.title('ROC curve'); plt.tight_layout(); plt.savefig('roc_curve.png'); plt.show()
joblib.dump(model,'hr_attrition_pipeline.joblib')
