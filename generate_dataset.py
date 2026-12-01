import numpy as np, pandas as pd
rng=np.random.default_rng(42); n=1000
age=rng.integers(21,61,n)
dept=rng.choice(['Sales','R&D','HR','Finance','IT','Operations'],n)
overtime=rng.choice(['Yes','No'],n,p=[.30,.70])
sat=rng.integers(1,6,n)
tenure=np.clip(rng.gamma(2.3,2,n),.2,25).round(1)
income=np.clip(rng.normal(6200,1900,n),1800,18000).round().astype(int)
logit=-2.2+1.0*(overtime=='Yes')+.35*(sat<=2)-.06*tenure
attr=rng.random(n)<1/(1+np.exp(-logit))
df=pd.DataFrame({'EmployeeID':[f'EMP{i:04}' for i in range(1,n+1)],'Age':age,'Department':dept,'OverTime':overtime,'JobSatisfaction':sat,'YearsAtCompany':tenure,'MonthlyIncome':income,'Attrition':np.where(attr,'Yes','No')})
df.to_csv('HR_Employee_Attrition_Synthetic.csv',index=False)
print('Saved 1,000 simulated employee records.')
