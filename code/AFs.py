import pandas as pd
import numpy as np
df=pd.read_excel('data.xlsx',sheet_name='Sheet6')

X=df.iloc[:,:28]
X
df1=pd.read_excel('PRO.xlsx')
df1=df1.iloc[:,1:]
df= df[(df['E corr (V)'] != 0) ]
X=df.iloc[:,1:24]
X1 = np.dot(X, df1)/100
column_names1 = df1.columns.tolist()
X1=pd.DataFrame(X1,columns=column_names1)
X2=pd.DataFrame(X2,columns=column_names1)
X1.columns = [ col for col in X1.columns+'-1']
X1
X2 = [] 
for i in range(len(X)):  
    f1=np.square(df1-pd.DataFrame(np.tile(X1.iloc[i,],(23,1)),columns=column_names1))    
    value = np.dot(X.iloc[i, :], f1.values)/100 # Ensure f1 is converted to a numpy array   
    X2.append(value)
X2 = np.array(X2)
X2=pd.DataFrame(X2,columns=column_names1)
X2.columns = [ col for col in X2.columns+'-2']
X2
X1=pd.concat([X1,X2],axis=1)
