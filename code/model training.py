
#GBR
X_train,X_test= train_test_split(X, test_size=0.2,random_state =7)
y_train,y_test = train_test_split(y, test_size=0.2,random_state =7)


from sklearn.preprocessing  import StandardScaler
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)
from sklearn.ensemble import GradientBoostingRegressor
gbrt = GradientBoostingRegressor(random_state=0,n_estimators=201,max_depth=3)
gbrt.fit(X_train_std, y_train)
y_train_pred = gbrt.predict(X_train_std)  
y_test_pred =gbrt.predict(X_test_std)
score=r2_score(y_test,y_test_pred)
MSE_train = mean_squared_error(y_train,y_train_pred) 
MSE_test = mean_squared_error(y_test,y_test_pred)
MAE_train = mean_absolute_error(y_train,y_train_pred) 
MAE_test= mean_absolute_error(y_test,y_test_pred)
print('MSE_train:',MSE_train,'\n','MSE_test',MSE_test) 
print('MAE_train:',MAE_train,'\n','MAE_test',MAE_test)
print("R^2_train:",r2_score(y_train,y_train_pred),'\n',"R^2_test1:",r2_score(y_test,y_test_pred))

###XGB

sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

import xgboost as xgb
model=xgb.XGBRegressor(n_estimators=20,max_depth =5,random_state =42)
model.fit(X_train_std,y_train)
y_train_pred = model.predict(X_train_std)
y_test_pred = model.predict(X_test_std)
y_train_pred = model.predict(X_train_std) 
y_test_pred= model.predict(X_test_std)   
MSE_train = mean_squared_error(y_train,y_train_pred) 
MSE_test = mean_squared_error(y_test,y_test_pred)
MAE_train = mean_absolute_error(y_train,y_train_pred) 
MAE_test= mean_absolute_error(y_test,y_test_pred)
print('MSE_train:',MSE_train,'\n','MSE_test',MSE_test) 
print('MAE_train:',MAE_train,'\n','MAE_test',MAE_test)
print("R^2_train:",r2_score(y_train,y_train_pred),'\n',"R^2_test1:",r2_score(y_test,y_test_pred))

###Adaboost

sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)
from sklearn.ensemble import AdaBoostRegressor
model= AdaBoostRegressor(n_estimators=11,random_state=6)
model.fit(X_train_std,y_train)
y_train_pred = model.predict(X_train_std) 
y_test_pred= model.predict(X_test_std)   
y_test2_pred= model.predict(X_test_std)  
MSE_train = mean_squared_error(y_train,y_train_pred) 
MSE_test = mean_squared_error(y_test,y_test_pred)
MAE_train = mean_absolute_error(y_train,y_train_pred) 
MAE_test= mean_absolute_error(y_test,y_test_pred)
print('MSE_train:',MSE_train,'\n','MSE_test',MSE_test) 
print('MAE_train:',MAE_train,'\n','MAE_test',MAE_test)
print("R^2_train:",r2_score(y_train,y_train_pred),'\n',"R^2_test1:",r2_score(y_test,y_test_pred),
      '\n',"R^2_test2:",r2_score(y_test,y_test_pred))

###DT
from sklearn.preprocessing  import StandardScaler
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)
tree = DecisionTreeRegressor(random_state=3,max_depth=9)
tree.fit(X_train_std,y_train)
y_train_pred= tree.predict(X_train_std)
y_test_pred = tree.predict(X_test_std)
MSE_train = mean_squared_error(y_train,y_train_pred) 
MSE_test = mean_squared_error(y_test,y_test_pred)
MAE_train = mean_absolute_error(y_train,y_train_pred) 
MAE_test= mean_absolute_error(y_test,y_test_pred)
print('MSE_train:',MSE_train,'\n','MSE_test',MSE_test) 
print('MAE_train:',MAE_train,'\n','MAE_test',MAE_test)
print("R^2_train:",r2_score(y_train,y_train_pred),'\n',"R^2_test1:",r2_score(y_test,y_test_pred))

####RF
from sklearn.preprocessing  import StandardScaler
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=10,max_depth=7,random_state=0,n_jobs=-1)#,min_samples_split=2,  max_features=20,
model.fit(X_train_std,y_train)
y_train_pred = model.predict(X_train_std)  
y_test_pred =model.predict(X_test_std)
MSE_train = mean_squared_error(y_train,y_train_pred) 
MSE_test = mean_squared_error(y_test,y_test_pred)
MAE_train = mean_absolute_error(y_train,y_train_pred) 
MAE_test= mean_absolute_error(y_test,y_test_pred)
print('MSE_train:',MSE_train,'\n','MSE_test',MSE_test) 
print('MAE_train:',MAE_train,'\n','MAE_test',MAE_test)
print("R^2_train:",r2_score(y_train,y_train_pred),'\n',"R^2_test1:",r2_score(y_test,y_test_pred))
