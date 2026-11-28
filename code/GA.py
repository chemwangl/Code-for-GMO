###############
import pandas as pd
import numpy as np
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.termination import get_termination
from pymoo.operators.mutation.pm import PM
from joblib import dump, load
import mggan
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
# Load the dataset and extract element and process names.
element_names = pd.read_excel('output_at.xlsx').columns.values[:]
#process_names = pd.read_excel('e1.xlsx').columns.values[24:28]
dataset_df = pd.read_excel('output_at.xlsx')
data_np = dataset_df.to_numpy()
df1=pd.read_excel('PRO.xlsx')
# Normalize features of the alloys.
comp_data = data_np[:, :].astype(float)
comp_min = np.min(comp_data, axis=0)
comp_max = np.max(comp_data, axis=0)

feature_names = dataset_df.columns.values[:]

# Load pretrained GAN generator.
generator = mggan.Generator()
generator.load_state_dict(torch.load('generator_net_Mg_gp.pt'))
generator.eval()

# Load pretrained regression models for mechanical properties.
HV_regressor = joblib.load('xgbhv.joblib')
HV_regressor  = HV_regressor['model']
ECORR_regressor = joblib.load('gbrecorr.joblib')
ECORR_regressor = ECORR_regressor['model']
class AlloyOptimizationProblem(Problem):
    def __init__(self):
       
        super().__init__(n_var=10, n_obj=2, xl=-3, xu=3)

        self.fixed_features = np.array([0.613])

    def _evaluate(self, x, out, *args, **kwargs):
        x_tensor = torch.tensor(x, dtype=torch.float32)

        with torch.no_grad():
            fake_alloys = generator(x_tensor).numpy()
        fake_alloys = fake_alloys * comp_max  + comp_min
        fake_alloys[:, :23] = fake_alloys[:, :23]*100 / np.sum(fake_alloys[:, :23], axis=1).reshape((-1, 1))
        X=pd.DataFrame(fake_alloys)
        #X = X.to_numpy()
        print(X)
        df1 = pd.read_excel('PRO.xlsx')
        df1=df1.iloc[:,1:]
        X1 = np.dot(X, df1)/100
        column_names1 = df1.columns.tolist()
        X1=pd.DataFrame(X1,columns=column_names1)
        #X2=pd.DataFrame(X2,columns=column_names1)
        X1.columns = [ col for col in X1.columns+'-1']
        X1
        X2 = []  
        for i in range(len(X)):
            
            f1=np.square(df1-pd.DataFrame(np.tile(X1.iloc[i,],(23,1)),columns=column_names1))  
           
            value = np.dot(X.iloc[i, :], f1.values) # Ensure f1 is converted to a numpy array
            
            X2.append(value) 
        # Convert X3 to a numpy array if needed
        X2 = np.array(X2)/100
        X2=pd.DataFrame(X2,columns=column_names1)
        X2.columns = [ col for col in X2.columns+'-2']
        X2
        
        Xall=pd.concat([X1,X2],axis=1)
        print(Xall)
        t1=['AF9-2', 'AF23-1']
       
        t2=['AF13-2', 'AF26-2', 'AF7-2', 'AF57-2']


        f1input=Xall[t1].values
        f2input=Xall[t2].values
        pipe1 = joblib.load('xgbhv.joblib')

        sc = pipe1['scaler']
        f1input = sc.transform(f1input)
        pipe2 = joblib.load('gbrecorr.joblib')
        sc = pipe2['scaler']
        f2input = np.column_stack((f2input,np.tile(self.fixed_features, (fake_alloys.shape[0], 1))))
        f2input = sc.transform(f2input)

        f1 =  -HV_regressor.predict(f1input)
        f2 = - ECORR_regressor.predict(f2input)
        out["F"] = np.column_stack([f1, f2 ])

problem = AlloyOptimizationProblem()
algorithm = NSGA2(pop_size=400, mutation=PM(prob=0.2, eta=20))
termination = get_termination("n_gen", 100)

# Run the optimization.
res = minimize(problem,
               algorithm,
               termination,
               pf=problem.pareto_front(), save_history=True,
               seed=1,
               verbose=False)
import NSGA2Post as post

NSGA2Post = post.NSGA2_post(X = res.X, F = res.F, history = res.history, HvDisplay='show') # 初始

date_hv = NSGA2Post.Hypervolume() 

NSGA2Post.ParetoDisplay()
# Convert the optimal solutions to actual alloy compositions using the GAN.
result_tensor = torch.tensor(res.X, dtype=torch.float32)
from pymoo.core.population import Population
all_pop = Population()

for algorithm in res.history:
    all_pop = Population.merge(all_pop, algorithm.off)
df = pd.DataFrame(all_pop.get("X"), columns=[f"X{i+1}" for i in range(problem.n_var)])
df.to_excel('proto.xlsx')

with torch.no_grad():
    optimal_alloys = generator(result_tensor).numpy()
optimal_alloys = optimal_alloys * comp_max + comp_min
optimal_alloys[:, :23] = optimal_alloys[:, :23]*100 / np.sum(optimal_alloys[:, :23], axis=1).reshape((-1, 1))
print("Shape of optimal_alloys:", optimal_alloys.shape)
# Extract names and processing methods for the optimal alloys.
alloy_names = []
for i in range(optimal_alloys.shape[0]):
    composition = optimal_alloys[i, :]
    comp_string = ''
    for j in range(len(composition)):
        if composition[j] > 0.00000000000001:
            comp_string += element_names[j] + str(round(composition[j], 4))
    alloy_names.append(comp_string)

fixed_features1 = np.array([0.613])

df1 = pd.read_excel('PRO.xlsx')
X=pd.DataFrame(optimal_alloys)
df1 = df1.iloc[:, 1:]
X1 = np.dot(X, df1)/100
column_names1 = df1.columns.tolist()

column_names1 = df1.columns.tolist()
X1=pd.DataFrame(X1,columns=column_names1)
X1.columns = [ col for col in X1.columns+'-1']
X1
X2 = []  # Initialize X3 as an empty list
for i in range(len(X)):
    
    f1=np.square(df1-pd.DataFrame(np.tile(X1.iloc[i,],(23,1)),columns=column_names1))  
    
    value = np.dot(X.iloc[i, :], f1.values) # Ensure f1 is converted to a numpy array
       X2.append(value)
X2 = np.array(X2)/100
X2=pd.DataFrame(X2,columns=column_names1)
X2.columns = [ col for col in X2.columns+'-2']
X2

Xall=pd.concat([X1,X2],axis=1)
t1=['AF9-2', 'AF23-1']
       
t2=['AF13-2', 'AF26-2', 'AF7-2', 'AF57-2']

f1input=Xall[t1].values
f2input=Xall[t2].values

pipe1 = joblib.load('xgbhv.joblib')

sc = pipe1['scaler']
f11input = sc.transform(f1input)

pipe2 = joblib.load('gbrecorr.joblib')
sc = pipe2['scaler']

f2input = np.column_stack((f2input,np.tile(fixed_features1, (optimal_alloys.shape[0], 1))))
f22input = sc.transform(f2input)


property_array = np.zeros((optimal_alloys.shape[0], 2))
property_array[:, 0] = HV_regressor.predict(f11input)
property_array[:, 1] = Ecorr_regressor.predict(f22input)

formula_df = pd.DataFrame(alloy_names, columns=['Composition'])
property_df = pd.DataFrame(property_array, columns=['hv', 'ecorr'])
feature_df = pd.DataFrame(optimal_alloys, columns=list(feature_names))
output_df = pd.concat([formula_df, property_df, feature_df], axis=1)

output_df = pd.concat([formula_df, property_df, feature_df], axis=1)
date_hv=pd.DataFrame(date_hv)
