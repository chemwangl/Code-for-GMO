import pandas as pd
atomic_weights = {
    'Mg': 24.305, 'Al': 26.982, 'Zn': 65.38, 'Y': 88.906, 'Zr': 91.224,
    'Ca': 40.078, 'Mn': 54.938, 'Li': 6.941, 'Sn': 118.71, 'Nd': 144.24,
    'Gd': 157.25, 'La': 138.91, 'Si': 28.086, 'Sm': 150.36, 'Ce': 140.12,
    'Er': 167.26, 'Cu': 63.546, 'Sr': 87.62, 'Bi': 208.98, 'Sb': 121.76,
    'Pb': 207.2, 'Ni': 58.693, 'Fe': 55.845
}

input_file = "data.xlsx"   
output_file = "output_at.xlsx"
df =X
elements = list(atomic_weights.keys())
df = df[elements]
wt_norm = df.div(df.sum(axis=1), axis=0) * 100
moles = wt_norm.copy()
for elem in elements:
    moles[elem] = wt_norm[elem] / atomic_weights[elem]
at_percent = moles.div(moles.sum(axis=1), axis=0) * 100
X= at_percent 
at_percent.to_excel(output_file, index=False)
