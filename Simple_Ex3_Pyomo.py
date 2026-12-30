
import pyomo.environ as pyo
import mydata 

model=pyo.AbstractModel()
model.N=pyo.Set()
model.M=pyo.Set()
model.c=pyo.Param(model.N)
model.a=pyo.Param(model.M,model.N)
model.b=pyo.Param(model.M)
model.x=pyo.Var(model.N,within=pyo.NonNegativeReals)
def obj_rule(model):
    return sum(model.c[i]*model.x[i] for i in model.N)
model.obj=pyo.Objective(rule=obj_rule)
def con_rule(model,m):
    return sum(model.a[m,i]*model.x[i] for i in model.N) >= model.b[m]
model.con=pyo.Constraint(model.M,rule=con_rule) 

for i in mydata.N:
    print(f"x[{i}] = {pyo.value(model.x[i]):.4f}")
print(f"Total cost = {pyo.value(model.obj):.4f}")