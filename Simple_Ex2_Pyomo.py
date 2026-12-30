import pyomo.environ as pyo 
import mydata 
model=pyo.ConcreteModel() 

model.x=pyo.Var(mydata.N,within=pyo.NonNegativeReals) 
def obj_rule(model):
    return sum(mydata.c[i]*model.x[i]for i in mydata.N)
model.obj = pyo.Objective(rule=obj_rule) 

def con_rule(model,m):
    return sum(mydata.a[m,i]*model.x[i]for i in mydata.N)\
        >=mydata.b[m]
model.con=pyo.Constraint(mydata.M,rule=con_rule) 
solver = pyo.SolverFactory('gurobi')
results = solver.solve(model, tee=True)

for i in mydata.N:
    print(f"x[{i}] = {pyo.value(model.x[i]):.4f}")
print(f"Total cost = {pyo.value(model.obj):.4f}")