if False:
    from ortools.linear_solver import pywraplp  
    solver = pywraplp.Solver.CreateSolver('GLOP') 
    x = solver.NumVar(0,10,'x')
    y = solver.NumVar(0,10,'y')
    solver.Add(-x+2*y<=8)
    solver.Add(2*x+y<=14)
    solver.Add(2*x-y<=10)
    solver.Maximize(x+y)
    result=solver.Solve()
    print('x =', x.solution_value())
    print('y =', y.solution_value())

    import pyomo.environ as pyo
    from pyomo.environ import *
    from pyomo.opt import SolverFactory

    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0,20))
    model.y = pyo.Var(bounds=(0,10))
    x=model.x 
    y=model.y
    model.Constraint1 = pyo.Constraint(expr= -x+ 2*y <= 8)
    model.Constraint2 = pyo.Constraint(expr= 2*x + y <= 14)
    model.Constraint3 = pyo.Constraint(expr= 2*x - y <= 10)

    model.Objective = pyo.Objective(expr= x + y, sense=maximize)

    opt = pyo.SolverFactory('glpk', executable=r"C:\Users\LeticiaSeguradoUgido\Miniconda3\Library\bin\glpsol.exe")
    opt.solve(model)
    model.pprint()

    x_value = pyo.value(x)
    y_value = pyo.value(y)
    print('x =', x_value)
    print('y =', y_value)


import pyomo.environ as pyo
from pyomo.environ import *
from pyomo.opt import SolverFactory

model = pyo.ConcreteModel()
model.x = pyo.Var()
model.y = pyo.Var()
x=model.x 
y=model.y
model.Constraint1 = pyo.Constraint(expr= x + y <= 8)
model.Constraint2 = pyo.Constraint(expr= 8*x + 3*y >= -24)
model.Constraint3 = pyo.Constraint(expr= -6*x + 8*y <= 48)
model.Constraint4 = pyo.Constraint(expr= 3*x + 5*y <= 15)
model.Constraint5 = pyo.Constraint(expr= x <= 3)
model.Constraint6 = pyo.Constraint(expr= y >= 0)

model.Objective = pyo.Objective(expr= -4*x - 2*y, sense=minimize)

opt = pyo.SolverFactory('cbc', executable=r"C:\Users\LeticiaSeguradoUgido\Miniconda3\Library\bin\cbc.exe")
opt.solve(model)
model.pprint()

x_value = pyo.value(x)
y_value = pyo.value(y)
print('x =', x_value)
print('y =', y_value)