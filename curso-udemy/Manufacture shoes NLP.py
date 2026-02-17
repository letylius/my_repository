
import pyomo.environ as pyo
from pyomo.environ import *
from pyomo.opt import SolverFactory
import subprocess

# Crear modelo
model = pyo.ConcreteModel()
model.c = pyo.Var(range(1,4))
model.n = pyo.Var(range(1,4), within=Integers, bounds=(0,1000))
c = model.c
n = model.n

# Restricciones
model.Constraint1 = pyo.Constraint(expr= c[1] == 0.01*n[1]**2 + 2*n[1])
model.Constraint2 = pyo.Constraint(expr= c[2] == 6*n[2])
model.Constraint3 = pyo.Constraint(expr= c[3] == 7*n[3])
model.Constraint4 = pyo.Constraint(expr= pyo.summation(n) == 2100)

# Función objetivo
model.Objective = pyo.Objective(expr= pyo.summation(c), sense=minimize)

# Guardar modelo y resolver con Gurobi
model.write('modelo.lp', io_options={'symbolic_solver_labels': True})
subprocess.run([r'C:\gurobi1300\win64\bin\gurobi_cl.exe', 'ResultFile=solucion.sol', 'modelo.lp'])

# Leer solución
sol_data = {}
with open('solucion.sol', 'r') as f:
    for line in f:
        if not line.startswith('#'):
            parts = line.split()
            if len(parts) >= 2:
                sol_data[parts[0]] = float(parts[1])

# Mostrar resultados
print("\n===RESULTADOS===")
print('n[1] =', sol_data.get('n(1)', 0))
print('n[2] =', sol_data.get('n(2)', 0))
print('n[3] =', sol_data.get('n(3)', 0))
print('c[1] =', sol_data.get('c(1)', 0))
print('c[2] =', sol_data.get('c(2)', 0))
print('c[3] =', sol_data.get('c(3)', 0))
print('Costo Total =', sol_data.get('c(1)', 0) + sol_data.get('c(2)', 0) + sol_data.get('c(3)', 0))
    
