"""cities = estructrura de datos que guarda la información de las ciudades, se carga desde un archivo 
csv utilizando pandas
size = número de ciudades (nodos), se obtiene a partir del número de filas del dataframe
distances = matriz de distancias, sólo se calcula una vez
fleet_size = tamaño de la flota (núm de vehículos)
capacity = capacidad máxima por vehículo

calculate_routes_cost() = calcula el coste de todas las rutas consultando la matriz de distancias
plot_routes = dibuja la ruta utilizando matplotlib
check_constraints() = verifica que se cumplan las restricciones del problema"""

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import itertools

class VRP:

    def __init__(self, datafile, fleet_size, capacity):
        """Se crean las estructuras de datos para guardar la información del archivo."""
        self.cities = pd.read_csv(datafile,index_col = "city")
        self.size = len(self.cities)

        self.fleet_size = fleet_size
        self.capacity = capacity
        self.colors = [np.random.rand(3) for i in range (fleet_size)]
        """Se genear una matriz de distancias para solamente tener que consultarla en el algoritmo del calculo de costes"""
        def calculate_distances(self):
            """lambda es una fución anónima que se usa para definir funciones pequeñas de una sola línea
            equivale a usar la palabra reservada "def" y no es necesario darle un nombre"""
            distance = lambda row1, row2: np.linalg.norm(row1 - row2)

            """DataFrame.apply() se usa para aplicar una función a lo largo de un eje del DataFrame (filas o columnas).
            en este caso aplicaremos un doble apply(), el primero calcula la norma entre un renglon especifico y los demás renglones,
            el segundo apply() recorre el reglon especifico sobre todos los renglones, así que el restulado final es una matrix n x n"""
            self.distances = self.cities.apply(lambda row1: self.cities.apply(lambda row2: distance(row1, row2), axis=1), axis=1)

        calculate_distances(self)

    def calculate_route_cost(self, route):
        return sum([self.distances[route[index]][route[(index+1) % len(route)]] for index in range(len(route))])
    
    def check_restrictions(self, route, fleet_size, capacity):
        #Rest 1: constrain capacidad
        accumulated_capacity_per_vehicle = 0
        zero_counter = 0
        for city in route:
            if city == 0:
                zero_counter += 1
                accumulated_capacity_per_vehicle = 0
            else:
                accumulated_capacity_per_vehicle += self.cities.loc[city].at["demand"]
                if accumulated_capacity_per_vehicle > capacity:
                    return False
        #Rest 2: Constraints de repeticion
        if not len(route) - (zero_counter - 1) == len(set(route)) == self.size:
            return False
        #Rest 3: Constraint de número de vehículos
        if fleet_size < zero_counter - 1:
            return False
        
        return True
    
    def plot_routes(self, title, route,fleet_size):
        figure = plt.figure()
        figure.suptitle(title)

        tours = [list(group) for key,group in itertools.groupby(route, lambda x: x == 0) if key==False]
        for tour in tours:
            tour.insert(0,0)
            tour.append(0)

        for color, tour in zip(self.colors, tours):
            x=list(self.cities["x"][tour])
            y=list(self.cities["y"][tour])
            plt.plot(x, y, color=color)
            plt.plot(x, y, 'ob')
            
            for i in range(len(tour)):
                plt.text(x[i]+0.3,y[i],f"{tour[i]}", horizontalalignment='left', verticalalignment='center')

        plt.show()
       

if __name__ == "__main__":

    num_vehicles = 5
    vehicle_capacity = 80
    my_vrp = VRP("VRP_problem/cities_24.csv",num_vehicles,vehicle_capacity)
    
    vrp_heuristic_solution = []
    accumulated_capacity_per_vehicle = 0
    used_vehicles = 0

    for city in range(my_vrp.size):
        city_demand = my_vrp.cities.loc[city].at["demand"]
        if accumulated_capacity_per_vehicle + city_demand >= my_vrp.capacity:
            accumulated_capacity_per_vehicle = 0
            used_vehicles += 1
            vrp_heuristic_solution.append(0)
        accumulated_capacity_per_vehicle += city_demand
        vrp_heuristic_solution.append(city)
    vrp_heuristic_solution.append(0)
    used_vehicles += 1
    while (used_vehicles < my_vrp.fleet_size):
        vrp_heuristic_solution.append(0)
        used_vehicles += 1

    print(vrp_heuristic_solution)
    print(used_vehicles)

    vrp_heuristic_solution_cost = my_vrp.calculate_route_cost(vrp_heuristic_solution)
    print(vrp_heuristic_solution_cost)

    vrp_heuristic_solution_valid = my_vrp.check_restrictions(vrp_heuristic_solution, num_vehicles, vehicle_capacity)
    print(vrp_heuristic_solution_valid)
    my_vrp.plot_routes("VRP test" + f"(cost = {vrp_heuristic_solution_cost})", vrp_heuristic_solution, num_vehicles)