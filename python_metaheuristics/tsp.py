import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import random

class TSP:

    def __init__(self, datafile):
        """Se crean las estructuras de datos para guardar la información del archivo."""
        self.cities = pd.read_csv(datafile,index_col = "city")
        self.size = len(self.cities)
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
        return sum([self.distances[route[index]][route[(index+1) % self.size]] for index in range(self.size)])
    
    def check_restrictions(self, route):
        #Rest 1: solo tenemos un punto de partida
        #Rest 2: solo tenemos un punto de llegada
        #Rest 3: Un solo lazo cerrado
        if len(route) == len(set(route)) == self.size:
            return True
        else:
            return False
        
    #Dibuja el plot de la ruta utilizando matplotlib
    def plot_route(self, title, route):
        figure = plt.figure()
        figure.suptitle(title)

        """posiciones por eje para la ruta que se va a dibujar,
           se puede acceder al dataframe de forma personalizada con una lista"""
        x=list(self.cities["x"][route])
        y=list(self.cities["y"][route])
        x.append(self.cities["x"][route[0]])
        y.append(self.cities["y"][route[0]])

        plt.plot(x, y, ':g')
        plt.plot(x, y, 'ob')
        plt.show()

if __name__ == "__main__":
    my_tsp = TSP("tsp_problem_examples/cities_22.csv")
    
    tsp_route = list(range(1,my_tsp.size+1))
    print(tsp_route)

    random.shuffle(tsp_route)
    tsp_route_cost = my_tsp.calculate_route_cost(tsp_route)
    print(tsp_route_cost)
    tsp_route_is_valid = my_tsp.check_restrictions(tsp_route)
    print(tsp_route_is_valid)
    my_tsp.plot_route("TSP Test" + f"(cost = {tsp_route_cost})", tsp_route)
