from collections import namedtuple
import math
import functools
import copy
from matplotlib import collections as mc
import numpy as np
import pprint
import matplotlib.pyplot as plt
import numpy as np
import xml.etree.ElementTree as et
Node = namedtuple('Node', ['id', 'x', 'y'])

# compute distance
@functools.lru_cache(maxsize=None)
def distance(v1, v2):
    return math.sqrt((v1.x - v2.x)**2+(v1.y - v2.y)**2)

# compute fitness
def fitness(vertices, dist, routes):
    sd = 0
    for route in routes:
        for x, y in zip(route, route[1:]):
            sd += dist(vertices[x], vertices[y])
        sd += dist(vertices[route[-1]], vertices[route[0]])
    return sd

# pheromone initizalization
def initialize_pheromone(N):
    return 0.01 * np.ones(shape=(N,N))

def update_pheromone(P, sols, fits, Q=100, rho=0.6):
    ph_update = np.zeros(shape=P.shape)
    for sol, f in zip(sols, fits):
        for route in sol:
            for x, y in zip(route, route[1:]):
                ph_update[x][y] += Q/f
            ph_update[route[-1]][route[0]] += Q/f
    
    return (1-rho)*P + ph_update    

# generate solution
def generate_solutions(vertices,demands,depot, max_capacity, P, dist, N, alpha=1, beta=3):
    
    # probability of selecting an edge (without scaling)
    def compute_prob(v1, v2):
        nu = 1 / dist(vertices[v1], vertices[v2])
        tau = P[v1, v2]
        ret = pow(tau, alpha) * pow(nu,beta)
        return ret if ret > 0.000001 else 0.000001

    V = P.shape[0]
    for i in range(N):
        remaining_demands = copy.deepcopy(demands)
        all_routes = []
        available_nodes = list(range(V))
        available_nodes.remove(depot)
        while available_nodes:
            route = [depot]
            capacity = max_capacity
            while capacity > 0 and available_nodes:
                probabilities = np.array([compute_prob(route[-1], n) for n in available_nodes])
                selected_node = np.random.choice(available_nodes, p=probabilities / sum(probabilities))
                if remaining_demands[selected_node] <= capacity:
                    route.append(selected_node)
                    available_nodes.remove(selected_node)
                    capacity -= remaining_demands[selected_node]
                else:
                    break
            route.append(depot)
            all_routes.append(route)
        yield all_routes

# main ACO function
def ant_solver(vertices,demands, depot, max_capacity, distance, ants=10, max_iter=3000, alpha=1, beta=3, Q=100, rho=0.8):
    P = initialize_pheromone(len(vertices))
    best_routes = None
    best_route_fitness = float('inf') 
    for it in range(max_iter):
        sols = list(generate_solutions(vertices,demands, depot, max_capacity, P, distance, ants, alpha=alpha, beta=beta))
        fits = list(map(lambda x: fitness(vertices, distance, x), sols))
        P = update_pheromone(P, sols, fits, Q=Q, rho=rho)
        
        for s, f in zip(sols, fits):
            if f < best_route_fitness:
                best_route_fitness = f
                best_routes = s
        
        print(f'{it:4}, {np.min(fits):.4f}, {np.mean(fits):.4f}, {np.max(fits):.4f}')

    return best_routes, P  


def load_xml(path):
    xml_tree = et.parse(path)
    xml_root = xml_tree.getroot()

    # Parse vehicle profile
    vehicle_profile = xml_root.find('.//vehicle_profile')
    max_capacity = int(float(vehicle_profile.find('capacity').text))
    
    # Parse nodes
    nodes = []
    depot_id = None
    for node in xml_root.findall('.//node'):
        node_id = int(node.get('id')) - 1
        x_coord = float(node.find('cx').text)
        y_coord = float(node.find('cy').text)
        nodes.append(Node(node_id, x_coord, y_coord))
        if node.get('type') == "0":
            depot_id = node_id
    
    # Parse demands
    demands = np.zeros(len(nodes), dtype=int)
    for request in xml_root.findall('.//request'):
        node_id = int(request.get('node')) - 1
        quantity = int(float(request.find('quantity').text))
        demands[node_id] = quantity
    
    return nodes, depot_id, demands, max_capacity


nodes, depot, demands, capacity = load_xml('./data/data_32.xml')

def visualize(nodes, pheromone_matrix, optimal_routes):
    lines = []
    colors = []
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes):
            lines.append([(node1.x, node1.y), (node2.x, node2.y)])
            colors.append(pheromone_matrix[i][j])

    lc = mc.LineCollection(lines, linewidths=np.array(colors))

    plt.figure(figsize=(12, 8))
    ax = plt.gca()
    ax.add_collection(lc)
    ax.autoscale()

    for route in optimal_routes:
        route_nodes = [nodes[i] for i in route]
        pprint.pprint(route_nodes)

    print('fitness', fitness(nodes, distance, optimal_routes))

    solution_lines = []
    for route in optimal_routes:
        for start, end in zip(route, route[1:]):
            solution_lines.append([(nodes[start].x, nodes[start].y), (nodes[end].x, nodes[end].y)])
        solution_lines.append([(nodes[route[-1]].x, nodes[route[-1]].y), (nodes[route[0]].x, nodes[route[0]].y)]) 
        
    sols_lc = mc.LineCollection(solution_lines, colors='red')
    ax.add_collection(sols_lc)

    # Plot the nodes as black points
    x_coords = [node.x for node in nodes]
    y_coords = [node.y for node in nodes]
    plt.scatter(x_coords, y_coords, color='black', zorder=5)

    plt.show()



nodes, depot, demands, capacity = load_xml('./data/data_422.xml')
optimal_routes, pheromone_levels = ant_solver(nodes, demands, depot, capacity, distance, ants=20, max_iter=2500, alpha=1, beta=3, Q=100, rho=0.6)
visualize(nodes, pheromone_levels, optimal_routes)
nodes, depot, demands, capacity = load_xml('./data/data_72.xml')
optimal_routes, pheromone_levels = ant_solver(nodes, demands, depot, capacity, distance, ants=30, max_iter=3000, alpha=1, beta=3, Q=100, rho=0.6)
visualize(nodes, pheromone_levels, optimal_routes)

nodes, depot, demands, capacity = load_xml('./data/data_32.xml')
optimal_routes, pheromone_levels = ant_solver(nodes, demands, depot, capacity, distance, ants=50, max_iter=4000, alpha=1, beta=3, Q=100, rho=0.6)
visualize(nodes, pheromone_levels, optimal_routes)


