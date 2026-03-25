import numpy as np
import random
import datetime
import os
# params
cx_pb = 0.7
mut_pb=1
per_bit_pb = 0.2
max_gen = 150
pop_size = 6000

# the name of the file to be loaded (without .txt)
fileName = "input_100"

seed = np.random.randint(1, 1001)
np.random.seed(seed)
random.seed(seed)
def random_population(pop_size, ind_size):
    pop_size = pop_size
    pop = []
    for _ in range(pop_size):
        ind = np.array([0]*ind_size)
        i = 0
        
        while (np.sum(ind*objects[:,1]) <= capacity and i < ind_size):
            ind[i] = 0 if random.random() < 0.5 else 1
            i+=1
        if (i < ind_size):
            ind[i-1] = 0
        pop.append(ind)
    
    return pop

import copy
# roulette selection
def selection(pop, fit, N=pop_size):
    return copy.deepcopy(random.choices(pop, weights=fit, k=N)) # make a deep copy so that
                                                                # we have unique indivduals
# tournament selection
def selection2(population: list,fitness: list) -> list:
    parents = []
    indexes = random.sample(range(0, len(population)), 4)

    # tournament between first and second
    if fitness[indexes[0]] > fitness[indexes[1]]:
        parents.append(population[indexes[0]])
    else:
        parents.append(population[indexes[1]])
    
    # tournament between third and fourth
    if fitness[indexes[2]] > fitness[indexes[3]]:
        parents.append(population[indexes[2]])
    else:
        parents.append(population[indexes[3]])

    return parents


def crossover(pop, cx_pb = 0.8):
    new_pop = []
    for i in range(len(pop)//2):
        
        o1 = copy.deepcopy(pop[2*i])
        o2 = copy.deepcopy(pop[2*i + 1])
        
        if random.random() < cx_pb: # crossover probability
            point = random.randrange(0, len(o1))
            o2_start = o2[:point]
            o2[:point] = o1[:point]
            o1[:point] = o2_start[:]
        
        new_pop.append(o1)
        new_pop.append(o2)
    
    return new_pop

def mutation(pop, mut_pb = 0.1, per_bit_pb = 0.2,max_index=1,ind_size=1):
    new_pop = []
    for ind in pop:
        o = copy.deepcopy(ind)
        if random.random() < mut_pb: # mutation probability
            indices = np.random.randint(0, ind_size, max_index)
            for i in indices:
                o[i] = 1-o[i] if random.random() < per_bit_pb else o[i]
                currSum = np.sum(o*objects[:, 1])
                if i < len(o) and currSum > capacity:
                    o[i] = 0
        new_pop.append(o)
    
    return new_pop



def evolution(pop_size, ind_size, max_gen, fitness, cx_pb = 0.8, mut_pb=0.1, per_bit_pb = 0.2):
    bestPriceEver = 0 
    bestEntityEver = 0
    max_index = ind_size//10
    population = random_population(pop_size, ind_size)
    log = []
    for i in range(max_gen):
        print('generation:',i+1,end =" ")
        fit = [fitness(ind) for ind in population]
        maxFit = max(fit)
        print("the best fitness in generation:", maxFit)
        log.append(maxFit)
        entity = population[np.argmax(fit)]
        price = np.sum(entity*objects[:,0])

        if (np.sum(entity*objects[:,1]) <= capacity):
            if (price > bestPriceEver):
                bestPriceEver = price
                bestEntityEver = entity
        next_gen = []
        while len(next_gen) < len(population):
            # we run selection and get parents
            parents = selection2(population,fit)
            next_gen.extend(parents)
        
        offspring = crossover(next_gen, cx_pb)
        offspring = mutation(offspring, mut_pb, per_bit_pb,max_index,ind_size)
        population = offspring[:] # shallow copy
    
    fit = list(map(fitness, population))
    return population, log,bestPriceEver, bestEntityEver



with open(fileName + ".txt") as f:
    lines = f.readlines()
    lineSplit = lines[0].split(" ")
    amount, capacity = int(lineSplit[0]),int(lineSplit[1])
    lines = lines[1:]
    objects = np.zeros((amount,2))
    x = 0
    for line in lines:
        lineSplit = line.split(" ")
        objects[x][0],objects[x][1] = int(lineSplit[0]),int(lineSplit[1])
        x+=1


def fitness(entity):
    weightObj = np.sum(entity*objects[:, 1])
    if weightObj > capacity:
        return 1/(weightObj)
    price = np.sum(entity*objects[:,0])
    return price

pop, log,bestPriceEver,bestEntityEver = evolution(pop_size,amount, max_gen,fitness,cx_pb, mut_pb, per_bit_pb)

print('best fitness: ', fitness(bestEntityEver))
print('best price: ', np.sum(bestPriceEver))
print('best weight: ', np.sum(bestEntityEver*objects[:,1]))
print('capacity: ',capacity)

os.makedirs("log", exist_ok=True)
sumPrice = str(np.sum(bestPriceEver))
f = open("log/" + fileName + "_"+sumPrice+"_"+str(seed)+ "_" + datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"), "w")
f.write('sum of prices: ' + sumPrice + "\n")
f.write('sum of weights: ' + str(np.sum(bestEntityEver*objects[:,1])) + "\n")
prices = bestEntityEver*objects[:,0]
weights = bestEntityEver*objects[:,1]
for i in range(0,len(prices)):
    if (prices[i] != 0):
        f.write(str(prices[i]) + " " + str(weights[i]) + "\n")
f.close()

import matplotlib.pyplot as plt
plt.plot(log)
plt.ylabel('Fitness')
plt.xlabel('Generation')
plt.show()
