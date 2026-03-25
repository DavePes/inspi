import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from gymnasium.wrappers.rendering import RecordVideo

class NeuralNet:
    def __init__(self, population_size, mutation_rate,mutation_per_weight, crossover_rate, elite_size, tournament_size,alpha,beta,seed):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_per_weight = mutation_per_weight
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        self.population = []
        self.alpha = alpha
        self.beta = beta
        np.random.seed(seed)

    def initialize_population(self, network_shape):
        self.population = [self.create_network(network_shape) for _ in range(self.population_size)]
        
    def activation(self,x):
        return 1 / (1 + np.exp(-x))
    
    def create_network(self, network_shape):
        network = []
        for x, y in zip(network_shape[:-1], network_shape[1:]):
            layer = np.random.randn(y, x)
            network.append(layer)
        return network

    def mutate(self, network):
        if (np.random.rand() < self.mutation_rate):
            for layer in network:
                    # Create a mask to determine which elements to mutate
                    mask = np.random.rand(*layer.shape) < self.mutation_per_weight
                    # Generate random Gaussian values with the same shape as the mask
                    mutations = np.random.randn(*layer.shape) * 0.01
                    # Apply mutations only where the mask is True
                    layer += mutations*mask

    def crossover(self, parent1, parent2):
        child = []
        for p1_layer, p2_layer in zip(parent1, parent2):
            shape_y, shape_x = p1_layer.shape
            mask = np.random.rand(shape_y, shape_x) < self.crossover_rate
            child_layer = np.where(mask, p1_layer, p2_layer)
            child.append(child_layer)
        return child

    def select_elite(self, fitness_scores):
        elite_indices = np.argsort(fitness_scores)[-self.elite_size:]
        elite_population = [self.population[index] for index in elite_indices]
        return elite_population

    def tournament_selection(self, fitness_scores):
        tournament_indices = np.random.choice(range(self.population_size), self.tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_index = tournament_indices[np.argmax(tournament_fitness)]
        return self.population[winner_index]

    def evolve(self, fitness_scores):
        elites = self.select_elite(fitness_scores)
        new_population = elites.copy()  
        while len(new_population) < self.population_size:
            parent1 = self.tournament_selection(fitness_scores)
            parent2 = self.tournament_selection(fitness_scores)
            parent3 = self.tournament_selection(fitness_scores)
            child = self.crossover(parent1, parent2)
            new_parent3 = parent3.copy()
            self.mutate(new_parent3)
            self.mutate(child)
            new_population.append(new_parent3)
            new_population.append(child)
        
        self.population = new_population

    def forward(self, network, observation):
        output = np.array(observation).reshape(-1, 1)
        for layer in network:
            output = self.activation(np.dot(layer, output))
        return output
    def fitness(self, network, env,episodes,max_episode_length):
        total_reward = 0
        for _ in range(episodes):
            observation, _ = env.reset()
            done = False
            for t in range(max_episode_length):
                position = observation[0] 
                velocity = observation[1]
                action = np.argmax(self.forward(network, observation))
                if (action == 1): 
                    action = 2
                if (velocity < 0):
                    pass
                if (velocity < 0.0001 and position > -1.1 and action != 0):
                    total_reward += -2
                if (velocity > 0.0001 and action != 2):
                    total_reward += -2
                observation, reward, done, _, _ = env.step(action)
                total_reward += reward + position*self.alpha + abs(velocity) * self.beta
                if done:
                    break
        return total_reward / episodes


def render_best_network(ga, env,config, episodes=1, sleep_time=0.05):
    env = RecordVideo(env, video_folder="./save_videos_mountain_car", disable_logger=True)
    """Renders the best network's performance in the environment."""
    best_network = ga.select_elite([ga.fitness(net, env, config['evaluation_episodes'],config['evaluation_max_episode_length']) for net in ga.population])[-1]
    for _ in range(episodes):
        observation, _ = env.reset()
        done = False
        while not done:
            action = np.argmax(ga.forward(best_network, observation))
            if (action == 1):
                action = 2
            observation, _, done, _, _ = env.step(action)
            env.render()
            #time.sleep(sleep_time)
    env.close()

def run_experiment(config, env):
    # Initialize Genetic Algorithm
    ga = NeuralNet(config['population_size'], config['mutation_rate'],config['mutation_per_weight'], config['crossover_rate'], config['elite_size'], config['tournament_size'],config['alpha'],config['beta'],config['seed'])
    ga.initialize_population(config['network_shape'])

    # Evolution process
    best_fitness_scores = []
    for generation in range(config['generations']):
        fitness_scores = [ga.fitness(network, env,config['episodes'],config['max_episode_length']) for network in ga.population]
        ga.evolve(fitness_scores)
        best_fitness = max(fitness_scores)
        best_fitness_scores.append(best_fitness)
        print(f'Generation {generation + 1}: Best Fitness = {best_fitness}')

    # Evaluate the best network
    best_network = ga.select_elite(fitness_scores)[-1]
    final_fitness = ga.fitness(best_network, env, config['evaluation_episodes'],config['evaluation_max_episode_length'])
    print(f'Final Fitness of Best Network = {final_fitness}')

    # Plotting the best fitness scores
    plt.plot(best_fitness_scores)
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness Score')
    plt.title(f'Best Fitness Score over Generations\nConfig: {config}')
    plt.show()
    render_env = gym.make("MountainCar-v0", render_mode="rgb_array")
    render_best_network(ga, render_env,config)
    return best_fitness_scores, final_fitness



if __name__ == '__main__':
    
    env = gym.make("MountainCar-v0")
    
    print('observation space:', env.observation_space)
    print('action space:', env.action_space)
    
    config = {
        'population_size': 250,
        'mutation_rate': 0.5,
        'mutation_per_weight': 0.3,
        'crossover_rate': 0.5,
        'elite_size': 30,
        'tournament_size': 3,
        'network_shape': [2, 16, 2],
        'generations': 25,
        'episodes': 5,
        'evaluation_episodes': 5,
        'max_episode_length':600,
        'evaluation_max_episode_length': 600,
        'alpha': 0.1,
        'beta': 5,
        'seed': 1,
    }
    # Run experiment
    print(f"Running experiment with config: {config}")
    best_fitness_scores, final_fitness = run_experiment(config, env)
    print(f"Final Fitness: {final_fitness}")