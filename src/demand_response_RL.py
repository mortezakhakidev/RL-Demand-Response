# This Python script implements a demand response program using a reinforcement learning (RL) approach combined with Bayesian optimization to maximize utility in a reverse auction setting. The program involves allocating power budgets among participants (sellers) while considering their bids and utility values. Initially, rewards are computed using a numerical method based on utility minus bid (U-b). The RL module uses Q-learning, with hyperparameters (learning rate and discount factor) optimized via Bayesian optimization, to iteratively select optimal sellers and actions. The numerical method results are integrated to guide reward adjustments in the RL phase, enhancing performance. The program outputs winners, total bids, and combined utility for efficient budget allocation.

# Author: Morteza Khaki (morteza.khaki@gmail.com)

import numpy as np
import random
from bayes_opt import BayesianOptimization

# Sellers list
sellers = [
    {'name': '1', 'bid_1': float('inf'), 'utility_1': 2, 'bid_2': 8, 'utility_2': 7},
    {'name': '2', 'bid_1': 4, 'utility_1': 8, 'bid_2': 5, 'utility_2': 6},
    {'name': '3', 'bid_1': float('inf'), 'utility_1': 7, 'bid_2': float('inf'), 'utility_2': 5},
    {'name': '4', 'bid_1': 2, 'utility_1': 3, 'bid_2': 4, 'utility_2': 6},
    {'name': '5', 'bid_1': 4, 'utility_1': 6, 'bid_2': 6, 'utility_2': 7},
    {'name': '6', 'bid_1': 1, 'utility_1': 6, 'bid_2': 6, 'utility_2': 8},
    {'name': '7', 'bid_1': 5, 'utility_1': 6, 'bid_2': 1, 'utility_2': 2},
    {'name': '8', 'bid_1': 4, 'utility_1': 4, 'bid_2': 5, 'utility_2': 7},
    {'name': '9', 'bid_1': 4, 'utility_1': 6, 'bid_2': 2, 'utility_2': 4},
    {'name': '10', 'bid_1': 2, 'utility_1': 7, 'bid_2': 3, 'utility_2': 6},
    {'name': '11', 'bid_1': 9, 'utility_1': 9, 'bid_2': 1, 'utility_2': 3},
    {'name': '12', 'bid_1': 1, 'utility_1': 2, 'bid_2': 6, 'utility_2': 8},
    {'name': '13', 'bid_1': 5, 'utility_1': 6, 'bid_2': 4, 'utility_2': 5},
    {'name': '14', 'bid_1': 2, 'utility_1': 6, 'bid_2': 4, 'utility_2': 4}
]

# Calculating U - b
def calculate_u_minus_b(sellers):
    utility_bid_pairs = []
    for seller in sellers:
        if seller['bid_1'] != float('inf'):
            utility_bid_pairs.append({'seller': seller, 'bid_key': 'bid_1', 'utility_key': 'utility_1',
                                      'u_minus_b': seller['utility_1'] - seller['bid_1']})
        if seller['bid_2'] != float('inf'):
            utility_bid_pairs.append({'seller': seller, 'bid_key': 'bid_2', 'utility_key': 'utility_2',
                                      'u_minus_b': seller['utility_2'] - seller['bid_2']})

    utility_bid_pairs.sort(key=lambda x: x['u_minus_b'], reverse=True)
    return utility_bid_pairs

# Calculating rewards
def q_learning_auction(alpha, gamma):
    winners = []
    used_sellers = set()
    epsilon = 0.1
    num_episodes = 100000

    utility_bid_pairs = calculate_u_minus_b(sellers)

    while len(winners) < 2 and utility_bid_pairs:
        entry = utility_bid_pairs.pop(0)
        seller = entry['seller']

        if seller['name'] in used_sellers:
            continue

        bid_key = entry['bid_key']
        valid_sellers = [s for s in sellers if s[bid_key] != float('inf') and s['name'] not in used_sellers]

        if not valid_sellers:
            continue

        states = len(valid_sellers)
        actions = states
        Q = np.zeros((states, actions))

        for episode in range(num_episodes):
            state = random.choice(range(states))

            for _ in range(10):
                if random.uniform(0, 1) < epsilon:
                    action = random.choice(range(actions))
                else:
                    action = np.argmax(Q[state, :])

                reward = entry['u_minus_b']

                Q[state, action] = Q[state, action] + alpha * (
                    reward + gamma * np.max(Q[action, :]) - Q[state, action]
                )

                state = action

        best_action = np.argmax(Q.sum(axis=0))
        best_seller = valid_sellers[best_action]

        winners.append(best_seller)
        used_sellers.add(best_seller['name'])

        utility_bid_pairs = [entry for entry in utility_bid_pairs if entry['seller']['name'] != best_seller['name']]

    return np.mean([winner['utility_' + str(i+1)] for i, winner in enumerate(winners)])

# Bayesian optimization
def bayesian_optimization():
    optimizer = BayesianOptimization(
        f=q_learning_auction,
        pbounds={'alpha': (0.01, 1.0), 'gamma': (0.1, 0.9)},
        random_state=1,
    )
    optimizer.maximize(
        init_points=10,
        n_iter=50,
    )

    print("Best parameters found:", optimizer.max)
    return optimizer.max

# Running Bayesian optimization
best_params = bayesian_optimization()

print("Optimal Alpha:", best_params['params']['alpha'])
print("Optimal Gamma:", best_params['params']['gamma'])

def auction_based_on_utility_minus_bid_debug(sellers):
    print("Starting numerical auction computation...")
    utility_bid_pairs = []
    for seller in sellers:
        if seller['bid_1'] != float('inf'):
            utility_bid_pairs.append({'seller': seller, 'bid': 'bid_1', 'utility': 'utility_1', 'u_minus_b': seller['utility_1'] - seller['bid_1']})
        if seller['bid_2'] != float('inf'):
            utility_bid_pairs.append({'seller': seller, 'bid': 'bid_2', 'utility': 'utility_2', 'u_minus_b': seller['utility_2'] - seller['bid_2']})

    utility_bid_pairs.sort(key=lambda x: x['u_minus_b'], reverse=True)
    print("Sorted U-b values:", utility_bid_pairs)

    winners = []
    used_sellers = set()

    for entry in utility_bid_pairs:
        seller = entry['seller']
        seller_name = seller['name']
        bid_key = entry['bid']
        bid_value = seller[bid_key]

        print(f"Evaluating seller {seller_name} for {bid_key}, U-b = {entry['u_minus_b']}")

        if seller_name in used_sellers:
            print(f"Seller {seller_name} already used, skipping...")
            continue

        winners.append({'seller': seller, 'bid_key': bid_key, 'bid_value': bid_value})
        used_sellers.add(seller_name)
        print(f"Selected seller {seller_name} for {bid_key}")

    return winners

# Running numerical algorithm
numerical_winners = auction_based_on_utility_minus_bid_debug(sellers)


# Q-Learning parameters
alpha = best_params['params']['alpha'] #0.14898306920928145
gamma = best_params['params']['gamma'] #0.25848119126790303
num_episodes = 500000
initial_epsilon = 0.05
epsilon_decay = 0.99999
min_epsilon = 0.01

def q_learning_auction_all_winners(sellers, numerical_winners):
    print("Starting Q-Learning auction computation...")
    utility_bid_pairs = calculate_u_minus_b(sellers)
    print("Initial U-b values:", utility_bid_pairs)
    all_winners = []
    used_sellers = set()
    epsilon = initial_epsilon

    # Adjusting rewards based on numerical algorithm (warm start)
    reward_map = {}
    for winner in numerical_winners:
        seller_name = winner['seller']['name']
        bid_key = winner['bid_key']
        reward_map[seller_name] = winner['seller'][bid_key.replace('bid', 'utility')] - winner['bid_value']

    while utility_bid_pairs:
        entry = utility_bid_pairs.pop(0)
        seller = entry['seller']

        print(f"Evaluating seller {seller['name']} for {entry['bid_key']}, U-b = {entry['u_minus_b']}")

        if seller['name'] in used_sellers:
            print(f"Seller {seller['name']} already used, skipping...")
            continue

        bid_key = entry['bid_key']
        valid_sellers = [s for s in sellers if s[bid_key] != float('inf') and s['name'] not in used_sellers]

        if not valid_sellers:
            continue

        states = len(valid_sellers)
        actions = states
        Q = np.zeros((states, actions))

        Q += np.random.rand(states, actions)

        for episode in range(num_episodes):
            state = random.choice(range(states))

            for _ in range(10):
                if random.uniform(0, 1) < epsilon:
                    action = random.choice(range(actions))
                else:
                    action = np.argmax(Q[state, :])

                # Adjusting rewards
                if valid_sellers[state]['name'] in reward_map:
                    reward = reward_map[valid_sellers[state]['name']]
                else:
                    reward = entry['u_minus_b']

                Q[state, action] = Q[state, action] + alpha * (
                    reward + gamma * np.max(Q[action, :]) - Q[state, action]
                )

                state = action

            epsilon = max(min_epsilon, epsilon * epsilon_decay)

        best_action = np.argmax(Q.sum(axis=0))
        best_seller = valid_sellers[best_action]

        print(f"Selected seller {best_seller['name']} for {bid_key}")

        all_winners.append({'seller': best_seller, 'bid_key': bid_key, 'bid_value': best_seller[bid_key]})
        used_sellers.add(best_seller['name'])

        utility_bid_pairs = [entry for entry in utility_bid_pairs if entry['seller']['name'] != best_seller['name']]

    return all_winners

# Calling Q-Learning
all_winners = q_learning_auction_all_winners(sellers, numerical_winners)

# Displaying results
print("\nAll Winners (in order):")
print("{:<15} {:<15} {:<15}".format("Winner Name", "Bid Key", "Bid Value"))
total_bid = 0
total_u_minus_b = 0
for winner in all_winners:
    seller = winner['seller']
    bid_key = winner['bid_key']
    bid_value = winner['bid_value']
    print("{:<15} {:<15} {:<15}".format(seller['name'], bid_key, bid_value))
    total_bid += bid_value
    total_u_minus_b += seller[bid_key.replace('bid', 'utility')] - bid_value

print("\nTotal Bid Value: ", total_bid)
print("Total U - b Value: ", total_u_minus_b)
