import matplotlib
import numpy as np
import pygame
from game import SnakeGameAI
import random


# Hyperparameters
alpha = 0.5          # higher at start to learn faster
gamma = 0.99        
epsilon = 1.0        
epsilon_decay = 0.9995   # slower decay for 20k episodes
alpha_decay = 0.999 

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
plt.ion()  #Interactive mode
def plot(scores, mean_scores):
    
    plt.figure(1)
    plt.clf() 
    plt.title('Training Progress optimal')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Mean Score')
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
    plt.legend()
    plt.draw()
    plt.pause(.1)


def bin_to_dec(arr):        # convert binary state to decimal value
    binary_string = ''.join(map(str, arr))
    return int(binary_string, 2)

def one_hot(action, num_classes=3):  # convert int action into array
    vector = [0] * num_classes
    vector[action] = 1
    return vector




# INIT the q-table
q_table = np.zeros((2**14, 3))

def train_agent(episodes=20000):
    global gamma, epsilon, alpha,alpha_decay,epsilon_decay

    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    
    pygame.init()
    env = SnakeGameAI()
    
    clock = pygame.time.Clock()
        
    for i in range(episodes):
        vec_state = env.reset()
        state = bin_to_dec(vec_state)
       
        
        done = False
        
        while not done:
                   # Handle Pygame events (so the window doesn't freeze)
            pygame.event.pump()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); return
            
            # 1. Choose Action (Epsilon-Greedy)
            if random.uniform(0,1) < epsilon:
                act_num = random.randint(0,2)
                action = one_hot(act_num)
            else:
                act_num = np.argmax(q_table[state])
                action = one_hot(act_num)
            
            # 2. Take Action & Observe
            next_state_vec, reward, done = env.step(action,i)
            next_state = bin_to_dec(next_state_vec)
            
            
            # 3. Q-Learning Update (The "Max" math!)
            # Target = R + gamma * max(Q(S', a'))
            

            if done:
                td_target = reward 
            else:
                best_next_action = np.argmax(q_table[next_state])
                td_target = reward + gamma * np.max(q_table[next_state])
            
            
            # Update the Q-value for the (State, Action) 
            td_error = td_target - q_table[state, act_num]
            q_table[state, act_num] += alpha * td_error     #Bellman equation
            
            # 4. Move to next state
            state = next_state

            #clock.tick(40)
        
        score = env.score
        plot_scores.append(score)
        total_score += score
        mean_score = total_score / (i + 1)
        plot_mean_scores.append(mean_score)
        
       
        plot(plot_scores, plot_mean_scores)    

        #epsilon decay
        epsilon = max(0.01, epsilon * epsilon_decay)

        #learning rate decay
        alpha = max(0.01, alpha * alpha_decay)
          
            
        if i % 50 == 0:
            print(f"Episode {i} completed")
            
    print("Training Finished!")
            
            # Keep window open after training
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return




if __name__ == "__main__":
    
    train_agent(episodes=20000)
    # save the learned q-table after training
    np.save("snake_q_table_model.npy", q_table)
    print("Model Saved!") 