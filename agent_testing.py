import pygame
from game import SnakeGameAI
from agent_training import one_hot, bin_to_dec
import numpy as np

def test_trained_agent():
    # Load the trained knowledge
    trained_q_table = np.load("snake_q_table_optimized_heuristics_20k.npy")
    
    pygame.init()
    env = SnakeGameAI()
    clock = pygame.time.Clock()
    
    print("AI is now playing based on its training...")
    
    while True:
        # 1. Current State
        vec_state = env.get_state()
        state = bin_to_dec(vec_state)
        
        # 2. Pick the BEST action only (Exploitation)
        act_num = np.argmax(trained_q_table[state])
        action = one_hot(act_num)
        
        # 3. Step
        _, _, done = env.step(action, "TESTING")
        
        # 4. Control speed 
        clock.tick(20)
        
        if done:
            print(f"Final Score: {env.score}")
            env.reset() # Restart for an infinite loop of AI play
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); return
            

if __name__ == "__main__":
    test_trained_agent()