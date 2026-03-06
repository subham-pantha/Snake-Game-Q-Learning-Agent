import pygame
import random
import numpy as np

# Directions
# Using (x, y) vectors: Right=(1,0), Left=(-1,0), Up=(0,-1), Down=(0,1)
BLOCK_SIZE = 20
SPEED = 3000

class SnakeGameAI:
    def __init__(self, w=640, h=480):
        self.w = w
        self.h = h
        # Init display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake AI Trainer')
        self.clock = pygame.time.Clock()
        self.reset()
        pygame.font.init()
        self.font = pygame.font.SysFont('arial', 25)

    def reset(self):
        # Init game state
        self.direction = (1, 0) # Start moving Right
        self.head = [self.w/2, self.h/2]
        self.snake = [list(self.head), 
                      [self.head[0]-BLOCK_SIZE, self.head[1]],
                      [self.head[0]-(2*BLOCK_SIZE), self.head[1]]]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0
        return self.get_state()

    def _place_food(self):
        x = random.randint(0, (self.w-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
        y = random.randint(0, (self.h-BLOCK_SIZE)//BLOCK_SIZE)*BLOCK_SIZE
        self.food = [x, y]
        if self.food in self.snake:
            self._place_food()

    def step(self, action, episode):
        """
        Action: [1, 0, 0] -> Straight
                [0, 1, 0] -> Right Turn
                [0, 0, 1] -> Left Turn
        """
        
        self.frame_iteration += 1
        
        # 1. Pygame events (keep window responsive)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        # 2. Move Head
        init_head_x = self.head[0]
        init_head_y = self.head[1]
        
        self._move(action)
        self.snake.insert(0, self.head.copy())
        
        dist_old = abs(self.food[0] - init_head_x) + abs(self.food[1] - init_head_y)
        dist_new = abs(self.food[0] - self.head[0]) + abs(self.food[1] - self.head[1])
       
        reward = 0
        game_over = False
        
        # Check if we hit something
        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward -= 15
            
        
        else:
            # 4. Food Logic (Only if we haven't died)
            if self.head == self.food:
                self.score += 1
                reward += 25
                self._place_food()
                # No tail pop = snake grows
            else:
                self.snake.pop() # Normal movement: remove tail
                reward -= 1
                #delta_dist = dist_old - dist_new
                #reward += max(0.0, 0.25 * delta_dist)
                    

                 
        # 5. Update UI and wait
        self._update_ui(episode)
        self.clock.tick(SPEED)
        
        # 6. Return state
        return self.get_state(), reward, game_over

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # Hits boundary
        if pt[0] > self.w - BLOCK_SIZE or pt[0] < 0 or pt[1] > self.h - BLOCK_SIZE or pt[1] < 0:
            return True
        # Hits itself
        if pt in self.snake[1:]:
            return True
        return False

    def _move(self, action):
        # Clockwise order: Right, Down, Left, Up
        clock_wise = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]): # Straight
            new_dir = clock_wise[idx] 
        elif np.array_equal(action, [0, 1, 0]): # Right turn (idx + 1)
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else: # [0, 0, 1] Left turn (idx - 1)
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]

        self.direction = new_dir
        self.head[0] += self.direction[0] * BLOCK_SIZE
        self.head[1] += self.direction[1] * BLOCK_SIZE

    def _update_ui(self,episode):
        self.display.fill((0, 0, 0))
        for pt in self.snake:
            pygame.draw.rect(self.display, (0, 255, 0), pygame.Rect(pt[0], pt[1], BLOCK_SIZE, BLOCK_SIZE))
        pygame.draw.rect(self.display, (255, 0, 0), pygame.Rect(self.food[0], self.food[1], BLOCK_SIZE, BLOCK_SIZE))

        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        episode_text = self.font.render(f"Episode: {episode}", True, (255, 255, 255))
        
        
        self.display.blit(score_text, [10, 10])           # Top Left
        self.display.blit(episode_text, [self.w - 150, 10]) # Top Right
        pygame.display.flip()



    # check extra blocks
    def _is_choke_straight(self, pt, direction):
        # This is a simplified 'vision' expansion
        check_points = [
            [pt[0] + direction[0]*2*BLOCK_SIZE, pt[1] + direction[1]*2*BLOCK_SIZE],
            [pt[0] + direction[0]*3*BLOCK_SIZE, pt[1] + direction[1]*3*BLOCK_SIZE]
        ]
        
        # If any of the next 3 blocks in that direction are collisions, it's 'cramped'
        for p in check_points:
            if self.is_collision(p):
                return True
        return False


    def _is_choke_right(self, pt):
        clock_wise = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        idx = clock_wise.index(self.direction)
        dct = clock_wise[(idx +1) % 4]
        check_points = [
            [pt[0] + dct[0]*2*BLOCK_SIZE, pt[1] + dct[1]*2*BLOCK_SIZE],
            [pt[0] + dct[0]*3*BLOCK_SIZE, pt[1] + dct[1]*3*BLOCK_SIZE]
        ]
        
        # If any of the next 2 blocks in right direction are collisions, it's 'cramped'
        for p in check_points:
            if self.is_collision(p):
                return True
        return False


    def _is_choke_left(self, pt):
        clock_wise = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        idx = clock_wise.index(self.direction)
        dct = clock_wise[(idx - 1) % 4]
        check_points = [
            [pt[0] + dct[0]*2*BLOCK_SIZE, pt[1] + dct[1]*2*BLOCK_SIZE],
            [pt[0] + dct[0]*3*BLOCK_SIZE, pt[1] + dct[1]*3*BLOCK_SIZE]
        ]
        
        # If any of the next 2 blocks in right direction are collisions, it's 'cramped'
        for p in check_points:
            if self.is_collision(p):
                return True
        return False

        
        
    
    def get_state(self):
        head = self.head
        # Create points immediately surrounding the head
        point_l = [head[0] - BLOCK_SIZE, head[1]]
        point_r = [head[0] + BLOCK_SIZE, head[1]]
        point_u = [head[0], head[1] - BLOCK_SIZE]
        point_d = [head[0], head[1] + BLOCK_SIZE]
        
        # Directions
        dir_l = self.direction == (-1, 0)
        dir_r = self.direction == (1, 0)
        dir_u = self.direction == (0, -1)
        dir_d = self.direction == (0, 1)
    
        state = [
            # DANGER
            # Danger straight
            (dir_r and self.is_collision(point_r)) or 
            (dir_l and self.is_collision(point_l)) or 
            (dir_u and self.is_collision(point_u)) or 
            (dir_d and self.is_collision(point_d)),
    
            # Danger right
            (dir_u and self.is_collision(point_r)) or 
            (dir_d and self.is_collision(point_l)) or 
            (dir_l and self.is_collision(point_u)) or 
            (dir_r and self.is_collision(point_d)),
    
            # Danger left
            (dir_d and self.is_collision(point_r)) or 
            (dir_u and self.is_collision(point_l)) or 
            (dir_r and self.is_collision(point_u)) or 
            (dir_l and self.is_collision(point_d)),

            # 2. LONG-RANGE CHOKE (3 bits)
            self._is_choke_straight(head, self.direction),
            self._is_choke_right(head),
            self._is_choke_left(head),
            # MOVE DIRECTION (Current) 
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            #  FOOD LOCATION
            self.food[0] < head[0],  # food left
            self.food[0] > head[0],  # food right
            self.food[1] < head[1],  # food up
            self.food[1] > head[1]   # food down
        ]
        return np.array(state, dtype=int)