# the Gym environment class
import gymnasium as gym
from gymnasium import spaces
# used to randomize starting positions
import random
# used for integer datatypes
import numpy as np
# used for clearing the display
import os

#
# Global Constants
#
GAME_SIZE = 200
GAME_RATE = 25
SNAPSHOT_DURATION = 1
JUMP_DURATION = 2
MAX_OBSTACLE_LENGTH = GAME_RATE*JUMP_DURATION-1

# Actions
NOTHING = 0
JUMP = 1

class BasicEnv(gym.Env):
  def __init__(self):
    self.cumulative_reward = 0
    self.dino_position_y = 0

    # Get an obstacle
    self.nearest_obstacle_length = random.randrange(1,MAX_OBSTACLE_LENGTH+1)
    self.nearest_obstacle_distance = random.randrange(1,GAME_SIZE-self.nearest_obstacle_length-1) # x axis of the start of the obstacle
    # only bird can be in the sky, not cactus. Bird length is 1
    if self.nearest_obstacle_length == 1:
      self.nearest_obstacle_y = random.choice([0,1])
    else:
      self.nearest_obstacle_y = 0

    self.nearest_obstacle_end_x = self.nearest_obstacle_distance + self.nearest_obstacle_length
    self.nearest_obstacle_end_y = self.nearest_obstacle_y

    # First consider only one obstacle
    self.next_obstacle_length = -1
    self.next_obstacle_distance = -1
    self.next_obstacle_y = -1
    self.next_obstacle_end_x = -1
    self.next_obstacle_end_y = -1


    self.action_space = spaces.Discrete(2)

    self.state = np.array([
    self.dino_position_y,
    self.nearest_obstacle_distance,
    self.nearest_obstacle_length,
    self.nearest_obstacle_y,
    self.next_obstacle_distance,
    self.next_obstacle_length,
    self.next_obstacle_y
], dtype=np.float32)

    # convert the self.state python array into a numpy array
    # (This is needed since Gym expects the state to be this way)
    self.state = np.array(self.state, dtype=np.float32)

#     observation = np.array([
#     self.dino_position[1],
#     self.obstacle_start_x,
#     self.obstacle_length,
#     self.obstacle_start_y
# ], dtype=np.float32)

    self.observation_space = spaces.Box(
    low=np.array([0, 0, 1, 0, -1, -1, -1], dtype=np.float32),
    high=np.array([1, GAME_SIZE, MAX_OBSTACLE_LENGTH, 1, GAME_SIZE, MAX_OBSTACLE_LENGTH, 1], dtype=np.float32),
    dtype=np.float32
)

  def step(self, action):
    # placeholder for debugging information
    info = {}
    # set default values for done, reward, and the player position
    #before taking the action
    done = False

    # If action is to do nothing, progress the obstacles
    if action == NOTHING:
      self.nearest_obstacle_distance -= GAME_RATE
      self.nearest_obstacle_end_x -= GAME_RATE
      if(self.next_obstacle_length != -1):
        self.next_obstacle_distance -= GAME_RATE
        self.next_obstacle_end_x -= GAME_RATE
      collided = self.check_for_collision(False)
      if collided:
        done = True
        reward = -50
        self.cumulative_reward += reward
        print(f'Cumulative Reward: {self.cumulative_reward}')
        print('You Lost :(')
      else:
        reward = 1
        self.cumulative_reward += reward

        # check if obstacle cleared, if the obstacle was bird in the sky
        if self.nearest_obstacle_length == 1 and self.nearest_obstacle_distance < 0:
          self.nearest_obstacle_length = self.next_obstacle_length
          self.nearest_obstacle_distance = self.next_obstacle_distance
          self.nearest_obstacle_y = self.next_obstacle_y

          self.next_obstacle_length = -1
          self.next_obstacle_distance = -1
          self.next_obstacle_y = -1
          self.next_obstacle_end_x = -1
          self.next_obstacle_end_y = -1

    elif action == JUMP:
      # When the action is jump, we deal with two snapshots, and in both snapshots
      # the dino must not collide
      #First snapshot
      self.dino_position_y = 1
      self.nearest_obstacle_distance -= GAME_RATE
      self.nearest_obstacle_end_x -= GAME_RATE
      if(self.next_obstacle_length != -1):
        self.next_obstacle_distance -= GAME_RATE
        self.next_obstacle_end_x -= GAME_RATE
      collided = self.check_for_collision(False)
      if collided:
        done = True
        reward = -50
        self.cumulative_reward += reward
        print(f'Cumulative Reward: {self.cumulative_reward}')
        print('You Lost :(')
      else:
        reward = 1
        self.cumulative_reward += reward
      # if did not collide for the first snapshot, check for second
      # second snapshot
        self.dino_position_y = 1
        self.nearest_obstacle_distance -= GAME_RATE
        self.nearest_obstacle_end_x -= GAME_RATE
        if(self.next_obstacle_length != -1):
          self.next_obstacle_distance -= GAME_RATE
          self.next_obstacle_end_x -= GAME_RATE
          collided = self.check_for_collision(True)
        if collided:
          done = True
          reward = -50
          self.cumulative_reward += reward
          print(f'Cumulative Reward: {self.cumulative_reward}')
          print('You Lost :(')
        else:
          reward = 1
          self.cumulative_reward += reward

          # final coordinates of the dino after the jump
          self.dino_position_y = 0
          # since this is when the collision was avoided and we can assume
          # that here the nearest obstacle has been cleared, so we need to swap
          # the nearest and the next obstacle
          self.nearest_obstacle_length = self.next_obstacle_length
          self.nearest_obstacle_distance = self.next_obstacle_distance
          self.nearest_obstacle_y = self.next_obstacle_y
          self.nearest_obstacle_end_x = self.next_obstacle_end_x
          self.nearest_obstacle_end_y = self.next_obstacle_end_y
          # clear the next obstacle
          self.next_obstacle_length = -1
          self.next_obstacle_distance = -1
          self.next_obstacle_y = -1
          self.next_obstacle_end_x = -1
          self.next_obstacle_end_y = -1


    if(self.next_obstacle_length == -1):
      self.generate_next_obstacle()

    self._get_observation()
    truncated = False

    return self.state, reward, done, truncated, info

  def reset(self):
    print("Entered reset")
    info = {}
    self.cumulative_reward = 0
    self.dino_position_y = 0

    # Get an obstacle
    self.nearest_obstacle_length = random.randrange(1,MAX_OBSTACLE_LENGTH+1)
    self.nearest_obstacle_distance = random.randrange(1,GAME_SIZE-self.nearest_obstacle_length-1)
    # only bird can be in the sky, not cactus. Bird length is 1
    if self.nearest_obstacle_length == 1:
      self.nearest_obstacle_y = random.choice([0,1])
    else:
      self.nearest_obstacle_y = 0

    self.nearest_obstacle_end_x = self.nearest_obstacle_distance + self.nearest_obstacle_length
    self.nearest_obstacle_end_y = self.nearest_obstacle_y

    # First consider only one obstacle
    self.next_obstacle_length = -1
    self.next_obstacle_distance = -1
    self.next_obstacle_y = -1
    self.next_obstacle_end_x = -1
    self.next_obstacle_end_y = -1

    self.state = np.array([
    self.dino_position_y,
    self.nearest_obstacle_distance,
    self.nearest_obstacle_length,
    self.nearest_obstacle_y,
    self.next_obstacle_distance,
    self.next_obstacle_length,
    self.next_obstacle_y
    ], dtype=np.float32)

    # convert the self.state python array into a numpy array
    # (This is needed since Gym expects the state to be this way)
    self.state = np.array(self.state, dtype=np.float32)

    print(f"Variables: {self.state},{info}")

    return self.state, info

  def render(self):
    """Render the current game state in the terminal."""

    # Clear terminal
    os.system("cls" if os.name == "nt" else "clear")

    # Create empty game board
    board = [[" " for _ in range(GAME_SIZE + 1)] for _ in range(2)]

    # Dino
    dino_x = 0
    board[self.dino_position_y][dino_x] = "D"

    # Nearest obstacle
    if self.nearest_obstacle_length != -1:
        start = max(0, int(self.nearest_obstacle_distance))
        end = min(
            GAME_SIZE,
            int(self.nearest_obstacle_distance +
                self.nearest_obstacle_length)
        )

        for x in range(start, end + 1):
            board[self.nearest_obstacle_y][x] = "O"

    # Next obstacle
    if self.next_obstacle_length != -1:
        start = max(0, int(self.next_obstacle_distance))
        end = min(
            GAME_SIZE,
            int(self.next_obstacle_distance +
                self.next_obstacle_length)
        )

        for x in range(start, end + 1):
            board[self.next_obstacle_y][x] = "N"

    # Print sky
    print("".join(board[1]))

    # Print ground
    print("".join(board[0]))

    # Debug information
    print()
    print(f"Dino Y: {self.dino_position_y}")

    print(
        f"Nearest obstacle: "
        f"x={self.nearest_obstacle_distance}, "
        f"length={self.nearest_obstacle_length}, "
        f"y={self.nearest_obstacle_y}"
    )

    print(
        f"Next obstacle: "
        f"x={self.next_obstacle_distance}, "
        f"length={self.next_obstacle_length}, "
        f"y={self.next_obstacle_y}"
    )

    print(f"Cumulative reward: {self.cumulative_reward}")

  def generate_next_obstacle(self):
    allowed_values = [-1] + list(range(1,MAX_OBSTACLE_LENGTH+1))
    self.next_obstacle_length = random.choice(allowed_values)
    # Obstacle was randomly chosen to not be generated if length is -1
    if self.next_obstacle_length == -1:
      self.next_obstacle_distance = -1
      self.next_obstacle_y = -1
      self.next_obstacle_end_x = -1
      self.next_obstacle_end_y = -1
      return
    self.next_obstacle_distance = random.randrange(self.nearest_obstacle_distance+25,GAME_SIZE-self.next_obstacle_length-1)
    self.next_obstacle_y = random.choice([0,1])
    if self.next_obstacle_length == 1:
        self.next_obstacle_y = random.choice([0,1])
    else:
      self.next_obstacle_y = 0

    self.next_obstacle_end_x = self.next_obstacle_distance + self.next_obstacle_length
    self.next_obstacle_end_y = self.next_obstacle_y

  def check_for_collision(self, ifLastJump=False):
  # Check collision between y-coordinates and then after the last jump the resultant obstacle distance must be negative
    if self.dino_position_y == self.nearest_obstacle_y and self.nearest_obstacle_distance<self.nearest_obstacle_length:
      return True
    if ifLastJump:
      if self.nearest_obstacle_end_x >= 0 and self.nearest_obstacle_distance>=0:
        return True
    return False

  def _get_observation(self):
    self.state = np.array([
      self.dino_position_y,
      self.nearest_obstacle_distance,
      self.nearest_obstacle_length,
      self.nearest_obstacle_y,
      self.next_obstacle_distance,
      self.next_obstacle_length,
      self.next_obstacle_y
  ], dtype=np.float32)


env2 = BasicEnv()
print(env2.reset())

def main():
    env = BasicEnv()
    print("Start",env.state)
    state, info = env.reset()

    print("Chrome Dino Debug Environment")
    print("-----------------------------")
    print("Controls:")
    print("  j = jump")
    print("  n = do nothing")
    print("  q = quit")
    input("\nPress ENTER to start...")

    env.render()

    while True:
        key = input("\nAction: ").lower()

        if key == "q":
            break

        if key == "j":
            action = JUMP
        elif key == "n":
            action = NOTHING
        else:
            print("Invalid input. Use j, n, or q.")
            continue

        observation, reward, terminated, truncated, info = env.step(action)

        env.render()

        print(f"Action: {'JUMP' if action == JUMP else 'NOTHING'}")
        print(f"Reward: {reward}")

        if terminated or truncated:
            print("\nGAME OVER!")
            print(f"Final reward: {env.cumulative_reward}")

            again = input("Play again? (y/n): ").lower()

            if again == "y":
                observation, info = env.reset()
                env.render()
            else:
                break


if __name__ == "__main__":
    main()



