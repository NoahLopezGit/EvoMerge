import random
import time
import numpy as np
import matplotlib.pyplot as plt
from queue import Queue
from threading import Thread
import datetime

from games.grid_world.player import Player
from games.grid_world.schemas import Action

class World():
    """
    Handle world engine calculations when prompted by the game server. Should not return directly to the client.
    """
    def __init__(
            self, world_id, players, on_game_finished, size=100, num_seed_walls=100, max_wall_length=10, num_energy=50, starting_energy=100, tick_rate_hz=10
        ):
        self.world_id = world_id
        self.on_game_finished = on_game_finished

        # params
        self.size=size
        self.num_seed_walls=num_seed_walls
        self.max_wall_length=max_wall_length
        self.num_energy=num_energy
        self.starting_energy=starting_energy
        self.tick_rate_hz=tick_rate_hz

        # helpers
        self.directions = {
            "up":[1,0],
            "down":[-1,0],
            "left":[0,-1],
            "right":[0,1]
        }

        # world management
        self.tick_counter = 0
        self.running = False
        self.game_over = False
        self.lobby_age = 0
        self.action_queue = Queue()
        self._init_map(size=self.size)
        self._init_walls(num_seed_walls=self.num_seed_walls, max_wall_length=self.max_wall_length)
        self._init_energy(num_energy=self.num_energy)
        self._init_players(players)

        self.game_history = []

        # misc
        self.display_gui = None

        # main loop
        Thread(target=self.update_world_loop, daemon=True).start()
        
    def _init_map(self, size=100):
        self.map = np.ones((size+20,size+20)) # adding walls to edges so vision size doesn't change at edge
        self.map[10:size+9,10:size+9] = 0

    def _get_wall_direction(self, prev_direction = None, change_chance = 0.25):
            directions = [
                [0,1],    
                [0,-1],    
                [1,0],    
                [-1,0]
            ]
            if prev_direction is None:
                return random.choice(directions)

            if random.random() > change_chance:
                return prev_direction

            valid_directions = [
                dir for dir in directions
                if not(dir[0] + prev_direction[0] == 0 and dir[1] + prev_direction[1] == 0)
            ]            
            return random.choice(valid_directions)

    def _init_walls(self, num_seed_walls=10, max_wall_length=10):
        # place seed walls
        seed_walls = []
        count = 0
        tries = 0
        while count < num_seed_walls:
            if tries > 10:
                print("Error placing more walls")
                break

            x = random.randint(10,self.size+9) # adjusting for 10 walls at edges
            y = random.randint(10,self.size+9)
            if self.is_empty(self.map[x][y]):
                self.map[x][y] = 1
                seed_walls.append((x,y))
                count += 1
                tries = 0
            else:
                tries += 1

        # place wall growths
        # iterate over all seed walls and grow outwards
        change_chance = 0.15
        for x, y in seed_walls:
            direction = self._get_wall_direction(change_chance=change_chance)
            for _ in range(max_wall_length):
                direction = self._get_wall_direction(
                    prev_direction=direction, change_chance=change_chance
                )
                x += direction[0]
                y += direction[1]
                if x < 10 or x > self.size+9: # adjusting for 10 walls at edges
                    break
                elif y < 10 or y > self.size+9:
                    break
                if self.is_empty(self.map[x][y]):
                    self.map[x][y] = 1
                else:
                    break

    def _init_energy(self, num_energy=50):
        count = 0
        tries = 0 
        while count < num_energy:
            if tries > 10:
                print("Error placing more energy")
                break

            x = random.randint(10,self.size+9) # adjusting for 10 walls at edges
            y = random.randint(10,self.size+9)
            if self.is_empty(self.map[x][y]):
                self.map[x][y] = 2
                count += 1
                tries = 0 
            else:
                tries += 1

    def _init_players(self, players):
        """
        players needs to be list of player objects having player_id, and player_name
        """
        zero_indices = np.argwhere(self.map == 0)
        if len(zero_indices) < len(players):
            print("Not enough spaces for players")

        self.players = {}
        next_player_idx = 100
        for player in players.values():
            name = player["name"]
            player_id = player["player_id"]
            self.players[player_id] = Player(
                name, player_id, next_player_idx, self.starting_energy
            )
            next_player_idx += 1
            
            # place player 
            zero_indices = np.argwhere(self.map == 0)
            x, y = zero_indices[np.random.randint(len(zero_indices))]
            x = int(x)
            y = int(y)
            self.players[player_id].spawn((x,y))
            self.map[x][y] = self.players[player_id].player_idx

    def _get_rgb_map(self):
        rgb_map = np.zeros((self.size,self.size,3), dtype=int)

        for i in range(self.size):
            for j in range(self.size):
                cell_value = self.map[i][j]
                if cell_value == 0: # empty
                    rgb_map[i][j][0] = 255
                    rgb_map[i][j][1] = 255
                    rgb_map[i][j][2] = 255
                elif cell_value == 1: # wall
                    rgb_map[i][j][0] = 0
                    rgb_map[i][j][1] = 0
                    rgb_map[i][j][2] = 0
                elif cell_value == 2: # energy
                    rgb_map[i][j][0] = 0
                    rgb_map[i][j][1] = 255
                    rgb_map[i][j][2] = 0
                elif cell_value >= 100: # player
                    rgb_map[i][j][0] = 0
                    rgb_map[i][j][1] = 0
                    rgb_map[i][j][2] = 255

        return rgb_map

    def queue_action(self, action: Action):
        if self.running:
            self.action_queue.put(action)
            return True
        return False

    def handle_action(self, action: Action):
        if action.action_type=='move':
            self.move_player(action.player_id, action.direction)

    def move_player(self, player_id: str, direction: str):
        player = self.players[player_id]

        if not player.can_act():
            return False

        if direction not in self.directions:
            player.spend_energy(1)
            return False

        dx, dy = self.directions[direction]
        x_prev, y_prev = player.location
        x_new, y_new = x_prev + dx, y_prev + dy

        if not self.in_bounds(x_new, y_new):
            player.spend_energy(1)
            return False

        target = self.map[x_new][y_new]

        if self.is_wall(target) or self.is_player(target):
            player.spend_energy(1)
            return False

        if self.is_energy(target):
            player.add_energy(50)

        self.map[x_prev][y_prev] = 0
        self.map[x_new][y_new] = player.player_idx
        player.set_location((x_new, y_new))

        player.spend_energy(1)
        return True

    def get_player_interface(self, player_id: str):
        radius = 5

        player = self.players[player_id]
        # get square of radius around player
        x, y = player.location
        vision = self.map[x-radius:x+radius,y-radius:y+radius]
        player_interface = {
            "game_state":"running",
            "player_status": "Alive" if player.alive else "Dead",
            "age": player.age,
            "energy": player.energy,
            "location": player.location,
            "vision": vision.tolist()
        }
        return player_interface

    def end_game(self):
        self.game_over = True
        self.running = False
        self.on_game_finished() # run on game finished callback
        # save game
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # np.save(f"Game/game_history/{self.world_id}_{timestamp}", self.game_history)

    def in_bounds(self, x, y):
        return 10 <= x < self.size+9 and 10 <= y < self.size+9 # adjusting for wall padding that get added

    def is_empty(self, cell):
        return cell == 0

    def is_wall(self, cell):
        return cell == 1

    def is_energy(self, cell):
        return cell == 2

    def is_player(self, cell):
        return cell >= 100
    
    def show_world(self):
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.img = self.ax.imshow(self._get_rgb_map())
        self.display_gui = True

    def get_world_state(self):
        return {
            "state":"Running" if self.running else "Stopped",
            "map": self.map.tolist()
        }

    def update_display(self):
        if self.display_gui:
            # update canvas
            self.img.set_data(self._get_rgb_map())
            self.fig.canvas.flush_events()
    
    def update_world_loop(self):
        self.running = True
        while True:
            if all([not player.alive for player in self.players.values()]): # check if all players are dead
                self.end_game()
                break

            # clear action queue
            players_moved = {
                key: False
                for key in self.players.keys()
            }

            while not self.action_queue.empty():
                action_batch = []
                while not self.action_queue.empty():
                    action_batch.append(self.action_queue.get())

                if action_batch:
                    for action in action_batch:
                        if not players_moved[action.player_id]: # move only once per tick
                            self.handle_action(action)
                            players_moved[action.player_id] = True

            # increase age of alive players and decrease energy
            if self.tick_counter % 10 == 0: # every 10 ticks
                for player in self.players.values():
                    if player.alive:
                        player.increase_age(1)
                        player.spend_energy(1)

            self.game_history.append(self.map.copy())
            self.tick_counter += 1
            time.sleep(1/self.tick_rate_hz)
