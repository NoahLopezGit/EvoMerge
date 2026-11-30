import requests
import numpy as np
import time

class PlayerClient():
    def __init__(self, name):
        self.name = name
        self.base_url = "http://127.0.0.1:8000"
        self.directions = ["up", "down", "left", "right"]

        self.session = requests.Session()
        self.lobby_id, self.player_id = self.queue()
        print(f"Player {self.name}, queued in world: {self.lobby_id}")
    
    def queue(self):
        response = self.session.post(
            self.base_url + "/queue_game",
            json={"name": self.name},
            timeout=5,
        )
        response_json = response.json()
        lobby_id = response_json["lobby_id"]
        player_id = response_json["player_id"]
        return lobby_id, player_id

    def move(self, direction:str):
        response = self.session.post(
            self.base_url + "/queue_action",
            json={
                "lobby_id": self.lobby_id,
                "player_id": self.player_id,
                "action_type": "move",
                "direction": direction,
            },
            timeout=5,
        )
        return response.json()
    
    def get_player_interface(self):
        """
        Returns the following
            {
            'game_state': 'running',
            'age': 26,
            'energy': 29,
            'location': [69, 48],
            'vision': [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 109.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
            }
        """
        response = self.session.get(
            self.base_url + "/get_player_state",
            params={
                "lobby_id": self.lobby_id,
                "player_id": self.player_id,
            },
            timeout=5,
        )
        return response.json()

    def get_player_vector(self, player_interface):
        """
        returns 104-dim np array vector
        """
        vision_arr = np.array(player_interface["vision"])
        vision_arr_flat = vision_arr.reshape(vision_arr.size)
        player_arr = np.array(
            [player_interface["age"]] + \
            [player_interface["energy"]] + \
            player_interface["location"]
        )
        game_vector = np.concatenate((vision_arr_flat, player_arr), axis=0)
        return game_vector
    
    def schema_good(self, player_interface):
        if not all([key in player_interface.keys() for key in ["age","energy","location","vision"]]): # key check
            return False
        
        if not type(player_interface["age"])==int: # age check
            return False
        
        if not type(player_interface["energy"])==int: # energy check
            return False
        
        if not type(player_interface["location"])==list: #location check
            return False
        
        if not len(player_interface["location"])==2: # location length check
            return False
        
        if not type(player_interface["vision"])==list: # vision check
            return False
        
        if not len(player_interface["vision"])==10: # vision dim 1 check
            return False
        
        if not len(player_interface["vision"][0])==10: # vision dim 2 check
            return False
        
        return True
                
    
if __name__=="__main__":
    player = PlayerClient("ROB")
    print(player.lobby_id, player.player_id)