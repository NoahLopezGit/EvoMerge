

class Player():
    """
    Handles player physics. Should not return to client.
    """
    def __init__(self, name, player_id, player_idx, energy):
        self.player_id = player_id
        self.player_idx = player_idx
        self.name = name
        self.energy = energy
        self.location = (0,0)
        self.alive = False
        self.age = 0

    def spawn(self, location):
        self.location = location
        self.alive = True

    def can_act(self):
        return self.alive and self.energy > 0

    def spend_energy(self, amount=1):
        self.energy -= amount
        if self.energy <= 0:
            self.energy = 0
            self.alive = False

    def add_energy(self, amount):
        self.energy += amount

    def increase_age(self, amount=1):
        self.age += amount

    def set_location(self, location):
        self.location = location