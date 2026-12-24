import math
from pathlib import Path
import pandas as pd
import json
from uuid import uuid4
import random
import numpy as np
from players.gridworld_players.drivers.player_client import PlayerClient
import time


# helpers
def parse_input_neurons(neuron_list: str):
    if neuron_list=="[]":
        return []

    return [item.strip(" '") for item in neuron_list.strip("[]").split(",")]


def parse_input_neuron_weights(neuron_list: str):
    if neuron_list=="[]":
        return []

    return [float(item) for item in neuron_list.strip("[]").split(",")]


def get_direction(outputs: np.array):
    directions = ["up", "down", "left", "right"]
    # Numerically stable softmax
    probs = np.exp(outputs - np.max(outputs))
    probs /= probs.sum()

    index = np.random.choice(len(outputs), p=probs)
    return directions[index]


# definitions
class Neuron:
    def __init__(
            self,
            neuron_type,
            activation_decay_rate = 1,
            bias = 0,
            input_neuron_ids = [],
            input_neuron_weights = [],
        ):
        self.neuron_type = neuron_type
        self.activation_decay_rate = activation_decay_rate
        self.bias = bias
        self.input_neuron_ids = input_neuron_ids
        self.input_neuron_weights = input_neuron_weights

        self.activation_function = lambda x: 1/(1 + math.exp(-x))
        self.activation = 0

    def __str__(self):
        return json.dumps({
            "neuron_type":self.neuron_type,
            "activation_decay_rate":self.activation_decay_rate,
            "self.bias":self.bias,
            "input_neuron_ids": self.input_neuron_ids,
            "input_neuron_weights": self.input_neuron_weights,
            "activation":self.activation
        }, indent = 2)

    def __repr__(self):
        return json.dumps({
            "neuron_type":self.neuron_type,
            "activation_decay_rate":self.activation_decay_rate,
            "self.bias":self.bias,
            "input_neuron_ids": self.input_neuron_ids,
            "input_neuron_weights": self.input_neuron_weights,
            "activation":self.activation
        }, indent = 2)

    def add_input(self, input, input_weight): # TODO
        return

    def update_input_weight(self, input_idx, adjustment): # TODO
        return

    def update_bias(self, adjustment):
        self.update_bias += adjustment

    def update_activation_decay_rate(self, adjustment):
        self.update_activation_decay_rate += adjustment

    def update_activation(self, inputs_activation):
        if self.neuron_type=="input":
            self.activation = inputs_activation[0]
            return

        if not self.activation:
            self.activation = 0

        input_activation = 0
        for idx, input_activation in enumerate(inputs_activation): # assumes inputs are provided in order
            input_activation += input_activation * self.input_neuron_weights[idx]

        self.activation = self.activation_function(self.bias + self.activation * math.exp(-self.activation_decay_rate**2) + input_activation)


# brain
class BrainStates:
    UNINITIALIZED = 0
    INITIALIZED = 1

class Brain:
    def __init__(self):
        self.state = BrainStates.UNINITIALIZED

        self.neurons = {}
        self.input_neuron_ids = []
        self.hidden_neuron_ids = []
        self.output_neuron_ids = []

        return

    def add_neuron(
            self, neuron_id, neuron_type, activation_decay_rate = 1, bias = 0, input_neuron_ids = [], input_neuron_weights = []
        ):
            if neuron_id in self.neurons.keys():
                raise Exception("Neuron Id Collision")

            if neuron_type=="input":
                self.input_neuron_ids.append(neuron_id)
            elif neuron_type=="hidden":
                self.hidden_neuron_ids.append(neuron_id)
            elif neuron_type=="output":
                self.output_neuron_ids.append(neuron_id)
            else:
                raise Exception(f"Invalid Neuron Type: {neuron_type}")

            self.neurons[neuron_id] = Neuron(
                neuron_type=neuron_type,
                activation_decay_rate = activation_decay_rate,
                bias = bias,
                input_neuron_ids = input_neuron_ids,
                input_neuron_weights = input_neuron_weights,
            )            

    def load_genome(self, genome_fp: Path):
        """
        returns dataframe of genome
        """
        df = pd.read_csv(genome_fp)
        df["input_neuron_ids_parsed"] = df["input_neuron_ids"].apply(parse_input_neurons)
        df["input_neuron_weights_parsed"] = df["input_neuron_weights"].apply(parse_input_neuron_weights)
        return df

    def initialize_brain(self, df: pd.DataFrame):
        for idx, neuron in df.iterrows(): # idx, value aren't used for now
            self.add_neuron(
                neuron["neuron_id"],
                neuron["neuron_type"],
                neuron["activation_decay_rate"],
                neuron["bias"],
                neuron["input_neuron_ids_parsed"],
                neuron["input_neuron_weights_parsed"],
            )

        self.state = BrainStates.INITIALIZED

    def decode_brain(self, genome_fp: Path):
        df = self.load_genome(genome_fp)
        self.initialize_brain(df)

    def encode_brain(self, output_fp: Path):
        """
        Saves the current brain state to a csv file
        """

        data = {
            "neuron_id":[],
            "neuron_type":[],
            "bias":[],
            "activation_decay_rate":[],
            "input_neuron_ids":[],
            "input_neuron_weights":[]
        }
        for neuron_id, neuron in self.neurons.items():
            data["neuron_id"].append(neuron_id)
            data["neuron_type"].append(neuron.neuron_type)
            data["bias"].append(neuron.bias)
            data["activation_decay_rate"].append(neuron.activation_decay_rate)
            data["input_neuron_ids"].append(neuron.input_neuron_ids)
            data["input_neuron_weights"].append(neuron.input_neuron_weights)

        df = pd.DataFrame(data)
        df.to_csv(output_fp, index=False)

    def get_outputs(self):
        return self.get_neuron_activations(self.output_neuron_ids)

    def get_neuron_activations(self, neuron_ids):
        return [self.neurons[idx].activation for idx in neuron_ids]

    def update(self, input_neuron_values):
        # update input neurons
        # len of input_neuron_values must equal len of input neurons
        for idx, value in list(zip(self.input_neuron_ids,input_neuron_values)):
            self.neurons[idx].activation = value
        
        # update neurons
        for idx in self.hidden_neuron_ids:
            input_activations = self.get_neuron_activations(self.neurons[idx].input_neuron_ids)
            self.neurons[idx].update_activation(input_activations)

        # update output neurons
        for idx in self.output_neuron_ids:
            input_activations = self.get_neuron_activations(self.neurons[idx].input_neuron_ids)
            self.neurons[idx].update_activation(input_activations)

    def reset_brain(self):
        """
        Sets all activations for neurons in the brain to 0... reseting the brain.
        """
        for neuron in self.neurons.values():
            neuron.activation = 0

# genome
class Genome: # TODO
    def __init__(self):
        # genome handler, mutating, evolving, cross breeding, etc.
        return


def get_random_brain():
    brain = Brain()

    # add 104 inputs
    input_neuron_ids = [str(uuid4()) for _ in range(104)]
    for neuron_id in input_neuron_ids:
        brain.add_neuron(
            neuron_id=neuron_id,
            neuron_type="input"
        )

    # add 32 hidden with random values
    hidden_neuron_ids = [str(uuid4()) for _ in range(32)]
    for neuron_id in hidden_neuron_ids:
        brain.add_neuron(
            neuron_id=neuron_id,
            neuron_type="hidden",
            activation_decay_rate=random.uniform(1,10), # keep above 1 for at least 33% percent reduction each tick
            bias=random.uniform(-1, 1),
            input_neuron_ids=input_neuron_ids,
            input_neuron_weights=[random.uniform(-1, 1) for _ in range(len(input_neuron_ids))]
        )

    # add 4 output neurons
    output_neuron_ids = [str(uuid4()) for _ in range(4)]
    for neuron_id in output_neuron_ids:
        brain.add_neuron(
            neuron_id = neuron_id,
            neuron_type="output",
            activation_decay_rate=random.uniform(1,10), # keep above 1 for at least 33% percent reduction each tick
            bias=random.uniform(-1, 1),
            input_neuron_ids=hidden_neuron_ids,
            input_neuron_weights=[random.uniform(-1, 1) for _ in range(len(hidden_neuron_ids))]
        )

    return brain


def play_game(result_queue, brain_fp = None, save_brain=True):
    if brain_fp:
        brain = Brain()
        brain.decode_brain(brain_fp)
        brain.load_genome(brain_fp)
    else:
        brain = get_random_brain()

    player = PlayerClient(str(uuid4()))

    score = 0
    while True:
        # core gameplay loop
        time.sleep(0.1)
        player_interface = player.get_player_interface()
        if player_interface["game_state"]=="game not started":
            continue
        if player_interface["game_state"]=="game over":
            break

        score = player_interface["age"]
        player_vector = player.get_player_vector(player_interface)
        brain.update(player_vector)
        outputs = brain.get_outputs()
        direction = get_direction(np.array(outputs))
        player.move(direction)

    if save_brain:
        brain.encode_brain(Path(f"D:/MyProjects/EvoMerge/Players/brains/{score}_{str(uuid4())}.csv"))

    result_queue.put(score)