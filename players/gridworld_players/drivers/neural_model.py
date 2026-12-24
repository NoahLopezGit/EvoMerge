# no reward function... define neural model and neural rules
# use simple evolution algo for reward
#

# this is to scaffolds the data
# later we will make performant
import math
from pathlib import Path
import pandas as pd

class Neuron:
    def __init__(
            self,
            activation_decay_rate = 1,
            bias = 0,
            input_neuron_ids = [],
            input_neuron_weights = [],
            input_neuron = False,
            output_neuron = False
        ):
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron

        self.activation_decay_rate = activation_decay_rate
        self.bias = bias

        self.input_neuron_ids = input_neuron_ids
        self.input_neuron_weights = input_neuron_weights

        self.activation_function = lambda x: 1/(1 + math.exp(-x))

        self.activation = 0

    def add_input(self, input, input_weight):
        self.inputs.append(input)
        self.input_weights.append(input_weight)

    def update_input_weight(self, input_idx, adjustment):
        self.input_weight[input_idx] += adjustment

    def update_bias(self, adjustment):
        self.update_bias += adjustment

    def update_activation_decay_rate(self, adjustment):
        self.update_activation_decay_rate += adjustment

    def update_activation(self, input=None):
        if self.input_neuron:
            self.activation = input
            return

        if not self.activation:
            self.activation = 0

        input_activation = 0
        for i in range(len(self.inputs)):
            input_activation += self.input[i].activation * self.input_weights[i]

        self.activation = self.activation * math.exp(-self.activation_decay_rate**2) + input_activation + self.bias #square so it only decays


class Brain:
    def __init__(self):
        return

    def compile_brain(self, df: pd.DataFrame):
        # # create one neuron list and track neurons with ids
        # # input neurons
        # self.input_neuron_ids = []
        # self.neurons = []
        # for _ in range(num_inputs):
        #     self.neurons.append(
        #         Neuron(input_neuron = True)
        #     )
        #     self.input_neuron_ids.append(len(self.neurons)-1)

        # # hidden neurons
        # # bootstrap
        # num_hidden = 10
        # for _ in range(num_hidden):
            

        # # TODO create initializer based on genome
        # for _ in range()

        # # output neurons
        # self.output_neuron_ids = []
        # for _ in range(self.num_outputs):
        #     self.neurons.append(

        #     )
        #     self.output_neuron_ids.append(len(self.neurons)-1)
        return

    def load_genome(self, genome_fp: Path):
        """
        returns dataframe of genome
        """
        df = pd.read_csv(genome_fp)
        return df

    def update(self):
        # update input neurons
        
        # update neurons

        # update output neurons
        return

    
    