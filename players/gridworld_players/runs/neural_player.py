import torch
import torch.nn as nn
import torch.optim as optim
import time
from players.gridworld_players.drivers.player_client import PlayerClient
from collections import deque
import random

class SimpleNet(nn.Module):
    def __init__(self, obs_dim=104, action_dim=4):
        super().__init__()

        self.directions = ["up", "down", "left", "right"]

        self.network = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim)  # 4 output logits
        )

    def forward(self, x):
        return self.network(x)

    def get_action(self, logits):
        # Get index of largest logit
        return torch.argmax(logits, dim=1)

    def get_action_str(self, action):
        # returns "up", "down", "left", "right" 
        return self.directions[action]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

policy_net = SimpleNet(obs_dim=104, action_dim=4).to(device)
target_net = SimpleNet(obs_dim=104, action_dim=4).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)
memory = deque(maxlen=10_000)

gamma = 0.99
batch_size = 64
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995
target_update_freq = 10
num_episodes = 500

def select_action(state):
    if random.random() < epsilon:
        return random.choice([0,1,2,3])

    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.no_grad():
        q_values = policy_net(state)

    return q_values.argmax(dim=1).item()

def train_step():
    if len(memory) < batch_size:
        return

    batch = random.sample(memory, batch_size)

    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(states, dtype=torch.float32, device=device)
    actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    q_values = policy_net(states).gather(1, actions)

    with torch.no_grad():
        next_q_values = target_net(next_states).max(dim=1, keepdim=True)[0]
        target_q_values = rewards + gamma * next_q_values * (1 - dones)

    loss = nn.functional.mse_loss(q_values, target_q_values)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# player
for episode in range(num_episodes):
    # start game
    game_started = False
    player = PlayerClient(name="Test") #queues for game automatically
    while not game_started:
        game_started = player.get_player_interface()["game_state"]=="running"
        time.sleep(0.1)

    player_interface = player.get_player_interface()
    if not player.schema_good(player_interface):
        print(f"Schema Issue {player_interface}")
        time.sleep(0.1)
        player_interface = player.get_player_interface()
    player_vector = player.get_player_vector(player_interface)
    total_reward = player_interface["age"]
    game_done = False
    while not game_done:
        action = select_action(player_vector)
        action_str = policy_net.get_action_str(action)
        player.move(action_str)

        time.sleep(0.1)

        next_player_interface = player.get_player_interface()
        if not player.schema_good(next_player_interface):
            print(f"Schema Issue {next_player_interface}")
            continue
        next_player_vector = player.get_player_vector(player_interface)
        reward = next_player_interface["age"]
        game_done = next_player_interface["game_state"]=="not running"

        memory.append((player_vector, action, reward, next_player_vector, game_done))

        player_vector = next_player_vector
        total_reward += reward

        train_step()

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if episode % target_update_freq == 0:
        target_net.load_state_dict(policy_net.state_dict())

    print(f"Episode {episode}, reward={total_reward}, epsilon={epsilon:.3f}")
