import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from networks import ActorCriticGNN, DQN_GNN, MLP


class PPOBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []
        self.masks = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.state_values.clear()
        self.is_terminals.clear()
        self.masks.clear()

    def extend(self, other):
        self.states.extend(other.states)
        self.actions.extend(other.actions)
        self.logprobs.extend(other.logprobs)
        self.rewards.extend(other.rewards)
        self.state_values.extend(other.state_values)
        self.is_terminals.extend(other.is_terminals)
        self.masks.extend(other.masks)


class PPOAgent:
    def __init__(self, lr_actor, lr_critic, gamma, K_epochs, eps_clip, board_size=8, device="cpu", model_cls=ActorCriticGNN):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.device = torch.device(device)

        self.buffer = PPOBuffer()

        self.policy = model_cls(board_size=board_size).to(self.device)
        critic_params = list(self.policy.critic_head.parameters()) if hasattr(self.policy, "critic_head") else []
        critic_ids = {id(p) for p in critic_params}
        actor_and_shared_params = [p for p in self.policy.parameters() if id(p) not in critic_ids]

        param_groups = [{'params': actor_and_shared_params, 'lr': lr_actor}]
        if critic_params:
            param_groups.append({'params': critic_params, 'lr': lr_critic})
        self.optimizer = optim.Adam(param_groups)

        self.policy_old = model_cls(board_size=board_size).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def select_action(self, state, mask):
        state = state.to(self.device)
        mask = mask.to(self.device)
        with torch.no_grad():
            action_logits, state_value = self.policy_old(state.unsqueeze(0))
            action_logits = action_logits.squeeze(0)

            masked_logits = action_logits + (1.0 - mask) * -1e9
            dist = Categorical(logits=masked_logits)

            action = dist.sample()
            action_logprob = dist.log_prob(action)

        return action, action_logprob, state_value.squeeze()

    def update(self):
        if len(self.buffer.rewards) == 0:
            return

        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        # NOTE Do not normalize reward since critic output is (-1, 1)
        # rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.buffer.states, dim=0).to(self.device).detach()
        old_masks = torch.stack(self.buffer.masks, dim=0).to(self.device).detach()
        old_actions = torch.stack(self.buffer.actions, dim=0).to(self.device).detach()
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).to(self.device).detach()
        old_state_values = torch.stack(self.buffer.state_values, dim=0).to(self.device).detach()

        advantages = rewards.detach() - old_state_values.detach()
        # NOTE Test with and without this normalization
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.K_epochs):
            logits, state_values = self.policy(old_states)

            masked_logits = logits + (1.0 - old_masks) * -1e9
            dist = Categorical(logits=masked_logits)

            logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy()
            state_values = state_values.squeeze(-1)
            ratios = torch.exp(logprobs - old_logprobs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()


class DQNBuffer:
    def __init__(self, capacity=20000, device="cpu"):
        self.buffer = deque(maxlen=capacity)
        self.device = torch.device(device)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, next_mask = zip(*batch)
        return (torch.stack(state).to(self.device),
                torch.tensor(action, dtype=torch.long, device=self.device),
                torch.tensor(reward, dtype=torch.float32, device=self.device),
                torch.stack(next_state).to(self.device),
                torch.tensor(done, dtype=torch.float32, device=self.device),
                torch.stack(next_mask).to(self.device))

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, lr=0.001, gamma=0.9995, batch_size=64, buffer_capacity=20000, board_size=8, device="cpu", model_cls=DQN_GNN):
        self.gamma = gamma
        self.batch_size = batch_size
        self.device = torch.device(device)

        if model_cls is MLP:
            self.model = model_cls().to(self.device)
            self.target_model = model_cls().to(self.device)
        else:
            self.model = model_cls(board_size=board_size).to(self.device)
            self.target_model = model_cls(board_size=board_size).to(self.device)

        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = DQNBuffer(capacity=buffer_capacity, device=self.device)
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state, mask_tensor, epsilon):
        if random.random() < epsilon:
            legal_indices = torch.nonzero(mask_tensor).flatten().tolist()
            return random.choice(legal_indices)
        with torch.no_grad():
            q_values = self.model(state.to(self.device).unsqueeze(0)).squeeze(0)
            masked_q = q_values + (1.0 - mask_tensor.to(self.device)) * -1e9
            return torch.argmax(masked_q).item()

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.buffer.sample(self.batch_size)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_model(next_states)
            masked_next_q = next_q_values + (1.0 - next_masks) * -1e9
            max_next_q = torch.max(masked_next_q, dim=1)[0]
            target_q = rewards + self.gamma * max_next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())
