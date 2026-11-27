import os
import argparse
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from game.environment import PythonListEnvironment
from agent import ActorCriticGNN
from opponents import create_opponent, sample_opponent

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")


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
    def __init__(self, lr_actor, lr_critic, gamma, K_epochs, eps_clip, board_size=8):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs

        self.buffer = PPOBuffer()

        self.policy = ActorCriticGNN(board_size=board_size).to(device)
        self.optimizer = optim.Adam([
            {'params': self.policy.gcn1.parameters(), 'lr': lr_actor},
            {'params': self.policy.gcn2.parameters(), 'lr': lr_actor},
            {'params': self.policy.gcn3.parameters(), 'lr': lr_actor},
            {'params': self.policy.input_proj.parameters(), 'lr': lr_actor},
            {'params': self.policy.dummy_node_init, 'lr': lr_actor},
            {'params': self.policy.actor_head.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic_head.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCriticGNN(board_size=board_size).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def select_action(self, state, mask):
        state = state.to(device)
        mask = mask.to(device)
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
            
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        # NOTE Do not normalize reward since critic output is (-1, 1)
        # rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.buffer.states, dim=0).to(device).detach()
        old_masks = torch.stack(self.buffer.masks, dim=0).to(device).detach()
        old_actions = torch.stack(self.buffer.actions, dim=0).to(device).detach()
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).to(device).detach()
        old_state_values = torch.stack(self.buffer.state_values, dim=0).to(device).detach()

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


def evaluate_policy(policy, board_size, opponent_name, num_games=20, depth=2):
    policy.eval()
    eval_env = PythonListEnvironment(size=board_size)
    wins = 0

    for g in range(num_games):
        agent_color = -1 if g % 2 == 0 else 1
        opponent = create_opponent(opponent_name, color=-agent_color, board_size=board_size, depth=depth)
        state, mask, raw_moves, current_color = eval_env.reset_env(random_opening=False)
        done = eval_env.finished
        winner = 0

        while not done:
            if current_color == agent_color:
                with torch.no_grad():
                    logits, _ = policy(state.to(device).unsqueeze(0))
                    logits = logits.squeeze(0)
                    masked_logits = logits + (1.0 - mask.to(device)) * -1e9
                    action_idx = torch.argmax(masked_logits).item()
                state, mask, raw_moves, current_color, winner, done = eval_env.step(action_idx, current_color)
            else:
                opp_move = opponent.get_move(raw_moves, eval_env)
                state, mask, raw_moves, current_color, winner, done = eval_env.step_move(opp_move, current_color)

        if winner == agent_color:
            wins += 1

    policy.train()
    return (wins / num_games) * 100.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO GNN Othello agent against opponents (dual-color).")
    parser.add_argument("--episodes", type=int, default=25_000, help="Total training episodes (default: 25000)")
    parser.add_argument("--opponent", type=str, default="curriculum",
                        help="Opponent mode: 'curriculum' (default), 'random', 'stochastic', 'heuristic', 'greedy', 'alphabeta'")
    parser.add_argument("--board-size", type=int, default=8, help="Training board size (default: 8)")
    parser.add_argument("--depth", type=int, default=2, help="AlphaBeta search depth (default: 2)")
    parser.add_argument("--eval-every", type=int, default=2500, help="Evaluate every N episodes (default: 2500)")
    parser.add_argument("--save-path", type=str, default="models/othello_ppo_gnn.pth", help="Output model weights path")
    parser.add_argument("--no-random-opening", action="store_true", help="Disable random openings during training")
    args = parser.parse_args()

    max_episodes = args.episodes
    update_every_n_episodes = 20
    K_epochs = 4
    eps_clip = 0.2
    gamma = 0.99

    lr_actor = 0.0003
    lr_critic = 0.001

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    env = PythonListEnvironment(size=args.board_size)
    ppo_agent = PPOAgent(lr_actor, lr_critic, gamma, K_epochs, eps_clip, board_size=args.board_size)

    win_history = deque(maxlen=100)
    use_random_opening = not args.no_random_opening

    print(f"Starting PPO training | Board: {args.board_size}x{args.board_size} | Opponent: {args.opponent} | Random opening: {use_random_opening}")

    for episode in range(1, max_episodes + 1):
        agent_color = random.choice([-1, 1])
        opp_color = -agent_color
        _, opponent = sample_opponent(
            episode, max_episodes, opp_color,
            board_size=args.board_size, mode=args.opponent, depth=args.depth
        )

        state, mask, raw_moves, current_color = env.reset_env(random_opening=use_random_opening)
        if env.finished:
            continue

        episode_buffer = PPOBuffer()
        done = False
        winner = 0

        while not done:
            if current_color == agent_color:
                action_tensor, logprob, val = ppo_agent.select_action(state, mask)
                episode_buffer.states.append(state)
                episode_buffer.masks.append(mask)
                episode_buffer.actions.append(action_tensor)
                episode_buffer.logprobs.append(logprob)
                episode_buffer.state_values.append(val)
                episode_buffer.rewards.append(0.0)
                episode_buffer.is_terminals.append(False)

                state, mask, raw_moves, current_color, winner, done = env.step(action_tensor.item(), current_color)
            else:
                opp_move = opponent.get_move(raw_moves, env)
                state, mask, raw_moves, current_color, winner, done = env.step_move(opp_move, current_color)

        if len(episode_buffer.rewards) > 0:
            episode_buffer.is_terminals[-1] = True
            if winner == agent_color:
                episode_buffer.rewards[-1] = 1.0
            elif winner == -agent_color:
                episode_buffer.rewards[-1] = -1.0
            else:
                episode_buffer.rewards[-1] = 0.0

            ppo_agent.buffer.extend(episode_buffer)

        win_history.append(1 if winner == agent_color else 0)

        if episode % update_every_n_episodes == 0:
            ppo_agent.update()

        if episode % 100 == 0:
            avg_win = (sum(win_history) / len(win_history)) * 100 if win_history else 0
            print(f"Episode {episode}/{max_episodes} | Train WinRate (Last 100): {avg_win:.1f}%")

        if args.eval_every > 0 and episode % args.eval_every == 0:
            wr_random = evaluate_policy(ppo_agent.policy, args.board_size, "random", num_games=20, depth=args.depth)
            wr_heur = evaluate_policy(ppo_agent.policy, args.board_size, "heuristic", num_games=20, depth=args.depth)
            print(f"  [Eval @ {episode}] vs Random: {wr_random:.1f}% | vs Heuristic: {wr_heur:.1f}%")
            torch.save(ppo_agent.policy.state_dict(), args.save_path)

    torch.save(ppo_agent.policy.state_dict(), args.save_path)
    print(f"Saved model to '{args.save_path}'.")

