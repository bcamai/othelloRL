import os
import argparse
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from agent import MLP, DQN_GNN
from game.environment import PythonListEnvironment
from opponents import create_opponent, sample_opponent

device = torch.device("cpu")


class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, next_mask = zip(*batch)
        return (torch.stack(state).to(device),
                torch.tensor(action, dtype=torch.long, device=device),
                torch.tensor(reward, dtype=torch.float32, device=device),
                torch.stack(next_state).to(device),
                torch.tensor(done, dtype=torch.float32, device=device),
                torch.stack(next_mask).to(device))

    def __len__(self):
        return len(self.buffer)


def select_action(model, state, mask_tensor, epsilon):
    if random.random() < epsilon:
        legal_indices = torch.nonzero(mask_tensor).flatten().tolist()
        return random.choice(legal_indices)
    else:
        with torch.no_grad():
            q_values = model(state.to(device).unsqueeze(0)).squeeze(0)
            masked_q = q_values + (1.0 - mask_tensor.to(device)) * -1e9
            return torch.argmax(masked_q).item()


def train_step(model, target_model, optimizer, buffer, batch_size, gamma):
    if len(buffer) < batch_size:
        return None

    states, actions, rewards, next_states, dones, next_masks = buffer.sample(batch_size)

    current_q = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values = target_model(next_states)
        masked_next_q = next_q_values + (1.0 - next_masks) * -1e9
        max_next_q = torch.max(masked_next_q, dim=1)[0]
        
        target_q = rewards + gamma * max_next_q * (1.0 - dones)

    # loss = nn.MSELoss()(current_q, target_q)
    loss = nn.SmoothL1Loss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


def evaluate_dqn(model, board_size, opponent_name, num_games=20, depth=2):
    model.eval()
    eval_env = PythonListEnvironment(size=board_size)
    wins = 0

    for g in range(num_games):
        agent_color = -1 if g % 2 == 0 else 1
        opponent = create_opponent(opponent_name, color=-agent_color, board_size=board_size, depth=depth)
        state, mask_tensor, raw_moves, current_color = eval_env.reset_env(random_opening=False)
        done = eval_env.finished
        winner = 0

        while not done:
            if current_color == agent_color:
                action = select_action(model, state, mask_tensor, epsilon=0.0)
                state, mask_tensor, raw_moves, current_color, winner, done = eval_env.step(action, current_color)
            else:
                opp_move = opponent.get_move(raw_moves, eval_env)
                state, mask_tensor, raw_moves, current_color, winner, done = eval_env.step_move(opp_move, current_color)

        if winner == agent_color:
            wins += 1

    model.train()
    return (wins / num_games) * 100.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN GNN Othello agent against opponents (dual-color).")
    parser.add_argument("--episodes", type=int, default=20_000, help="Total training episodes (default: 20000)")
    parser.add_argument("--opponent", type=str, default="curriculum",
                        help="Opponent mode: 'curriculum' (default), 'random', 'stochastic', 'heuristic', 'greedy', 'alphabeta'")
    parser.add_argument("--board-size", type=int, default=8, help="Training board size (default: 8)")
    parser.add_argument("--depth", type=int, default=2, help="AlphaBeta search depth (default: 2)")
    parser.add_argument("--eval-every", type=int, default=2000, help="Evaluate every N episodes (default: 2000)")
    parser.add_argument("--save-path", type=str, default="models/othello_dqn_gnn.pth", help="Output model weights path")
    parser.add_argument("--no-random-opening", action="store_true", help="Disable random openings during training")
    args = parser.parse_args()

    EPISODES = args.episodes
    BATCH_SIZE = 64
    GAMMA = 0.9995
    LR = 0.001
    TARGET_UPDATE = 10

    epsilon = 1.0
    epsilon_decay = 0.9999
    epsilon_min = 0.05

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    #model = MLP()
    #target_model = MLP()
    model = DQN_GNN(board_size=args.board_size).to(device)
    target_model = DQN_GNN(board_size=args.board_size).to(device)
    target_model.load_state_dict(model.state_dict())

    optimizer = optim.Adam(model.parameters(), lr=LR)
    buffer = ReplayBuffer()
    env = PythonListEnvironment(size=args.board_size)

    win_history = deque(maxlen=100)
    use_random_opening = not args.no_random_opening

    print(f"Starting DQN training | Board: {args.board_size}x{args.board_size} | Opponent: {args.opponent} | Random opening: {use_random_opening}")

    for episode in range(1, EPISODES + 1):
        agent_color = random.choice([-1, 1])
        opp_color = -agent_color
        _, opponent = sample_opponent(
            episode, EPISODES, opp_color,
            board_size=args.board_size, mode=args.opponent, depth=args.depth
        )

        state, mask_tensor, raw_moves, current_color = env.reset_env(random_opening=use_random_opening)
        if env.finished:
            continue

        episode_loss = []
        pending_state = None
        pending_action = None
        done = False
        winner = 0

        while not done:
            if current_color == agent_color:
                if pending_state is not None:
                    buffer.push(pending_state, pending_action, 0.0, state, 0.0, mask_tensor)
                    loss_val = train_step(model, target_model, optimizer, buffer, BATCH_SIZE, gamma=GAMMA)
                    if loss_val is not None:
                        episode_loss.append(loss_val)

                action = select_action(model, state, mask_tensor, epsilon)
                pending_state = state
                pending_action = action

                state, mask_tensor, raw_moves, current_color, winner, done = env.step(action, current_color)
            else:
                opp_move = opponent.get_move(raw_moves, env)
                state, mask_tensor, raw_moves, current_color, winner, done = env.step_move(opp_move, current_color)

        if pending_state is not None:
            if winner == agent_color:
                final_reward = 1.0
            elif winner == -agent_color:
                final_reward = -1.0
            else:
                final_reward = 0.0
            buffer.push(pending_state, pending_action, final_reward, state, 1.0, mask_tensor)
            loss_val = train_step(model, target_model, optimizer, buffer, BATCH_SIZE, gamma=GAMMA)
            if loss_val is not None:
                episode_loss.append(loss_val)

        win_history.append(1 if winner == agent_color else 0)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if episode % TARGET_UPDATE == 0:
            target_model.load_state_dict(model.state_dict())

        if episode % 100 == 0:
            avg_win = (sum(win_history) / len(win_history)) * 100 if win_history else 0
            avg_loss = np.mean(episode_loss) if episode_loss else 0
            print(f"Episode {episode}/{EPISODES} | Train WinRate (Last 100): {avg_win:.1f}% | Epsilon: {epsilon:.3f} | Loss: {avg_loss:.4f}")

        if args.eval_every > 0 and episode % args.eval_every == 0:
            wr_random = evaluate_dqn(model, args.board_size, "random", num_games=20, depth=args.depth)
            wr_heur = evaluate_dqn(model, args.board_size, "heuristic", num_games=20, depth=args.depth)
            print(f"  [Eval @ {episode}] vs Random: {wr_random:.1f}% | vs Heuristic: {wr_heur:.1f}%")
            torch.save(model.state_dict(), args.save_path)

    torch.save(model.state_dict(), args.save_path)
    print(f"Saved model to '{args.save_path}'.")

