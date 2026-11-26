import os
import argparse
import random
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from agent import ActorCriticGNN
from game.environment import PythonListEnvironment
from opponents import RandomPlayer, HeuristicPlayer, Stochastic, Greedy, AlphaBeta

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OPPONENT_REGISTRY = {
    "random": RandomPlayer,
    "heuristic": HeuristicPlayer,
    "stochastic": Stochastic,
    "greedy": Greedy,
    "alphabeta": AlphaBeta,
}

def create_opponent(opponent_name, color, board_size, depth=2):
    name = opponent_name.lower().strip()
    if name not in OPPONENT_REGISTRY:
        raise ValueError(f"Unknown opponent: '{opponent_name}'. Available: {list(OPPONENT_REGISTRY.keys())}")
    cls = OPPONENT_REGISTRY[name]
    if cls == AlphaBeta:
        return cls(color=color, board_size=board_size, depth=depth)
    return cls(color=color, board_size=board_size)


def play_match(board_size, num_games, opponent_name="random", model_path="models/othello_selfplay_ppo_gnn.pth", depth=2):
    agent = ActorCriticGNN(board_size=board_size).to(device)
    num_nodes = board_size * board_size

    # Check potential fallback paths if specified model doesn't exist directly
    if not os.path.exists(model_path):
        for alt in ["othello_selfplay_ppo_gnn.pth", "othello_self_play_ppo_gnn.pth", "models/othello_ppo_gnn.pth"]:
            if os.path.exists(alt):
                model_path = alt
                break

    try:
        state_dict = torch.load(model_path, map_location=device)
        keys_to_remove = [k for k in state_dict.keys() if 'adj_matrix' in k]
        for k in keys_to_remove:
            del state_dict[k]
            
        agent.load_state_dict(state_dict, strict=False)
        print(f"[{board_size}x{board_size}] Loaded model from '{model_path}'.")
    except Exception as e:
        print(f"[{board_size}x{board_size}] Notice: '{model_path}' not loaded ({e}). Testing with randomly initialized weights.")

    agent.eval() 
    env = PythonListEnvironment(size=board_size)
    opponent = create_opponent(opponent_name, color=1, board_size=board_size, depth=depth)
    
    wins = 0
    draws = 0
    
    print(f"[{board_size}x{board_size}] ({num_games} games) vs {opponent_name.capitalize()}")
    for game in range(num_games):
        state, mask, raw_moves, current_color = env.reset_env(random_opening=False)
        while True:
            with torch.no_grad():
                action_logits, _ = agent(state.unsqueeze(0))
                action_logits = action_logits.reshape(num_nodes)
                mask = mask.reshape(num_nodes)
                
                masked_logits = action_logits + (1.0 - mask) * -1e9
                action_idx = torch.argmax(masked_logits).item()
                #dist = Categorical(logits=masked_logits)
                #action_idx = dist.sample().item()
                
            next_state, next_mask, next_raw_moves, reward, done = env.step_against(action_idx, opponent=opponent)
            state, mask = next_state, next_mask
            
            if done:
                if reward == 1.0:
                    wins += 1
                elif reward == 0.0:
                    draws += 1
                break
                
    winrate = (wins / num_games) * 100
    losses = num_games - wins - draws
    print(f" Board: {board_size}x{board_size} vs {opponent_name.capitalize()}:")
    print(f" Win: {wins} | Draw: {draws} | Loss: {losses}")
    print(f" WinRate: {winrate:.1f}%\n")
    return {"board_size": board_size, "opponent": opponent_name, "wins": wins, "draws": draws, "losses": losses, "winrate": winrate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test GNN Othello agent across board sizes against different opponents.")
    parser.add_argument("--opponent", type=str, default="random",
                        help="Opponent to play against: 'random', 'heuristic', 'stochastic', 'greedy', 'alphabeta', or comma-separated list / 'all'")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12, 16, 24, 32],
                        help="List of board sizes to evaluate (default: 8 10 12 16 24 32)")
    parser.add_argument("--games", type=int, default=100,
                        help="Number of games per board size (default: 100)")
    parser.add_argument("--model", type=str, default="models/othello_selfplay_ppo_gnn.pth",
                        help="Path to trained model weights")
    parser.add_argument("--depth", type=int, default=2,
                        help="Search depth for AlphaBeta opponent (default: 2)")

    args = parser.parse_args()

    if args.opponent.lower() == "all":
        opponents = ["random", "heuristic", "stochastic", "greedy", "alphabeta"]
    elif "," in args.opponent:
        opponents = [o.strip() for o in args.opponent.split(",") if o.strip()]
    else:
        opponents = [args.opponent]

    for opp in opponents:
        print(f"=== Evaluating vs {opp.upper()} ===")
        for size in args.sizes:
            play_match(board_size=size, num_games=args.games, opponent_name=opp, model_path=args.model, depth=args.depth)
