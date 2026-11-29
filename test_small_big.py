import os
import argparse
import torch
from networks import ActorCriticGNN
from game.environment import PythonListEnvironment
from opponents import create_opponent
from logger import RunLogger

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def play_match(board_size, num_games, opponent_name="random", model_path="models/othello_selfplay_ppo_gnn.pth", depth=2, random_opening=False):
    agent = ActorCriticGNN(board_size=board_size).to(device)
    num_nodes = board_size * board_size

    # Check potential fallback paths if specified model doesn't exist directly
    if not os.path.exists(model_path):
        for alt in ["models/othello_selfplay_ppo_gnn.pth", "models/othello_ppo_gnn.pth", "othello_selfplay_ppo_gnn.pth"]:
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

    wins = 0
    draws = 0
    black_wins = 0
    black_games = 0
    white_wins = 0
    white_games = 0

    print(f"[{board_size}x{board_size}] ({num_games} games, 50/50 Black & White) vs {opponent_name.capitalize()}")
    for game in range(num_games):
        agent_color = -1 if game % 2 == 0 else 1
        opp_color = -agent_color
        opponent = create_opponent(opponent_name, color=opp_color, board_size=board_size, depth=depth)

        state, mask, raw_moves, current_color = env.reset_env(random_opening=random_opening)
        done = env.finished
        winner = 0

        if done:
            white_pts, black_pts, _ = env.get_score()
            winner = -1 if black_pts > white_pts else (1 if white_pts > black_pts else 0)

        while not done:
            if current_color == agent_color:
                with torch.no_grad():
                    state_t = state.to(device).unsqueeze(0)
                    mask_t = mask.to(device).reshape(num_nodes)
                    action_logits, _ = agent(state_t)
                    action_logits = action_logits.reshape(num_nodes)

                    masked_logits = action_logits + (1.0 - mask_t) * -1e9
                    action_idx = torch.argmax(masked_logits).item()

                state, mask, raw_moves, current_color, winner, done = env.step(action_idx, current_color)
            else:
                opp_move = opponent.get_move(raw_moves, env)
                state, mask, raw_moves, current_color, winner, done = env.step_move(opp_move, current_color)

        if agent_color == -1:
            black_games += 1
        else:
            white_games += 1

        if winner == agent_color:
            wins += 1
            if agent_color == -1:
                black_wins += 1
            else:
                white_wins += 1
        elif winner == 0:
            draws += 1

    winrate = (wins / num_games) * 100
    losses = num_games - wins - draws
    black_wr = (black_wins / black_games * 100) if black_games else 0.0
    white_wr = (white_wins / white_games * 100) if white_games else 0.0

    print(f" Board: {board_size}x{board_size} vs {opponent_name.capitalize()}:")
    print(f" Win: {wins} | Draw: {draws} | Loss: {losses} | WinRate: {winrate:.1f}% (Black: {black_wr:.1f}%, White: {white_wr:.1f}%)\n")
    return {
        "board_size": board_size,
        "opponent": opponent_name,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winrate": winrate,
        "black_wr": black_wr,
        "white_wr": white_wr,
    }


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
    parser.add_argument("--random-opening", action="store_true",
                        help="Enable random openings (1-5 moves) during testing")

    args = parser.parse_args()

    if args.opponent.lower() == "all":
        opponents = ["random", "heuristic", "stochastic", "greedy", "alphabeta"]
    elif "," in args.opponent:
        opponents = [o.strip() for o in args.opponent.split(",") if o.strip()]
    else:
        opponents = [args.opponent]

    model_stem = os.path.splitext(os.path.basename(args.model))[0]
    eval_logger = RunLogger(
        category="eval",
        run_type="small_big",
        label=model_stem,
        config={
            "model_path": args.model,
            "opponents": opponents,
            "sizes": args.sizes,
            "games_per_size": args.games,
            "depth": args.depth,
            "random_opening": args.random_opening,
            "device": str(device),
        },
    )

    results = []
    run_status = "completed"
    try:
        for opp in opponents:
            print(f"=== Evaluating vs {opp.upper()} ===")
            for size in args.sizes:
                res = play_match(
                    board_size=size,
                    num_games=args.games,
                    opponent_name=opp,
                    model_path=args.model,
                    depth=args.depth,
                    random_opening=args.random_opening,
                )
                results.append(res)
                eval_logger.add_result(res)
                eval_logger.save(status="in_progress")
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("\nEvaluation interrupted by user. Saving partial results...")
    finally:
        if len(results) > 1:
            print("=== SUMMARY ===")
            print(f"{'Opponent':<12} {'Board':<8} {'WinRate':>8} {'Black':>8} {'White':>8} {'W/D/L':>14}")
            print("-" * 62)
            for r in results:
                board_str = f"{r['board_size']}x{r['board_size']}"
                wdl = f"{r['wins']}/{r['draws']}/{r['losses']}"
                print(f"{r['opponent']:<12} {board_str:<8} {r['winrate']:>7.1f}% {r['black_wr']:>7.1f}% {r['white_wr']:>7.1f}% {wdl:>14}")

        log_path = eval_logger.save(status=run_status)
        print(f"Saved eval log to '{log_path}'.")

