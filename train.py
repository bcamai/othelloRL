import os
import argparse
import random
from collections import deque
import numpy as np
import torch
from networks import MLP, DQN_GNN
from agents import DQNAgent
from game.environment import PythonListEnvironment
from opponents import create_opponent, sample_opponent
from logger import RunLogger, get_curriculum_phase

device = torch.device("cpu")


def evaluate_dqn(dqn_agent, board_size, opponent_name, num_games=20, depth=2):
    dqn_agent.model.eval()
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
                action = dqn_agent.select_action(state, mask_tensor, epsilon=0.0)
                state, mask_tensor, raw_moves, current_color, winner, done = eval_env.step(action, current_color)
            else:
                opp_move = opponent.get_move(raw_moves, eval_env)
                state, mask_tensor, raw_moves, current_color, winner, done = eval_env.step_move(opp_move, current_color)

        if winner == agent_color:
            wins += 1

    dqn_agent.model.train()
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

    # model_cls = MLP
    model_cls = DQN_GNN
    dqn_agent = DQNAgent(
        lr=LR,
        gamma=GAMMA,
        batch_size=BATCH_SIZE,
        board_size=args.board_size,
        device=device,
        model_cls=model_cls,
    )
    env = PythonListEnvironment(size=args.board_size)

    win_history = deque(maxlen=100)
    use_random_opening = not args.no_random_opening

    run_logger = RunLogger(
        category="train",
        run_type="dqn",
        label=args.opponent,
        config={
            "episodes": EPISODES,
            "opponent": args.opponent,
            "board_size": args.board_size,
            "depth": args.depth,
            "eval_every": args.eval_every,
            "batch_size": BATCH_SIZE,
            "gamma": GAMMA,
            "lr": LR,
            "target_update": TARGET_UPDATE,
            "epsilon_decay": epsilon_decay,
            "epsilon_min": epsilon_min,
            "model_cls": model_cls.__name__,
            "random_opening": use_random_opening,
            "save_path": args.save_path,
            "device": str(device),
        },
    )

    print(f"Starting DQN training | Board: {args.board_size}x{args.board_size} | Opponent: {args.opponent} | Random opening: {use_random_opening}")

    run_status = "completed"
    try:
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
                        dqn_agent.buffer.push(pending_state, pending_action, 0.0, state, 0.0, mask_tensor)
                        loss_val = dqn_agent.train_step()
                        if loss_val is not None:
                            episode_loss.append(loss_val)

                    action = dqn_agent.select_action(state, mask_tensor, epsilon)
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
                dqn_agent.buffer.push(pending_state, pending_action, final_reward, state, 1.0, mask_tensor)
                loss_val = dqn_agent.train_step()
                if loss_val is not None:
                    episode_loss.append(loss_val)

            win_history.append(1 if winner == agent_color else 0)
            epsilon = max(epsilon_min, epsilon * epsilon_decay)

            if episode % TARGET_UPDATE == 0:
                dqn_agent.update_target()

            if episode % 100 == 0:
                avg_win = (sum(win_history) / len(win_history)) * 100 if win_history else 0
                avg_loss = float(np.mean(episode_loss)) if episode_loss else 0.0
                phase = get_curriculum_phase(episode, EPISODES) if args.opponent == "curriculum" else None
                phase_str = f" | Phase {phase}/3" if phase is not None else ""
                print(f"Episode {episode}/{EPISODES}{phase_str} | Train WinRate (Last 100): {avg_win:.1f}% | Epsilon: {epsilon:.3f} | Loss: {avg_loss:.4f}")
                run_logger.log_train(
                    episode=episode,
                    phase=phase,
                    win_rate_last_100=round(avg_win, 2),
                    epsilon=round(epsilon, 4),
                    loss=round(avg_loss, 5),
                )

            if args.eval_every > 0 and episode % args.eval_every == 0:
                wr_random = evaluate_dqn(dqn_agent, args.board_size, "random", num_games=20, depth=args.depth)
                wr_heur = evaluate_dqn(dqn_agent, args.board_size, "heuristic", num_games=20, depth=args.depth)
                print(f"  [Eval @ {episode}] vs Random: {wr_random:.1f}% | vs Heuristic: {wr_heur:.1f}%")
                run_logger.log_eval(
                    episode=episode,
                    vs_random=round(wr_random, 2),
                    vs_heuristic=round(wr_heur, 2),
                )
                torch.save(dqn_agent.model.state_dict(), args.save_path)
                run_logger.save(status="in_progress")

        torch.save(dqn_agent.model.state_dict(), args.save_path)
        print(f"Saved model to '{args.save_path}'.")
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("\nTraining interrupted by user. Saving current progress...")
        torch.save(dqn_agent.model.state_dict(), args.save_path)
    finally:
        log_path = run_logger.save(status=run_status)
        print(f"Saved training log to '{log_path}'.")

