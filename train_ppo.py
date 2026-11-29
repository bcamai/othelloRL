import os
import argparse
import random
from collections import deque
import torch
from game.environment import PythonListEnvironment
from agents import PPOBuffer, PPOAgent
from opponents import create_opponent, sample_opponent
from logger import RunLogger, get_curriculum_phase

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")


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
    ppo_agent = PPOAgent(lr_actor, lr_critic, gamma, K_epochs, eps_clip, board_size=args.board_size, device=device)

    win_history = deque(maxlen=100)
    use_random_opening = not args.no_random_opening

    run_logger = RunLogger(
        category="train",
        run_type="ppo",
        label=args.opponent,
        config={
            "episodes": max_episodes,
            "opponent": args.opponent,
            "board_size": args.board_size,
            "depth": args.depth,
            "eval_every": args.eval_every,
            "update_every_n_episodes": update_every_n_episodes,
            "K_epochs": K_epochs,
            "eps_clip": eps_clip,
            "gamma": gamma,
            "lr_actor": lr_actor,
            "lr_critic": lr_critic,
            "random_opening": use_random_opening,
            "save_path": args.save_path,
            "device": str(device),
        },
    )

    print(f"Starting PPO training | Board: {args.board_size}x{args.board_size} | Opponent: {args.opponent} | Random opening: {use_random_opening}")

    run_status = "completed"
    try:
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
                phase = get_curriculum_phase(episode, max_episodes) if args.opponent == "curriculum" else None
                phase_str = f" | Phase {phase}/3" if phase is not None else ""
                print(f"Episode {episode}/{max_episodes}{phase_str} | Train WinRate (Last 100): {avg_win:.1f}%")
                run_logger.log_train(
                    episode=episode,
                    phase=phase,
                    win_rate_last_100=round(avg_win, 2),
                )

            if args.eval_every > 0 and episode % args.eval_every == 0:
                wr_random = evaluate_policy(ppo_agent.policy, args.board_size, "random", num_games=20, depth=args.depth)
                wr_heur = evaluate_policy(ppo_agent.policy, args.board_size, "heuristic", num_games=20, depth=args.depth)
                print(f"  [Eval @ {episode}] vs Random: {wr_random:.1f}% | vs Heuristic: {wr_heur:.1f}%")
                run_logger.log_eval(
                    episode=episode,
                    vs_random=round(wr_random, 2),
                    vs_heuristic=round(wr_heur, 2),
                )
                torch.save(ppo_agent.policy.state_dict(), args.save_path)
                run_logger.save(status="in_progress")

        torch.save(ppo_agent.policy.state_dict(), args.save_path)
        print(f"Saved model to '{args.save_path}'.")
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("\nTraining interrupted by user. Saving current progress...")
        torch.save(ppo_agent.policy.state_dict(), args.save_path)
    finally:
        log_path = run_logger.save(status=run_status)
        print(f"Saved training log to '{log_path}'.")

