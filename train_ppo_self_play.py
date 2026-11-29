import os
import random
from collections import deque
import torch

from game.bitboard_env import BLACK, WHITE
from game.environment import PythonBitboardEnvironment
from agents import PPOBuffer, PPOAgent
from logger import RunLogger

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")


if __name__ == "__main__":
    
    max_episodes = 25_000
    update_every_n_episodes = 20  
    K_epochs = 4                  
    eps_clip = 0.2                
    gamma = 0.99                  
    
    lr_actor = 0.0003
    lr_critic = 0.001
    save_path = "models/othello_selfplay_ppo_gnn.pth"

    os.makedirs("models", exist_ok=True)

    env = PythonBitboardEnvironment()
    ppo_agent = PPOAgent(lr_actor, lr_critic, gamma, K_epochs, eps_clip, device=device)

    run_logger = RunLogger(
        category="train",
        run_type="ppo_selfplay",
        label="8x8",
        config={
            "episodes": max_episodes,
            "board_size": 8,
            "update_every_n_episodes": update_every_n_episodes,
            "K_epochs": K_epochs,
            "eps_clip": eps_clip,
            "gamma": gamma,
            "lr_actor": lr_actor,
            "lr_critic": lr_critic,
            "random_opening": True,
            "save_path": save_path,
            "device": str(device),
        },
    )

    win_history = deque(maxlen=100)
    run_status = "completed"
    
    try:
        for episode in range(1, max_episodes + 1):
            state, mask, raw_mask, current_color = env.reset_env()

            # TODO change later random opening to utilize environment
            # state, mask, raw_mask, current_color = env.reset_env(random_opening=True)
            # if env.finished:
            #    continue

            num_random_moves = random.randint(1, 5)
            done = False
            for _ in range(num_random_moves):
                valid_moves_indices = torch.where(mask == 1.0)[0].tolist()
                if not valid_moves_indices:
                    break
                random_action = random.choice(valid_moves_indices)
                state, mask, raw_mask, current_color, winner, done = env.step(random_action, current_color)

                if done:
                    break
            if done:
                continue

            black_buffer = PPOBuffer()
            white_buffer = PPOBuffer()
            
            while True:
                action_tensor, logprob, val = ppo_agent.select_action(state, mask)
                action_idx = action_tensor.item()
                
                active_buffer = black_buffer if current_color == BLACK else white_buffer
                active_buffer.states.append(state)
                active_buffer.masks.append(mask)
                active_buffer.actions.append(action_tensor)
                active_buffer.logprobs.append(logprob)
                active_buffer.state_values.append(val)
                
                active_buffer.rewards.append(0.0)
                active_buffer.is_terminals.append(False)
                
                next_state, next_mask, next_raw_mask, next_color, winner, done = env.step(action_idx, current_color)

                state = next_state
                mask = next_mask
                current_color = next_color

                if done:
                    
                    if len(black_buffer.rewards) > 0:
                        black_buffer.is_terminals[-1] = True
                        if winner == -1:       black_buffer.rewards[-1] = 1.0   
                        elif winner == 1:    black_buffer.rewards[-1] = -1.0  
                        else:                 black_buffer.rewards[-1] = 0.0   

                    if len(white_buffer.rewards) > 0:
                        white_buffer.is_terminals[-1] = True
                        if winner == 1:      white_buffer.rewards[-1] = 1.0   
                        elif winner == -1:     white_buffer.rewards[-1] = -1.0  
                        else:                 white_buffer.rewards[-1] = 0.0   

                    for hist in [black_buffer, white_buffer]:
                        ppo_agent.buffer.extend(hist)

                    win_history.append(1 if winner == -1 else 0)
                    break

            if episode % update_every_n_episodes == 0:
                ppo_agent.update()

            if episode % 100 == 0:
                avg_win = (sum(win_history) / len(win_history)) * 100 if win_history else 0
                print(f"Episode {episode}/{max_episodes} | Black over white (Self-Play): {avg_win:.1f}%")
                run_logger.log_train(episode=episode, black_over_white_last_100=round(avg_win, 2))

            if episode % 500 == 0:
                torch.save(ppo_agent.policy.state_dict(), save_path)
                run_logger.save(status="in_progress")

        torch.save(ppo_agent.policy.state_dict(), save_path)
        print(f"Saved model to '{save_path}'.")
    except KeyboardInterrupt:
        run_status = "interrupted"
        print("\nTraining interrupted by user. Saving current progress...")
        torch.save(ppo_agent.policy.state_dict(), save_path)
    finally:
        log_path = run_logger.save(status=run_status)
        print(f"Saved training log to '{log_path}'.")
