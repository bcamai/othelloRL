import random 
import copy

def generate_weighted_board(size):
    weights = [[1 for _ in range(size)] for _ in range(size)]

    for row in range(size):
        for col in range(size):
            from_edge_row = min(row, size - 1 - row)
            from_edge_col = min(col, size - 1 - col)

            if from_edge_row == 0 and from_edge_col == 0:
                weights[row][col] = 100

            elif (from_edge_row == 1 and from_edge_col == 0) or (from_edge_row == 0 and from_edge_col == 1):
                weights[row][col] = -50

            elif (from_edge_row == 1 and from_edge_col == 1):
                weights[row][col] = -50
                
            elif from_edge_row == 0 or from_edge_col == 0:
                weights[row][col] = 10

            elif from_edge_row == 1 or from_edge_col == 1:
                weights[row][col] = -2

            else:
                weights[row][col] = 1

    return weights

def _clone_env(env):
    if hasattr(env, "clone"):
        return env.clone()
    return copy.deepcopy(env)


class RandomPlayer():
    def __init__(self, color, board_size=8):
        self.color = color
        self.board_size = board_size
        
    def get_move(self, valid_moves, env):
        return random.choice(valid_moves)

class HeuristicPlayer():
    def __init__(self, color, board_size=8):
        self.color = color
        self.weights = generate_weighted_board(board_size)

    def get_move(self, valid_moves, env):
        best_moves = []
        best_score = float('-inf')

        for move in valid_moves:
            row, col = move
            score = self.weights[row][col]
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
        
        return random.choice(best_moves)


class Stochastic():
    def __init__(self, color, board_size=8, randomness=0.2):
        self.color = color
        self.randomness = randomness
        self.random_player = RandomPlayer(color, board_size)
        self.heuristic_player = HeuristicPlayer(color, board_size)

    def get_move(self, valid_moves, env):
        if random.uniform(0, 1) < self.randomness:
            return self.random_player.get_move(valid_moves, env)
        return self.heuristic_player.get_move(valid_moves, env)

class Greedy():
    def __init__(self, color, board_size=8):
        self.color = color
        self.board_size = board_size

    def get_move(self, valid_moves, env):
        best_moves = [valid_moves[0]]
        max_flips = -1

        white_before, black_before, _ = env.get_score()
        points_before = white_before if self.color == 1 else black_before

        for move in valid_moves:
            sim_env = _clone_env(env)
            sim_env.valid_moves[self.color] = valid_moves

            sim_env.apply_move(self.color, move)

            white_points, black_points, _ = sim_env.get_score()
            points_after = white_points if self.color == 1 else black_points

            flips = points_after - points_before

            if flips > max_flips:
                best_moves = [move]
                max_flips = flips
            elif flips == max_flips:
                best_moves.append(move)

        return random.choice(best_moves)


class AlphaBeta():
    TERMINAL_SCORE = 1_000_000

    def __init__(self, color, board_size=8, depth=3):
        self.color = color
        self.depth = depth
        self.weights = generate_weighted_board(board_size)

    def get_move(self, valid_moves, env):
        sim_env = _clone_env(env)
        _, best_move = self.minimax(sim_env, self.depth, float('-inf'), float('inf'), True, self.color)
        return best_move if best_move is not None else random.choice(valid_moves)
    
    def minimax(self, sim_env, depth, alpha, beta, max_player, current_turn_color):
        if depth == 0 or sim_env.finished:
            return self.evaluate_board(sim_env), None
        
        valid_moves = list(sim_env.find_valid_moves(current_turn_color))

        if len(valid_moves) == 0:
            opp_color = -1 * current_turn_color 
            opp_moves = sim_env.find_valid_moves(opp_color)

            if len(opp_moves) == 0:
                sim_env.finished = True
                return self.evaluate_board(sim_env), None

            eval_score, _ = self.minimax(sim_env, depth - 1, alpha, beta, not max_player, opp_color)
            return eval_score, None

        random.shuffle(valid_moves)
        best_move = valid_moves[0]

        if max_player:
            max_eval = float('-inf')
            for move in valid_moves:
                new_env = _clone_env(sim_env)
                new_env.apply_move(current_turn_color, move)

                eval_score, _ = self.minimax(new_env, depth - 1, alpha, beta, False, current_turn_color * -1)

                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = move
                
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval, best_move

        else:
            min_eval = float('inf')
            for move in valid_moves:
                new_env = _clone_env(sim_env)
                new_env.apply_move(current_turn_color, move)

                eval_score, _ = self.minimax(new_env, depth - 1, alpha, beta, True, current_turn_color * -1)

                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = move
                
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval, best_move

    def evaluate_board(self, env):
        if env.finished:
            white_points, black_points, _ = env.get_score()
            if self.color == 1:
                if white_points > black_points: return self.TERMINAL_SCORE
                elif black_points > white_points: return -self.TERMINAL_SCORE
                else: return 0
            else:
                if white_points < black_points: return self.TERMINAL_SCORE
                elif black_points < white_points: return -self.TERMINAL_SCORE
                else: return 0

        score = 0

        for row in range(env.board_size):
            for col in range(env.board_size):
                if env.board[row][col] == self.color:
                    score += self.weights[row][col]
                elif env.board[row][col] == -1 * self.color:
                    score -= self.weights[row][col]
        
        return score


OPPONENT_REGISTRY = {
    "random": RandomPlayer,
    "heuristic": HeuristicPlayer,
    "stochastic": Stochastic,
    "greedy": Greedy,
    "alphabeta": AlphaBeta,
}


def create_opponent(opponent_name, color, board_size=8, depth=2, randomness=0.2):
    name = opponent_name.lower().strip()
    if name not in OPPONENT_REGISTRY:
        raise ValueError(f"Unknown opponent: '{opponent_name}'. Available: {list(OPPONENT_REGISTRY.keys())}")
    cls = OPPONENT_REGISTRY[name]
    if cls is AlphaBeta:
        return cls(color=color, board_size=board_size, depth=depth)
    if cls is Stochastic:
        return cls(color=color, board_size=board_size, randomness=randomness)
    return cls(color=color, board_size=board_size)


def sample_opponent(episode, max_episodes, opp_color, board_size=8, mode="curriculum", depth=2):
    if mode != "curriculum":
        return mode, create_opponent(mode, color=opp_color, board_size=board_size, depth=depth)

    progress = episode / max(1, max_episodes)
    r = random.random()

    if progress <= 0.2:
        # Phase 1: easy opponents to learn fundamentals & corners
        if r < 0.60:
            return "random", create_opponent("random", color=opp_color, board_size=board_size)
        return "stochastic(0.5)", create_opponent("stochastic", color=opp_color, board_size=board_size, randomness=0.5)

    elif progress <= 0.6:
        # Phase 2: introduce heuristic and greedy opponents while retaining diversity
        if r < 0.15:
            return "random", create_opponent("random", color=opp_color, board_size=board_size)
        elif r < 0.50:
            return "stochastic(0.25)", create_opponent("stochastic", color=opp_color, board_size=board_size, randomness=0.25)
        elif r < 0.75:
            return "heuristic", create_opponent("heuristic", color=opp_color, board_size=board_size)
        return "greedy", create_opponent("greedy", color=opp_color, board_size=board_size)

    else:
        # Phase 3: full opponent pool including AlphaBeta tactical play
        if r < 0.10:
            return "random", create_opponent("random", color=opp_color, board_size=board_size)
        elif r < 0.35:
            return "stochastic(0.15)", create_opponent("stochastic", color=opp_color, board_size=board_size, randomness=0.15)
        elif r < 0.60:
            return "heuristic", create_opponent("heuristic", color=opp_color, board_size=board_size)
        elif r < 0.85:
            return "greedy", create_opponent("greedy", color=opp_color, board_size=board_size)
        return f"alphabeta(d={depth})", create_opponent("alphabeta", color=opp_color, board_size=board_size, depth=depth)




