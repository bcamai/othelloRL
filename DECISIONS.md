# Architectural Decision Log (DECISIONS.md)

Rejestr kluczowych decyzji projektowych w repozytorium `othelloRL` (format lekki ADR).
Każdy wpis ma unikalne ID (`DEC-NNN`), datę (`YYYY-MM-DD`), kontekst, uzasadnienie i kompromisy (trade-offs).

---

## DEC-001 — Przełączenie `train_ppo.py` i `train.py` na `PythonListEnvironment`
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `train_ppo.py`, `train.py`, `game/environment.py`
* **Decyzja:** Zastąpienie `PythonBitboardEnvironment` (tylko 8×8) środowiskiem `PythonListEnvironment` w skryptach treningowych przeciwko przeciwnikom.
* **Dlaczego:**
  1. Wszyscy przeciwnicy w `opponents.py` (`HeuristicPlayer`, `Stochastic`, `Greedy`, `AlphaBeta`) operują na listowej reprezentacji planszy (`(row, col)`, `env.board[r][c]`, `env.board_size`) i nie są kompatybilni z 64-bitowym bitboardem.
  2. Umożliwia trening GNN na dowolnym rozmiarze planszy (`--board-size`), nie tylko na 8×8.
* **Kompromis (wydajność):** W benchmarku (`tests/bench_opponents.py`) na 8×8 `BitboardEnv` robi `~0,56 ms/grę` (~0,2 min / 25k gier), a `ListEnv` przez `play_turn` `~4,0 ms/grę` (~1,7 min / 25k gier — m.in. dlatego, że `game_ended()` wylicza legalne ruchy dla obu stron). W skali całego treningu 25 000 epizodów głównym wąskim gardłem pozostaje jednak forward/backward PyTorcha w GNN. Dla przyszłego MCTS (setki symulacji na ruch) na 8×8 nadal warto będzie wykorzystać `C_Environment`.

---

## DEC-002 — Uniwersalna pętla na oba kolory (`env.step` / `env.step_move`) zamiast `step_against`
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `game/environment.py`, `train_ppo.py`, `train.py`, `test_small_big.py`
* **Decyzja:** Zastąpienie w treningu i testach wywołania `step_against()` (agent na sztywno jako Czarne) uniwersalną pętlą na `env.step()` / `env.step_move()` z losowaniem koloru agenta (`-1` lub `1`) w treningu oraz 50/50 w testach.
* **Dlaczego:**
  1. Całkowicie eliminuje bug z `random_opening=True`, gdzie nieparzysta liczba ruchów otwarcia oddawała turę Białym, a `step_against` wymuszało ruch Czarnych (powodując nielegalne ruchy i spadek win rate PPO do 25–32%).
  2. Agent uczy się grać zarówno jako pierwszy (Czarne), jak i drugi gracz (Białe) — kluczowe przed przejściem na AlphaZero/MCTS.
  3. Testy w `test_small_big.py` są uczciwsze (w Othello kolor ma znaczenie dla win rate) i raportują osobno `Black` oraz `White`.
* **Kompromis:** W `train.py` (DQN) pętla wymaga jawnego trzymania `(pending_state, pending_action)`, aby wrzucać przejście do `ReplayBuffer` dopiero wtedy, gdy tura wróci do agenta lub gra się zakończy.

---

## DEC-003 — Szybkie `Board.clone()` zamiast `copy.deepcopy(env)` w przeciwnikach
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `game/list_env.py`, `opponents.py`
* **Decyzja:** Dodanie lekkiej metody `Board.clone()` (płytkie kopiowanie wierszy `[row[:] for row in self.board]` + `Board.__new__`) i zastąpienie nią `copy.deepcopy(env)` w `Greedy` oraz `AlphaBeta`.
* **Dlaczego:** `copy.deepcopy` w każdym węźle drzewa Minimax było głównym wąskim gardłem treningu przeciwko `Greedy` i `AlphaBeta`.
* **Zmierzony efekt (`tests/bench_opponents.py`):**
  * `Greedy`: z `~10,3 ms` do `~5,0 ms/grę` (z pełnym `play_turn`; samo kopiowanie ok. 4× szybsze)
  * `AlphaBeta (depth=2)`: z `~65,4 ms` do `~15,3 ms/grę` (~4,3× szybciej)
  * `AlphaBeta (depth=3)`: z `~272 ms` do `~78,5 ms/grę` (~3,5× szybciej)

---

## DEC-004 — Naprawa `Board.game_ended()` oraz skali `AlphaBeta.TERMINAL_SCORE`
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `game/list_env.py`, `opponents.py`
* **Decyzja:**
  1. Usunięcie short-circuit evaluation w `Board.game_ended()` (zawsze wyliczaj ruchy obu kolorów przed `if`).
  2. Podniesienie `AlphaBeta.TERMINAL_SCORE` z `±1000` do `±1_000_000` oraz klonowanie `env` w korzeniu `AlphaBeta.get_move`.
* **Dlaczego:**
  1. Wcześniejsze `len(find_valid_moves(curr)) == 0 and len(find_valid_moves(-curr)) == 0` pomijało aktualizację ruchów przeciwnika, przez co `play_turn()` widziało pustą listę dla Białych i oddawało wszystkie tury Czarnym (wykryte w `tests/test_environment.py`).
  2. Na dużych planszach (np. 32×32) maksymalna suma wag heurystycznych wynosi `3128` > `1000`, więc `AlphaBeta` mogło wycenić niezakończoną pozycję wyżej niż wygraną. Klonowanie w korzeniu gwarantuje, że symulacja nigdy nie zmutuje prawdziwego `env`.

---

## DEC-005 — 3-fazowe Curriculum Learning i okresowa ewaluacja w treningu
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `opponents.py`, `train_ppo.py`, `train.py`
* **Decyzja:** Wprowadzenie funkcji `sample_opponent` dzielącej trening na 3 fazy trudności:
  * 0–20% epizodów: `Random` (60%) + `Stochastic(0.5)` (40%)
  * 20–60%: `Random` (15%) + `Stochastic(0.25)` (35%) + `Heuristic` (25%) + `Greedy` (25%)
  * 60–100%: `Random` (10%) + `Stochastic(0.15)` (25%) + `Heuristic` (25%) + `Greedy` (25%) + `AlphaBeta(depth=2)` (15%)
* **Dlaczego:**
  1. Stopniowe podnoszenie trudności pozwala sieci najpierw nauczyć się podstaw (narożniki, unikanie pól X/C), zanim zmierzy się z `Heuristic`/`AlphaBeta`.
  2. Pozostawienie 10–15% słabszych przeciwników w późnych fazach zapobiega *catastrophic forgetting*.
  3. Udział `AlphaBeta(depth=2)` ograniczony do 15% w fazie 3 to kompromis między jakością taktyczną a czasem treningu (~1500 gier × 15 ms ≈ 22 s na cały bieg 25k epizodów).
  4. Okresowa ewaluacja (`vs Random` i `vs Heuristic`) daje stabilny punkt odniesienia niezależny od zmieniającej się w trakcie treningu puli przeciwników.

---

## DEC-006 — Losowe rozstrzyganie remisów w przeciwnikach
* **Data:** 2026-11-27
* **Branch:** `experimental`
* **Pliki:** `opponents.py`
* **Decyzja:** W `HeuristicPlayer` i `Greedy` losowanie spośród ruchów o równym najwyższym wyniku (`random.choice(best_moves)`), a w `AlphaBeta` tasowanie kolejności `valid_moves`.
* **Dlaczego:** Wcześniej przy remisie (np. symetryczne otwarcia) boty wybierały pierwszy element z `list(set)`, czyli zależny od hasha w Pythonie i zawsze ten sam. Losowe rozbijanie remisów zwiększa różnorodność gier podczas treningu i testów.

---

## DEC-007 — Rozdzielenie `agent.py` na `networks.py` i `agents.py` (oraz `ReplayBuffer` → `DQNBuffer`)
* **Data:** 2026-11-29
* **Branch:** `experimental`
* **Pliki:** `networks.py`, `agents.py`, `train.py`, `train_ppo.py`, `train_ppo_self_play.py`, `test_small_big.py`, `tests/test_training_loops.py`
* **Decyzja:**
  1. Zmiana nazwy `agent.py` na `networks.py` (w konwencji `snake_case`, bez kolizji z katalogiem `models/` na wagi `.pth`) — przechowuje wyłącznie architektury sieci neuronowych (`MLP`, `DQN_GNN`, `ActorCriticGNN`, przyszłe `ActorCriticCNN`).
  2. Utworzenie `agents.py` ze wspólnymi klasami algorytmów RL: `PPOBuffer`, `PPOAgent`, `DQNBuffer` (wcześniej `ReplayBuffer`) oraz `DQNAgent`.
  3. Uogólnienie `PPOAgent` (rozdzielenie `lr_critic` od `lr_actor` przez sprawdzenie `critic_head`, bez sztywnych nazw warstw `gcn1..gcn3`) i jawne przekazywanie `device` oraz `model_cls`.
* **Dlaczego:** Eliminuje duplikację `PPOBuffer`/`PPOAgent` między `train_ppo.py` a `train_ppo_self_play.py`, porządkuje `DQN` w jedną klasę oraz przygotowuje czysty grunt pod podpinanie kolejnych architektur (np. `ActorCriticCNN`) i `AlphaZero` bez kopiowania kodu.

---

## DEC-008 — Centralne logowanie treningów i ewaluacji w JSON (`logs/train/`, `logs/eval/`)
* **Data:** 2026-11-29
* **Branch:** `experimental`
* **Pliki:** `logger.py`, `train_ppo.py`, `train_ppo_self_play.py`, `train.py`, `test_small_big.py`, `.gitignore`, `tests/test_logger.py`
* **Decyzja:**
  1. Utworzenie wspólnego modułu `logger.py` (`RunLogger`) zapisującego strukturalne logi JSON do `logs/train/<typ>_<etykieta>_<timestamp>.json` oraz `logs/eval/<typ>_<model>_<timestamp>.json` (z metadanymi `git_branch`, `git_commit`, `git_dirty`, `config`, `duration_sec`, `status`).
  2. Dodanie `logs/` do `.gitignore`, zapisywanie postępu przy checkpointach i w bloku `try...except KeyboardInterrupt...finally` oraz wyświetlanie aktualnej fazy curriculum (`Phase 1/3..3/3`) w konsoli.
  3. Pozostawienie szybkich unit testów (`tests/`) bez logowania do `logs/` (powtarzalne w ~1s; do pilnowania lepiej używać `pre-commit` lub CI).
* **Dlaczego:** Umożliwia porównywanie kolejnych runów, rysowanie wykresów z plików JSON i natychmiastową identyfikację wersji kodu/konfiguracji, z której pochodzi dany wynik — bez mieszania wygenerowanych logów z kodem źródłowym w `tests/` ani psucia importów przez przenoszenie skryptów `train*.py`.


