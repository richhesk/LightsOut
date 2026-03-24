import requests
import uuid
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Enable debug logging for HTTP requests
import logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("urllib3").setLevel(logging.DEBUG)
logging.getLogger("requests.packages.urllib3").setLevel(logging.DEBUG)
logging.getLogger("requests").setLevel(logging.DEBUG)
logging.debug("HTTP debug logging enabled.")

API_BASE = "https://planetrandall.com/lightsout"

# --- API Client ---

def create_game(team_id, game_type="octagon_15"):
    resp = requests.post(f"{API_BASE}/api/games", json={"teamId": team_id, "gameType": game_type})
    resp.raise_for_status()
    return resp.json()["data"]

def get_game(game_id):
    resp = requests.get(f"{API_BASE}/api/games/{game_id}")
    resp.raise_for_status()
    return resp.json()["data"]

def submit_solution(game_id, team_id, moves):
    resp = requests.post(f"{API_BASE}/api/games/solution", json={
        "gameId": game_id,
        "teamId": team_id,
        "moves": moves
    })
    resp.raise_for_status()
    return resp.json()

# --- Competition API Support ---
def list_competitions():
    resp = requests.get(f"{API_BASE}/api/competitions")
    resp.raise_for_status()
    return resp.json()["data"]["competitions"]

def get_competition_game(competition_id, game_number):
    resp = requests.get(f"{API_BASE}/api/competitions/{competition_id}/games/{game_number}")
    resp.raise_for_status()
    return resp.json()["data"]

def submit_competition_solution(competition_id, game_number, team_id, moves):
    resp = requests.post(f"{API_BASE}/api/competitions/{competition_id}/games/{game_number}/solution", json={
        "teamId": team_id,
        "moves": moves
    })
    resp.raise_for_status()
    return resp.json()

# --- Generalized Matrix Builder ---
def build_matrix_general(grid):
    size = len(grid)
    N = size * size
    valid = [(r, c) for r in range(size) for c in range(size) if grid[r][c] != -1]
    idx_map = { (r, c): i for i, (r, c) in enumerate(valid) }
    A = sp.lil_matrix((len(valid), len(valid)), dtype=np.uint8)
    for i, (r, c) in enumerate(valid):
        # Toggle self
        A[i, i] = 1
        # Toggle orthogonal neighbors if valid
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr][nc] != -1:
                j = idx_map[(nr, nc)]
                A[i, j] = 1
    return A.tocsr(), valid, idx_map

# --- Generalized Solver ---
def solve_lightsout_general(grid):
    size = len(grid)
    valid = [(r, c) for r in range(size) for c in range(size) if grid[r][c] != -1]
    b = np.array([grid[r][c] for (r, c) in valid], dtype=np.uint8)
    A, valid, idx_map = build_matrix_general(grid)
    N = len(valid)
    aug = np.concatenate((A.toarray(), b.reshape(-1, 1)), axis=1) % 2
    # Forward elimination
    for col in range(N):
        sel = None
        for row in range(col, N):
            if aug[row, col] == 1:
                sel = row
                break
        if sel is None:
            continue
        if sel != col:
            aug[[col, sel]] = aug[[sel, col]]
        for row in range(col + 1, N):
            if aug[row, col] == 1:
                aug[row] ^= aug[col]
    # Back substitution
    x = np.zeros(N, dtype=np.uint8)
    for row in range(N - 1, -1, -1):
        pivot = np.where(aug[row, :N] == 1)[0]
        if len(pivot) == 0:
            continue
        col = pivot[0]
        x[col] = aug[row, N]
        for k in range(col + 1, N):
            x[col] ^= (aug[row, k] & x[k])
    moves = [ {"row": r, "col": c} for (v, (r, c)) in enumerate(valid) if x[v] == 1 ]
    return moves

# --- Lights Out Solver (5x5) ---

def build_matrix(size):
    N = size * size
    A = np.zeros((N, N), dtype=np.uint8)
    for r in range(size):
        for c in range(size):
            idx = r * size + c
            A[idx, idx] = 1
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size:
                    nidx = nr * size + nc
                    A[idx, nidx] = 1
    return A

def solve_lightsout(grid):
    size = len(grid)
    b = np.array([cell for row in grid for cell in row], dtype=np.uint8)
    A = build_matrix(size)
    # Solve Ax = b mod 2 using binary Gaussian elimination
    N = size * size
    aug = np.concatenate((A, b.reshape(-1, 1)), axis=1) % 2
    # Forward elimination
    for col in range(N):
        # Find a row with a 1 in this column
        sel = None
        for row in range(col, N):
            if aug[row, col] == 1:
                sel = row
                break
        if sel is None:
            continue  # No pivot in this column
        if sel != col:
            aug[[col, sel]] = aug[[sel, col]]
        # Eliminate below
        for row in range(col + 1, N):
            if aug[row, col] == 1:
                aug[row] ^= aug[col]
    # Back substitution
    x = np.zeros(N, dtype=np.uint8)
    for row in range(N - 1, -1, -1):
        pivot = np.where(aug[row, :N] == 1)[0]
        if len(pivot) == 0:
            continue
        col = pivot[0]
        x[col] = aug[row, N]
        for k in range(col + 1, N):
            x[col] ^= (aug[row, k] & x[k])
    moves = [ {"row": i // size, "col": i % size} for i, v in enumerate(x) if v == 1 ]
    return moves

# --- Competition Solver ---
def solve_competition(competition_id, team_id, max_games=100):
    print(f"Solving competition {competition_id} for team {team_id}")
    for game_number in range(1, max_games+1):
        try:
            game = get_competition_game(competition_id, game_number)
            grid = game["grid"]
            moves = solve_lightsout_general(grid)
            print(f"Game {game_number}: moves={len(moves)} submitting...")
            result = submit_competition_solution(competition_id, game_number, team_id, moves)
            print(f"Game {game_number} result: {result.get('message', result)}")
        except requests.HTTPError as e:
            print(f"Game {game_number}: {e}")
            break
        except Exception as e:
            print(f"Game {game_number}: Unexpected error: {e}")
            break

# --- Main Integration ---
def main():
    import sys
    team_id = "4858d1aa-78dd-490d-8b0d-9bc04af5e247"  #str(uuid.uuid4())  # Replace with persistent team ID if needed
    if len(sys.argv) > 2 and sys.argv[1] == '--competition':
        competition_id = sys.argv[2]
        solve_competition(competition_id, team_id)
        return
    print(f"Using team_id: {team_id}")
    game = create_game(team_id)
    print(f"Game created: {game['gameId']}")
    grid = game["grid"]
    # Use generalized solver for all grid types
    moves = solve_lightsout_general(grid)
    print(f"Moves to solve: {moves}")
    result = submit_solution(game["gameId"], team_id, moves)
    print(f"Submission result: {result}")

if __name__ == "__main__":
    main()

