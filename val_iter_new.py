import itertools, pickle
import argparse

# --- Parse Command-Line Arguments ---
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2, help="Number of swap units")
parser.add_argument("--m", type=int, default=6, help="Number of memory qubits")
parser.add_argument("--l", type=float, default=0.2, help="Arrival Rate")
args = parser.parse_args()

# Parameters
fidelity_bins = [0.75, 0.8, 0.85, 0.9, 1.0]
F_THRESH = 0.8
DECAY_MEAN = 0.95
DECAY_VARIATION = 0.02
GAMMA = 0.95
EPSILON = 1e-3
MAX_ITERS = 1000
LAMBDA = args.l
F_INITIAL = 0.85
HOLDING_PENALTY = -0.03

# Set n (swap units) and m (memory qubits)
n = args.n
m = args.m

# Bin and decay
def bin_fidelity(f):
    return max([b for b in fidelity_bins if b <= f], default=None)

def expected_decay(f):
    if f is None: return None
    decays = [f * (DECAY_MEAN + (i - 2) * (2 * DECAY_VARIATION / 4)) for i in range(5)]
    return bin_fidelity(sum(decays) / 5)

# State space
slot_states = fidelity_bins + [None]
states = list(itertools.product(slot_states, repeat=m))
V = {s: 0.0 for s in states}

# Generate disjoint swap actions
def generate_swap_actions():
    pairs = [(i, j) for i in range(m // 2) for j in range(m // 2, m)]
    actions = []
    for k in range(1, n + 1):
        for combo in itertools.combinations(pairs, k):
            flat = [x for pair in combo for x in pair]
            if len(set(flat)) == len(flat): actions.append(list(combo))
    #actions.append(None)
    actions.extend([f"discard_{i}" for i in range(m)])
    return actions

actions = generate_swap_actions()

# Swap, discard, and transitions
def perform_multi_swap(state, pairs):
    s, reward, used = list(state), 0, set()
    for i, j in pairs:
        if i in used or j in used: continue
        if s[i] is not None and s[j] is not None and min(s[i], s[j]) >= F_THRESH:
            s[i], s[j] = None, None
            reward += 1
            used |= {i, j}
    return tuple(s), reward

def discard_action(state, idx):
    s = list(state); s[idx] = None; return tuple(s)

def get_expected_next_states(state):
    decayed = [expected_decay(f) if f else None for f in state]
    empty = [i for i, f in enumerate(decayed) if f is None]
    combos = list(itertools.product([0, 1], repeat=len(empty)))
    result = {}
    for combo in combos:
        s = list(decayed); p = 1.0
        for i, bit in enumerate(combo):
            idx = empty[i]
            if bit: s[idx] = bin_fidelity(F_INITIAL); p *= LAMBDA
            else: p *= (1 - LAMBDA)
        t = tuple(s); result[t] = result.get(t, 0) + p
    return [(p, s) for s, p in result.items()]

def get_possible_transitions(state, action):
    if action is None:
        return [(p, s, 0) for p, s in get_expected_next_states(state)]
    elif isinstance(action, str) and action.startswith("discard"):
        idx = int(action.split("_")[1])
        return [(p, s, 0) for p, s in get_expected_next_states(discard_action(state, idx))]
    else:
        s2, r = perform_multi_swap(state, action)
        return [(p, s, r) for p, s in get_expected_next_states(s2)]

# Value Iteration
for it in range(MAX_ITERS):
    delta, new_V = 0, {}
    for state in states:
        best_val = -float('inf')
        for action in actions:
            val = 0
            for prob, s_next, r in get_possible_transitions(state, action):
                hold = HOLDING_PENALTY * sum(f is not None for f in s_next)
                val += prob * (r + hold + GAMMA * V[s_next])
            best_val = max(best_val, val)
        new_V[state] = best_val
        delta = max(delta, abs(V[state] - best_val))
    V = new_V
    print(f"Iteration {it}: Δ = {delta:.6f}")
    if delta < EPSILON: break

# Policy extraction
policy = {}
for state in states:
    best_a, best_val = None, -float('inf')
    for action in actions:
        val = 0
        for prob, s_next, r in get_possible_transitions(state, action):
            hold = HOLDING_PENALTY * sum(f is not None for f in s_next)
            val += prob * (r + hold + GAMMA * V[s_next])
        if val > best_val: best_val, best_a = val, action
    policy[state] = best_a

# Save
fname = f"policy_n{n}_m{m}_lambda{LAMBDA}.pkl"
with open(fname, "wb") as f: pickle.dump(policy, f)
print(f"Saved policy to {fname}")
