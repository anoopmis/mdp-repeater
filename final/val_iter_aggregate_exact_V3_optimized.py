# EXACT_AGGREGATE_MDP_V3_OPTIMIZED
import itertools
import pickle
import argparse
import math
import random
import time
from functools import lru_cache

# ============================================================
# Aggregate-State MDP for intra-repeater swap scheduling
#
# This is a revision of val_iter_new.py.
#
# Original state:
#     (f_1, f_2, ..., f_m)
#
# Aggregate state:
#     (h_A, h_B)
#
# h_A[b] = number of A-side memories in fidelity category b
# h_B[b] = number of B-side memories in fidelity category b
#
# The last category represents an empty memory.
#
# Under the current model, memories in the same side/fidelity
# category are exchangeable. Therefore this is an exact state
# aggregation for the current symmetric model.
# ============================================================

# --- Parse Command-Line Arguments ---
parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2,
                    help="Number of swap units")
parser.add_argument("--m", type=int, default=6,
                    help="Number of memory qubits; must be even")
parser.add_argument("--l", type=float, default=0.2,
                    help="Arrival Rate")
args = parser.parse_args()

# --- Parameters ---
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

n = args.n
m = args.m

if m % 2 != 0:
    raise ValueError("m must be even because the model has m/2 memories on each side.")

# Fidelity categories:
# 0..B-1 = fidelity bins
# B       = empty
EMPTY = len(fidelity_bins)
NUM_CATEGORIES = len(fidelity_bins) + 1
K = m // 2


# ============================================================
# Fidelity functions
# ============================================================

def bin_fidelity(f):
    return max([b for b in fidelity_bins if b <= f], default=None)


def expected_decay(f):
    if f is None:
        return None

    decays = [
        f * (
            DECAY_MEAN
            + (i - 2) * (2 * DECAY_VARIATION / 4)
        )
        for i in range(5)
    ]

    return bin_fidelity(sum(decays) / 5)


# Map initial fidelity to its aggregate category.
INITIAL_BIN = fidelity_bins.index(bin_fidelity(random.uniform(F_INITIAL - 0.05, F_INITIAL + 0.05)))


# ============================================================
# Aggregate-state generation
# ============================================================

def occupancy_vectors(total, categories):
    """
    Generate all nonnegative integer vectors of length `categories`
    whose entries sum to `total`.

    Example:
        total=2, categories=3

        (0,0,2)
        (0,1,1)
        (0,2,0)
        (1,0,1)
        ...
    """
    if categories == 1:
        yield (total,)
        return

    def rec(remaining, pos, prefix):
        if pos == categories - 1:
            yield tuple(prefix + [remaining])
            return

        for x in range(remaining + 1):
            yield from rec(
                remaining - x,
                pos + 1,
                prefix + [x]
            )

    yield from rec(total, 0, [])


side_states = list(
    occupancy_vectors(K, NUM_CATEGORIES)
)

states = [
    (hA, hB)
    for hA in side_states
    for hB in side_states
]

V = {s: 0.0 for s in states}

print("=" * 72)
print("EXACT AGGREGATE MDP V3 - OPTIMIZED")
print("=" * 72)
print(f"m = {m}, n = {n}, lambda = {LAMBDA}")
print(f"Original slot-level state count: {NUM_CATEGORIES ** m:,}")
print(f"Aggregate state count:          {len(states):,}")
print(
    f"State-space reduction: "
    f"{(NUM_CATEGORIES ** m) / len(states):,.2f}x"
)


# ============================================================
# Aggregate actions
# ============================================================

def valid_pair_types(hA, hB):
    """
    Return all fidelity-bin pair types that can currently be swapped.

    Pair (a,b) means:
        one A-side memory from fidelity bin a
        one B-side memory from fidelity bin b
    """
    pairs = []

    for a, fa in enumerate(fidelity_bins):
        if fa < F_THRESH or hA[a] == 0:
            continue

        for b, fb in enumerate(fidelity_bins):
            if fb < F_THRESH or hB[b] == 0:
                continue

            pairs.append((a, b))

    return pairs


def generate_swap_actions(hA, hB):
    """
    Generate all aggregate multi-swap actions up to n swaps.

    Action representation:
        ((a,b,count), (a,b,count), ...)

    where a/b are fidelity-bin indices.

    Identical pair types are represented by a count, so we do not
    distinguish physical memory indices.
    """
    pair_types = valid_pair_types(hA, hB)

    actions = set()

    # Recursively choose how many times each pair type is used.
    def rec(pos, remaining_swaps, usedA, usedB, selected):
        if pos == len(pair_types):
            if selected:
                actions.add(tuple(selected))
            return

        a, b = pair_types[pos]

        max_count = min(
            remaining_swaps,
            hA[a] - usedA.get(a, 0),
            hB[b] - usedB.get(b, 0)
        )

        for count in range(max_count + 1):
            if count == 0:
                rec(
                    pos + 1,
                    remaining_swaps,
                    usedA,
                    usedB,
                    selected
                )
            else:
                new_usedA = dict(usedA)
                new_usedB = dict(usedB)

                new_usedA[a] = new_usedA.get(a, 0) + count
                new_usedB[b] = new_usedB.get(b, 0) + count

                new_selected = selected + ((a, b, count),)

                rec(
                    pos + 1,
                    remaining_swaps - count,
                    new_usedA,
                    new_usedB,
                    new_selected
                )

    rec(0, n, {}, {}, tuple())

    return list(actions)


def generate_discard_actions(hA, hB):
    """
    In the slot-level MDP there is one discard action per physical slot.

    In the aggregate MDP, discarding any memory in the same
    fidelity category is equivalent, so there is only one action
    per non-empty fidelity category on each side.

    Action:
        ("discard", side, bin_index)
    """
    actions = []

    for b in range(len(fidelity_bins)):
        if hA[b] > 0:
            actions.append(("discard", 0, b))

        if hB[b] > 0:
            actions.append(("discard", 1, b))

    return actions


def get_actions(state):
    """
    Include an explicit WAIT action.

    In the original slot-level implementation, an invalid swap
    effectively acts as a wait because perform_multi_swap() skips
    invalid pairs and the normal decay/arrival transition follows.
    Adding WAIT explicitly preserves that behavior while avoiding
    redundant invalid swap actions.
    """
    hA, hB = state

    actions = generate_swap_actions(hA, hB)
    actions.extend(generate_discard_actions(hA, hB))
    actions.append(("wait",))

    return actions


# ============================================================
# Aggregate state transitions
# ============================================================

def decay_histogram(h):
    """
    Deterministically decay every occupied fidelity category.

    All memories in a given bin have identical expected decay, so
    their counts are moved together.

    Empty memories remain empty.
    """
    new_h = [0] * NUM_CATEGORIES

    for b, count in enumerate(h):
        if count == 0:
            continue

        if b == EMPTY:
            new_h[EMPTY] += count
            continue

        f = fidelity_bins[b]
        f_next = expected_decay(f)

        if f_next is None:
            new_h[EMPTY] += count
        else:
            next_bin = fidelity_bins.index(f_next)
            new_h[next_bin] += count

    return tuple(new_h)


def binomial_distribution(num_empty, p):
    """
    Exact distribution of the number of new EPR arrivals among
    num_empty empty memories.
    """
    result = []

    for k_arrivals in range(num_empty + 1):
        prob = (
            math.comb(num_empty, k_arrivals)
            * (p ** k_arrivals)
            * ((1.0 - p) ** (num_empty - k_arrivals))
        )

        result.append((k_arrivals, prob))

    return result


def get_expected_next_states(state):
    """
    Exact aggregate transition under the current simulator model.

    Step 1: all occupied memories decay.
    Step 2: empty memories independently receive a new EPR with
            probability LAMBDA.

    Since all empty slots are equivalent, only the number of
    successful arrivals matters. Its distribution is binomial.
    """
    hA, hB = state

    dA = decay_histogram(hA)
    dB = decay_histogram(hB)

    empty_A = dA[EMPTY]
    empty_B = dB[EMPTY]

    result = {}

    # Number of new arrivals on each side.
    for arrivals_A, pA in binomial_distribution(empty_A, LAMBDA):
        for arrivals_B, pB in binomial_distribution(empty_B, LAMBDA):

            next_A = list(dA)
            next_B = list(dB)

            next_A[EMPTY] -= arrivals_A
            next_A[INITIAL_BIN] += arrivals_A

            next_B[EMPTY] -= arrivals_B
            next_B[INITIAL_BIN] += arrivals_B

            next_state = (tuple(next_A), tuple(next_B))
            probability = pA * pB

            result[next_state] = (
                result.get(next_state, 0.0)
                + probability
            )

    return [
        (p, s)
        for s, p in result.items()
    ]


# ============================================================
# Applying aggregate actions
# ============================================================

def apply_swap_action(state, action):
    """
    Consume the requested number of A/B memories from the specified
    fidelity bins.

    Returns:
        next_state_before_decay_arrivals, reward
    """
    hA, hB = state
    hA = list(hA)
    hB = list(hB)

    reward = 0

    for a, b, count in action:
        # A successful swap consumes the two EPR memories.
        # The physical memories become empty, matching the original
        # slot-level simulator where s[i] = s[j] = None.
        hA[a] -= count
        hB[b] -= count
        hA[EMPTY] += count
        hB[EMPTY] += count
        reward += count

    return (tuple(hA), tuple(hB)), reward


def apply_discard_action(state, action):
    """
    Discard one memory from a fidelity category.
    """
    _, side, b = action

    hA, hB = list(state[0]), list(state[1])

    if side == 0:
        if hA[b] > 0:
            hA[b] -= 1
            hA[EMPTY] += 1
    else:
        if hB[b] > 0:
            hB[b] -= 1
            hB[EMPTY] += 1

    return tuple(hA), tuple(hB)


def get_possible_transitions(state, action):
    """
    Return:
        (probability, next_state, immediate_reward)
    """
    if action == ("wait",):
        return [
            (p, s, 0)
            for p, s in get_expected_next_states(state)
        ]

    if isinstance(action, tuple) and action[0] == "discard":
        s2 = apply_discard_action(state, action)

        return [
            (p, s, 0)
            for p, s in get_expected_next_states(s2)
        ]

    # Otherwise this is an aggregate multi-swap action.
    s2, reward = apply_swap_action(state, action)

    return [
        (p, s, reward)
        for p, s in get_expected_next_states(s2)
    ]


# ============================================================
# Optimized Value Iteration
# ============================================================
#
# Main optimization:
#   1. Cache actions for every aggregate state.
#   2. Cache stochastic transitions for every post-action state.
#   3. Convert states to integer IDs so Bellman updates use lists
#      instead of repeated dictionary lookups.
#   4. Remove validate_state() from the innermost Bellman loop.
#
# The MDP itself is unchanged. These are implementation optimizations.
# ============================================================

print(f"Running value iteration over {len(states):,} aggregate states...")

# State -> integer ID
state_to_id = {s: i for i, s in enumerate(states)}
num_states = len(states)

# Precompute holding count for every state.
holding_counts = [
    sum(s[0][:EMPTY]) + sum(s[1][:EMPTY])
    for s in states
]

# Cache action generation. The aggregate state is immutable/hashable.
@lru_cache(maxsize=None)
def cached_actions(state):
    return tuple(get_actions(state))


# Cache stochastic transition distribution for a post-action state.
# This is one of the most expensive operations in the original code.
@lru_cache(maxsize=None)
def cached_expected_next_states(state):
    result = get_expected_next_states(state)

    # Convert state tuples to integer IDs once.
    return tuple(
        (prob, state_to_id[s_next])
        for prob, s_next in result
    )


def build_action_model(state):
    """
    Convert all actions of one state into compact transition records.

    Each record is:
        (action, [(probability, next_state_id, immediate_reward), ...])

    The stochastic transition for a given post-action state is cached,
    so repeated evaluations do not reconstruct binomial distributions.
    """
    records = []

    for action in cached_actions(state):

        if action == ("wait",):
            post_state = state
            reward = 0

        elif isinstance(action, tuple) and action[0] == "discard":
            post_state = apply_discard_action(state, action)
            reward = 0

        else:
            post_state, reward = apply_swap_action(state, action)

        transitions = cached_expected_next_states(post_state)

        # Precompute the complete immediate contribution:
        # reward + holding penalty after the stochastic transition.
        # This removes repeated arithmetic from every Bellman iteration.
        records.append(
            (
                action,
                tuple(
                    (
                        prob,
                        next_id,
                        reward + HOLDING_PENALTY * holding_counts[next_id]
                    )
                    for prob, next_id in transitions
                )
            )
        )

    return tuple(records)


# Build the action/transition model once.
# This is deliberately done before value iteration so that the
# expensive state/action/transition construction is not repeated
# for every Bellman iteration.
print("Precomputing aggregate action/transition model...")
precompute_start = time.perf_counter()

action_models = [None] * num_states

for i, state in enumerate(states):
    action_models[i] = build_action_model(state)

    if (i + 1) % 25000 == 0 or i + 1 == num_states:
        elapsed = time.perf_counter() - precompute_start
        print(
            f"  Prepared {i + 1:,}/{num_states:,} states "
            f"({elapsed:.1f}s)"
        )

precompute_time = time.perf_counter() - precompute_start
print(f"Precomputation time: {precompute_time:.2f}s")
print(
    f"Cached stochastic post-action states: "
    f"{cached_expected_next_states.cache_info().currsize:,}"
)

# Initial value function.
V = [0.0] * num_states

vi_start = time.perf_counter()

for it in range(MAX_ITERS):
    iteration_start = time.perf_counter()

    new_V = [0.0] * num_states
    delta = 0.0

    for state_id in range(num_states):

        best_val = -float("inf")

        for action, transitions in action_models[state_id]:

            val = 0.0

            for prob, next_id, immediate in transitions:
                val += prob * (
                    immediate
                    + GAMMA * V[next_id]
                )

            if val > best_val:
                best_val = val

        new_V[state_id] = best_val

        diff = abs(V[state_id] - best_val)
        if diff > delta:
            delta = diff

    V = new_V

    iteration_time = time.perf_counter() - iteration_start
    total_time = time.perf_counter() - vi_start

    print(
        f"Iteration {it}: Δ = {delta:.6f}, "
        f"time = {iteration_time:.2f}s, "
        f"total = {total_time:.2f}s"
    )

    if delta < EPSILON:
        print(f"Converged after {it + 1} iterations.")
        break


# ============================================================
# Policy extraction
# ============================================================

policy = {}

policy_start = time.perf_counter()

for state_id, state in enumerate(states):

    best_a = None
    best_val = -float("inf")

    for action, transitions in action_models[state_id]:

        val = 0.0

        for prob, next_id, reward in transitions:
            hold = HOLDING_PENALTY * holding_counts[next_id]

            val += prob * (
                reward
                + hold
                + GAMMA * V[next_id]
            )

        if val > best_val:
            best_val = val
            best_a = action

    policy[state] = best_a

policy_time = time.perf_counter() - policy_start

print(
    f"Policy extraction time: "
    f"{policy_time:.2f}s"
)

print()
print("=" * 72)
print("TIMING SUMMARY")
print("=" * 72)
print(f"Precomputation : {precompute_time:.2f}s")
print(f"Value iteration: {time.perf_counter() - vi_start:.2f}s")
print(f"Policy extract : {policy_time:.2f}s")

# ============================================================
# Save
# ============================================================

policy_fname = (
    f"policy_aggregate_exact_n{n}_m{m}_lambda{LAMBDA}.pkl"
)

value_fname = (
    f"value_aggregate_exact_n{n}_m{m}_lambda{LAMBDA}.pkl"
)

# Keep the original tuple-state representation in the saved value file
# so it is directly usable by comparison scripts.
value_dict = {
    states[i]: V[i]
    for i in range(num_states)
}

with open(policy_fname, "wb") as f:
    pickle.dump(policy, f)

with open(value_fname, "wb") as f:
    pickle.dump(value_dict, f)

print(f"Saved aggregate policy: {policy_fname}")
print(f"Saved aggregate values : {value_fname}")
