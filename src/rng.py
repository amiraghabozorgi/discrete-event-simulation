"""Park-Miller generator with jump-ahead partitions for reproducible experiments."""

MODULUS = 2**31 - 1
MULTIPLIER = 16807
BLOCK = 1_000_000
REPS = 50
STREAMS = ("interarrival", "service", "routing")
GROUPS = ("main", "sweep", "validation", "comparison", "pilot", "diagnostics", "fit")


def seeds_for(seed, group, rep):
    """Use only the first half-period so antithetic complements remain disjoint."""
    if type(seed) is not int or not 0 < seed < MODULUS:
        raise ValueError("Seed must be an integer in [1, 2147483646].")
    if type(rep) is not int or not 1 <= rep <= REPS:
        raise ValueError(f"Replication index must be in [1, {REPS}].")
    slot = (GROUPS.index(group) * REPS + rep - 1) * len(STREAMS)
    if (slot + len(STREAMS)) * BLOCK > (MODULUS - 1) // 2:
        raise ValueError("Stream allocation exceeds half the generator period.")
    return {
        name: seed * pow(MULTIPLIER, (slot + i) * BLOCK, MODULUS) % MODULUS
        for i, name in enumerate(STREAMS)
    }


class LCG:
    def __init__(self, seed):
        if type(seed) is not int or not 0 < seed < MODULUS:
            raise ValueError("Invalid Park-Miller state.")
        self.state = seed
        self.draws = 0

    def rand(self):
        if self.draws >= BLOCK:
            raise RuntimeError("Random stream exhausted. Reduce the run length.")
        self.draws += 1
        self.state = MULTIPLIER * self.state % MODULUS
        return self.state / MODULUS


class StreamRNG:
    def __init__(self, seeds, antithetic=False):
        self.streams = {key: LCG(value) for key, value in seeds.items()}
        self.antithetic = antithetic

    def u(self, stream):
        value = self.streams[stream].rand()
        return 1.0 - value if self.antithetic else value
