import random
import math


# Params
J = 1 # Global edge weight
H = 0.0 # Global agents personal preference / intrinsic bias
N = 10 # Number of agents
T = 1.0 # Noise/Temperature of updates
t = 10 # Number of monte-carlo sweeps / macro turns

# Misc
B = 1/T # Reciprocal noise used for calculation

def initialize():
	return [1 if random.random() > 0.5 else -1 for _ in range(N)]


def local_field(agents, n):
	return J*agents[(n + 1) % N] + J*agents[(n - 1) % N] + H

def adopt_prob(H_i_eff):
	return 1/(1 + math.exp(-2*B*H_i_eff))

def micro_turn(agents):
	n = random.randint(0, N - 1)
	H_i_eff = local_field(agents, n)
	P_s_i = adopt_prob(H_i_eff)
	agents[n] = (1 if (random.random() < P_s_i) else -1)

def macro_turn(agents):
	for _ in range(N):
		micro_turn(agents)

def main():
	agents = initialize()
	print(agents)
	for i in range(t):
		macro_turn(agents)
		print(f"{agents}, {sum(agents)/N}")
	
if __name__ == "__main__":
	main()
	
