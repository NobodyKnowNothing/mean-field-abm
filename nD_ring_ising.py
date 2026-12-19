import random
import math


# Params
J = 1 # Global edge weight
H = 0.0 # Global agents personal preference / intrinsic bias
N = 10 # Number of agents
T = 3.0 # Noise/Temperature of updates
t = 10 # Number of monte-carlo sweeps / macro turns
z = 10 # Agent neighbours, rounds down to even


# Misc
T = max(0.1, T)
B = 1/T # Reciprocal noise used for calculation
z = max(0, min(z, N-1)) # Makes sure theres no double counting

def initialize(): # Initializes the list of agent spins
	return [1 if random.random() > 0.5 else -1 for _ in range(N)]

def local_field(agents, n): # Local field effects on probability of up spin
	if z >= N - 1: # If the graph is complete
		if N <= 1:
			return H
		return J*((sum(agents) - agents[n])/(N-1)) + H # Sums effects of all agents and subtracts itself

	total = 0.0
	half_z = z//2
	if half_z == 0:
		return H
	for i in range(1, half_z + 1):
			total += agents[(n + i) % N] + agents[(n - i) % N]
	return (J/(2*half_z)) * total + H # Rescaling total makes local field a weighted sum instead of raw sum

def adopt_prob(H_i_eff): # Computes probability of up spin via softmax
	x = -2*B*H_i_eff
	x = min(x, 708) if x>0 else max(-708, x)
	return 1/(1 + math.exp(x))

def micro_turn(agents): # Samples a random agent and evolves its state in the field
	n = random.randint(0, N - 1)
	H_i_eff = local_field(agents, n)
	P_s_i = adopt_prob(H_i_eff)
	agents[n] = (1 if (random.random() < P_s_i) else -1)

def macro_turn(agents): # Samples random agents for the total number of agents N 
	for _ in range(N):
		micro_turn(agents)

def main(): 
	agents = initialize()
	print(f"{agents}, {sum(agents)/N}")
	record = [[agents, sum(agents)/N]]
	for i in range(t):
		macro_turn(agents)
		record.append([agents, sum(agents)/N])
		print(f"{agents}, {sum(agents)/N}")
	return record
	
if __name__ == "__main__":
	main()
	
