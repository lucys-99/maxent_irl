Max entropy Inverse Reinforcement Learning (MaxEnt IRL) implementation in Python using OpenAI Gym's Taxi-v3 environment.
# MaxEnt IRL in Taxi-v3 Environment
This repository contains an implementation of Maximum Entropy Inverse Reinforcement Learning (MaxEnt IRL) applied to the Taxi-v3 environment from OpenAI Gym. The goal is to learn a reward function that explains the behavior of an expert policy.

## Requirements
- Python 3.10.12
- requirements.txt

## Explanations
- The code follows the MaxEnt IRL algorithm as described in the paper "Maximum Entropy Inverse Reinforcement Learning" by Ziebart et al.
- The expert policy is generated using value iteration on a predefined reward function.
- The learned reward function is compared to the ground truth reward function used to generate the expert policy.
- This code is for educational purposes and may not be optimized for performance.


## Key Definitions in Reinforcement Learning
- **State space:** The set of all possible states in the environment. For example, in a grid world, each grid cell is a state the agent can occupy.
- **Action space:** The set of all actions the agent can take. In a grid world, actions might be moving up, down, left, or right.
- **Feature:** Attributes used to describe each state. For instance, in off-road driving, features could include terrain types like sand, grass, or concrete. The total reward for a trajectory is the sum of rewards for each visited state, determined by these features.
- **Reward function:** Defined as a weighted sum of state features. When the agent visits a state, it receives a reward based on the state's features.
- **Trajectory:** A sequence of states and actions, starting from the initial state.

## Problem Setup
### Problem Statement
Suppose we have access to expert demonstrations—observed behaviors that serve as the gold standard. Our goal is to infer the reward weights that explain these behaviors. Since multiple sets of weights can match the expert's behavior, we seek the set that maximizes entropy, ensuring the least biased solution.

### Assumptions & Constraints
- Using expert data, we can compute the expected value of each feature based on the states visited by the expert. The main constraint in this IRL formulation is that the model's expected feature counts must match those observed in the demonstrations: $\sum_{\text{path } \zeta_i} P(\zeta_i) f_{\zeta_i} = \tilde{f}$
- The paper assumes that all paths with equal rewards are equally likely, and that higher-reward paths are exponentially more likely to be chosen. In other words, the probability of a path increases exponentially with its reward.
- The probabilities over all possible paths must sum to 1: $P(\zeta_i \mid \theta) = \frac{1}{Z(\theta)} e^{\theta^{\top} f_{\zeta_i}}$


### Optimization Objective
- **Likelihood of observed data under maximum entropy:**
	$$L(\theta) = \sum_{\text{examples}} \log P(\tilde{\zeta} \mid \theta, T)$$
	Here, $\tilde{\zeta}$ are the expert trajectories. The goal is to maximize the log-likelihood of these trajectories under the model's weights and the environment's transition dynamics (especially in stochastic environments).
- **Derivative of the objective:**
  
  $\begin{aligned} & \nabla_\theta \log P(\tilde{\zeta} \mid \theta)=\nabla_\theta\left(\log \left(\frac{1}{Z(\theta)} e^{\theta^{\top} f_{\tilde{\zeta}}}\right)\right) \\ & =\nabla_\theta\left(\theta^{\top} f_{\tilde{\zeta}}-\log Z(\theta)\right) \\ & =f_{\tilde{\zeta}}-\nabla_\theta \log Z(\theta)\end{aligned}$

  $\begin{aligned} & \nabla_\theta \log Z(\theta)=\frac{1}{Z(\theta)} \nabla_\theta Z(\theta) \\ & =\frac{1}{Z(\theta)} \nabla_\theta\left(\sum_\zeta e^{\theta^{\top} f_\zeta}\right) \\ & =\frac{1}{Z(\theta)} \sum_\zeta\left(e^{\theta^{\top} f_\zeta} f_\zeta\right) \\ & =\sum_\zeta \frac{e^{\theta^{\top} f_\zeta}}{Z(\theta)} f_\zeta \\ & =\sum_\zeta P(\zeta \mid \theta) f_\zeta\end{aligned}$

	The last term can be rewritten as: $\sum_\zeta P(\zeta \mid \theta, T) f_\zeta = \sum_{s_i} D_{s_i} f_{s_i}$
	Thus, $\nabla L(\theta) = \tilde{f} - \sum_{s_i} D_{s_i} f_{s_i}$. The only unknown is the state visitation frequencies $D_{s_i}$.
- The paper introduces an efficient algorithm to compute $D_{s_i}$:
	![algo1](img/algo1.png)


## Drawbacks
### 1. The Challenge of Feature Engineering

The algorithm's effectiveness relies heavily on the quality of hand-crafted features describing the environment.

- **Risk of Feature Misspecification:** If important features are omitted or poorly chosen, the algorithm cannot learn an accurate reward function. For example, if an expert avoids a road due to potholes but "road quality" is not a feature, the model may incorrectly infer a dislike for the entire neighborhood, resulting in poor generalization.

- **Infeasibility for High-Dimensional States:** This is a major modern limitation. The method is impractical for environments where states are raw data (e.g., images). In `CarRacing-v2`, the state is a `(96, 96, 3)` pixel array, making it impossible to manually define features like "distance to the next turn." Modern approaches use deep neural networks (e.g., CNNs) to automatically learn relevant features.

### 2. The Computational Cost of Repeated Planning

MaxEnt IRL uses a gradient ascent loop, and in each iteration, it must solve for the optimal policy under the current reward function.

This is the "planning bottleneck": solving the full MDP from scratch at every step is computationally expensive. The complexity grows polynomially with the number of states and actions, so this approach is only feasible for small, discrete state spaces (e.g., `Taxi-v3`). It does not scale to environments with large or continuous state spaces.

### 3. The Assumption of Expert Optimality

The algorithm assumes that expert demonstrations are (nearly) optimal, seeking a reward function that makes the expert's behavior appear as rational and goal-directed as possible.

If the expert is imperfect—making mistakes, taking suboptimal detours, or showing personal biases—MaxEnt IRL will treat these as intentional preferences. The learned reward function will rationalize the expert's errors, potentially leading to a skewed and less robust model of the true task.

### 4. Fundamental Ambiguity of the Reward Function

This is a theoretical limitation of all Inverse Reinforcement Learning, as noted in the original paper. The problem is "ill-posed" because many different reward functions can yield the same optimal policy. For example:

- Doubling all reward values does not change the optimal policy.
- Adding a constant value to the reward of every state does not change the optimal policy.