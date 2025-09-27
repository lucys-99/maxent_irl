# Final Group Project Guidelines
**Topic: Explorations in Maximum Entropy Inverse Reinforcement Learning**

**Posted:** September 25, 2025

---

### 1. Introduction & Project Philosophy 🚀

The goal is to gain a deep, hands-on understanding of Inverse Reinforcement Learning (IRL) by implementing, analyzing, and extending the foundational Maximum Entropy (MaxEnt) IRL algorithm.

**Project Philosophy:** This is an **explorational, research-oriented project**. You will discover that implementing a research paper is not always straightforward. The original 2008 algorithm can be unstable and sensitive to hyperparameters. This is expected! The primary goal is not just to get a "working" implementation, but to investigate *why* it works (or doesn't) and experiment with modifications to improve it.

The TAs will provide guidance to clarify concepts from the paper and point you in the right research direction, but will not be able to help with specific implementation or debugging issues. 

---

### 2. Core Task: Deconstructing `Taxi-v3` with IRL 🚕

Your testbed for this project will be the `Taxi-v3` environment from the `gymnasium` library.

The project is broken into two phases: building a baseline and then conducting your research extension.

#### **Phase 1: Baseline Implementation**

Your first objective is to build an implementation of the MaxEnt IRL algorithm.

1.  **Feature Engineering:** Create a function that maps each of the 500 states in `Taxi-v3` to a feature vector. A good starting feature set is:
    * Successful drop-off (binary goal feature).
    * Successful pick-up (binary sub-goal feature).
    * Negative distance to the passenger.
    * Negative distance to the destination.
    * A constant action cost (to encourage efficiency).

2.  **Create a Synthetic Expert:**
    * Define a "ground truth" set of weights for your features.
    * Create a reward function by combining your features and ground-truth weights.
    * Solve for the optimal policy using **Value Iteration**. This optimal policy is your "expert agent."

3.  **Generate Demonstrations:** Use your expert policy to generate a dataset of at least 200 "expert trajectories."

4.  **Implement MaxEnt IRL:** Write the main gradient ascent loop to learn the reward weights from the demonstrations. You are encouraged to use open source code in your implementation, but you must cite the sources and able to explain the code in your report.

5.  **Analyze the Baseline:** Compare the recovered weights to your ground-truth weights. It is very likely they will not match perfectly and may be unstable. This is the expected result and the starting point for your research.

#### **Phase 2: Extension & Improvement (The Research Component)**

This is the most important part of your project. Your group will choose **at least one** of the following research directions to investigate, implement, and analyze.

* **Direction 1 (Algorithmic Stability 🧪):** The basic gradient ascent can be unstable. Implement and test modifications to improve the stability of the learning process.
    * **Ideas:** L2 Regularization, decaying learning rate, or momentum in the gradient update.
    * **Analysis:** How do these changes affect the stability of the learned weights and the final loss? Provide plots and discuss the trade-offs.

* **Direction 2 (Advanced Feature Engineering 🧠):** The quality of IRL depends entirely on the features. Design a new, different set of features for the `Taxi-v3` problem.
    * **Ideas:** Add a feature that penalizes the agent for being on a pickup/drop-off location when it's not the correct one. What about a feature for fuel consumption?
    * **Analysis:** Justify your new feature design. Compare the performance and recovered weights of your new feature set against the baseline. Does it learn a more robust policy?

* **Direction 3 (Learning from a Suboptimal Expert 🤖):** Real-world experts are not always perfect. Create a "noisy" or suboptimal expert.
    * **Ideas:** Use a **Q-learning agent that has not fully converged** or an expert policy that takes a random `epsilon` action 5-10% of the time.
    * **Analysis:** How well does MaxEnt IRL perform when learning from imperfect demonstrations? Does it learn to rationalize the expert's mistakes?

* **Direction 4 (Ambitious: A New Environment 🗺️):** Adapt your entire pipeline, including your stability improvements and feature engineering, to a different discrete `gymnasium` environment like `FrozenLake-v1` or `CliffWalking-v0`.

---
### 6. Resources

* Ziebart et al., "Maximum Entropy Inverse Reinforcement Learning" (2008) - The foundational paper.
* `gymnasium` library documentation: [https://gymnasium.farama.org/](https://gymnasium.farama.org/)
* `Taxi-v3` environment: [https://gymnasium.farama.org/environments/toy_text/taxi/](https://gymnasium.farama.org/environments/toy_text/taxi/)