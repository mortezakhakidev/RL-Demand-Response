# Dynamic Demand Response Framework using Apriori, RADAR, and Reinforcement Learning

## Overview
This project demonstrates a dynamic and intelligent demand response (DR) program aimed at reducing energy consumption during peak hours while ensuring fair and efficient energy allocation among residential users. The strategy combines data-driven analysis, auction-based selection, and real-time decision-making through a hybrid framework that integrates the **[Apriori algorithm](https://github.com/mortezakhakidev/Consumption-Pattern-Recognition)**, **RADAR optimization**, and **Reinforcement Learning (RL)**.

## Framework Workflow

The process is structured around a timeline leading up to the DR event, ensuring both flexibility and optimal resource management.

### Phase 1: Personalized Curtailment Lists (T - 2 hours)
Two hours before the DR event, the utility company generates personalized appliance curtailment lists for each participant. 

- These lists are created using a custom implementation of the **Apriori algorithm** (developed as part of this project).
- The algorithm mines historical consumption data to detect frequent appliance usage combinations, tailoring each list to individual user behavior.
- Each list adheres to specific household power caps, aiming to reduce waste while aligning with user preferences.

### Phase 2: Bidding and Reverse Auction (T - 1 hour)
Participants receive the proposed lists and have one hour to submit bids, indicating their willingness to curtail consumption alongside their perceived value for each combination.

- The **RADAR** algorithm is then applied to solve a reverse auction problem. 
- It selects a subset of users whose bids maximize the total perceived value while strictly staying within the system-wide power constraint.
- Initial reward distributions are computed through a numerical method that ensures incentive alignment and fairness.

> **Citation Note:** The RADAR optimization used in this phase is based on the methodology proposed by Khamesi and Silvestri [1].

### Phase 3: Real-Time Replacement via Reinforcement Learning (T - 0 hours)
Following the preliminary selection, participants are given one final hour to confirm or decline their participation.

- To maintain flexibility and system reliability, an **RL model** is activated in real time.
- If a user withdraws, the model evaluates the remaining candidates and instantly selects the most suitable replacement.
- This agent has been trained on historical participation behavior and fine-tuned using **Bayesian optimization** to dynamically adapt its policy to changing conditions.

## Key Benefits

By blending the optimization strength of RADAR with the adaptability of reinforcement learning—and guided by frequent pattern mining via Apriori—this project delivers a robust DR framework that:

- Ensures **optimal resource allocation** under strict power constraints.
- Maximizes **user satisfaction** by respecting behavioral patterns and preferences.
- Maintains **operational efficiency** and system reliability, even in the face of uncertain or changing participant decisions.

## Technologies & Algorithms Used

| Component | Role |
| :--- | :--- |
| **Apriori Algorithm** | Mining frequent appliance usage patterns from historical data to generate personalized curtailment lists. |
| **RADAR Optimization** | Solving the reverse auction problem to select the optimal subset of participants. |
| **Reinforcement Learning (RL)** | Dynamically replacing withdrawn participants to ensure system stability. |
| **Bayesian Optimization** | Fine-tuning the RL agent's policy for adaptive real-time performance. |

## References

[1] A. R. Khamesi and S. Silvestri, "Reverse Auction-based Demand Response Program: A Truthful Mutually Beneficial Mechanism," *2020 IEEE 17th International Conference on Mobile Ad Hoc and Sensor Systems (MASS)*, Delhi, India, 2020, pp. 427-436, doi: 10.1109/MASS50613.2020.00059.

**Keywords:** *Power demand, Radar, Companies, Load management, Sensor systems, Smart grids, Power systems, Incentive-based Demand Response, Perceived value User Utility, VCG-based Reverse Auction, Truthful Auction, Individual Rationality.*
