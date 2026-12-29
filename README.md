# An Application of Neural Networks to Differential Games of Drone Swarms

Code of my MSc thesis in **Mathematical Engineering** at **Politecnico di Milano**
(A.Y. 2025–2026, advisor Prof. Gianni Arioli).

Several drones share the same airspace and must reach their own goals. Who should choose the routes?
A **central planner** that minimizes the total cost of the swarm, or **each drone for itself**?
The thesis measures how much selfish behavior costs the swarm and explains where the extra cost comes from,
using **differential games** for the model and **neural networks** to compute the solutions.

![Cooperative planner vs selfish drones, N = 10](figures/roundabout_N10.gif)

*Ten drones start on a circle and fly to the opposite point. Left: the cooperative planner forms a roundabout
and keeps the center free. Right: the selfish drones cut through the center and avoid each other there.*

---

## The problem

- **Players and state.** N drones with unicycle dynamics in the plane: position $p_i$ and heading $\theta_i$,
  so the state of the swarm has $3N$ variables.
- **Controls.** Speed $v_i \in [0, V_{\max}]$ and turning rate $\omega_i \in [-\Omega_{\max}, \Omega_{\max}]$,
  chosen by feedback strategies that depend on the state of the whole swarm.
- **Costs.**
  - an individual term: distance to the goal, a reward for stopping on it and the control effort;
  - a safety term between pairs: a logarithmic barrier and a soft quadratic margin;
  - a **congestion** term, a wide Gaussian of the distance between drones that enters **only the social cost**.
    Congestion is an **externality**: the swarm pays it, but not the drone that creates it.
- **Two solution concepts.**
  - *Social optimum*: a planner minimizes the social cost $J^{\mathrm{soc}}$ (an optimal control problem).
  - *Nash equilibrium*: each drone minimizes its own cost $J_i^{\mathrm{ind}}$; no drone can lower it by changing strategy alone.
- **Measure.** $\rho(N) = J^{\mathrm{eval}}(\text{Nash}) \,/\, J^{\mathrm{eval}}(\text{social optimum}) \ge 1$,
  with both profiles evaluated by the same functional.

The game has no analytical solution. Grid methods for the Hamilton–Jacobi–Bellman equation in $3N+1$ variables
suffer from the curse of dimensionality and, for the Nash equilibrium, the system of $N$ coupled Hamilton–Jacobi
equations is in general ill-posed (Bressan, 2011).

## The method

- **Policy network.** A Deep Sets network with attention, in the reference frame of each drone: it accepts any number
  of neighbors in any order. One shared network for the planner, one network per drone for the Nash profile.
- **Training.** Batches of random scenarios are simulated with an explicit Euler scheme; the cost is minimized directly
  with respect to the weights. The gradient is computed by backpropagation through time, which is the discrete
  costate equation of the Pontryagin maximum principle. Optimizer: Adam with a cosine learning rate.
- **Nash profile.** Alternating best responses: each network is updated in turn with the others frozen (stop-gradient).
- **Validation.**
  - *Exploitability test*: one drone is retrained against the others to check how much it gains by deviating.
  - *Linear-quadratic benchmark*: the same training procedure is compared with the exact solution of the Riccati equations.

## Main results

| N | 2 | 3 | 5 | 7 | 10 |
|---|---|---|---|---|---|
| ρ, evaluation scenario | 1.015 | 1.092 | 1.271 | 1.286 | 1.248 |
| ρ, 16 random configurations (mean ± sd) | 1.022 ± 0.048 | 1.101 ± 0.032 | 1.281 ± 0.021 | 1.299 ± 0.018 | 1.254 ± 0.010 |
| Extra cost per drone ΔJ/N | 0.17 | 1.38 | 6.11 | 9.00 | 10.23 |

1. **Selfish behavior costs almost nothing with 2 drones and about 25% more from 5 drones on.**
   The extra cost per drone keeps growing with the swarm.
2. **The two profiles follow opposite logics.** The planner builds a roundabout and keeps the center free; the selfish
   drones cross it all together: a spatial form of the tragedy of the commons.
3. **The cause is the externality.** Without congestion the selfish open-loop game is a potential game whose potential
   is the social cost. Retraining the planner without congestion, the excess of ρ above 1 drops by 92% for N = 3
   and by about 62% for N = 5 and 7.

**Checks.**

| | N = 3 | N = 5 | N = 7 |
|---|---|---|---|
| Exploitability of the Nash profile | 4.8% | 1.7% | 1.5% |
| Exploitability of the social optimum | 42.6% | 46.5% | 14.2% |
| ρ, linear-quadratic game: exact (Riccati) | 1.3796 | 1.3650 | 1.3455 |
| ρ, linear-quadratic game: learned | 1.3802 | 1.3656 | 1.3462 |

**Preliminary extensions.**

| Scenario | Result |
|---|---|
| Staggered take-offs | ρ stays close to the simultaneous case (N = 7: 1.234 → 1.237); the peak of congestion of the selfish drones is only delayed |
| Goals that are not antipodal | the planner keeps the roundabout, closer to the center |
| Starts at a crossroads (N = 7) | ρ = 1.205 ± 0.124 |

![Staggered take-offs, N = 7](figures/staggered_takeoffs_N7.gif)

## Repository structure

```
├── notebooks/
│   ├── 01_main_cooperative_vs_nash.ipynb       # model, training, evaluation, exploitability, LQ validation, results (Ch. 2–5.3)
│   ├── 02_extension_non_antipodal_goals.ipynb  # goals that are not antipodal (Sec. 5.4.2)
│   └── 03_extension_staggered_takeoffs.ipynb   # staggered take-offs (Sec. 5.4.1)
├── figures/                                    # animations used in this README
├── thesis/                                     # thesis and presentation (PDF)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

The notebooks are the working notebooks of the thesis: comments are in Italian and the final numbers are those reported in the thesis.

## How to run

```bash
git clone https://github.com/FrancescoColombo02/drone-swarm-differential-games.git
cd drone-swarm-differential-games
pip install -r requirements.txt
jupyter notebook notebooks/
```

- Each notebook has a flag `RUN_TRAINING`. With `False` (default) the trained networks are loaded from
  `notebooks/circle_ckpt/` (notebooks 01 and 02) or `notebooks/stag_ckpt/` (notebook 03).
  With `True` they are retrained from scratch.
- Everything runs on a CPU. Loading the trained networks and evaluating takes minutes; retraining is much slower
  (the first markdown cell of notebook 03 lists indicative times, about 1.5 h for N = 3 and 3 h for N = 5).
- Developed with Python 3.11.

## Thesis

- Title: *An Application of Neural Networks to Differential Games of Drone Swarms*
- Author: Francesco Colombo
- Advisor: Prof. Gianni Arioli
- MSc in Mathematical Engineering, Politecnico di Milano, A.Y. 2025–2026
- Thesis: [thesis/2026_12_Colombo_Thesis.pdf](thesis/2026_12_Colombo_Thesis.pdf)
- Slides of the defense (16 December 2026): [thesis/2026_12_Colombo_Presentation.pdf](thesis/2026_12_Colombo_Presentation.pdf)

### Citation

```bibtex
@mastersthesis{colombo2026drones,
  author = {Colombo, Francesco},
  title  = {An Application of Neural Networks to Differential Games of Drone Swarms},
  school = {Politecnico di Milano},
  type   = {MSc thesis in Mathematical Engineering},
  year   = {2026},
  note   = {Advisor: Prof. Gianni Arioli}
}
```

### Main references

- A. Bressan, *Noncooperative Differential Games*, Milan Journal of Mathematics 79 (2011), 357–427.
- D. Monderer, L. S. Shapley, *Potential Games*, Games and Economic Behavior 14 (1996), 124–143.
- M. Zaheer et al., *Deep Sets*, NeurIPS 2017.
- T. Roughgarden, *Selfish Routing and the Price of Anarchy*, MIT Press, 2005.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)).
The thesis and the presentation in `thesis/` are © Francesco Colombo, all rights reserved.
