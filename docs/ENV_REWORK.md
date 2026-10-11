# HIVEX environment rework procedure

How to rework one HIVEX environment so that it trains well, its multi-agent interaction is real and
demonstrated, its results are reproducible, and every paper claim about it is true. Distilled from
the Ocean Plastic Collection (OPC, July 2026) and Wind Farm Control (WFC, October 2026) reworks.
The full WFC record, with the audit, design decisions and every number, is
`hivex-unity-project-wind-farm-control/WFC_REWORK.md`; use it as the worked example.

Repos:

| Role | Path |
|---|---|
| Unity project per environment | `D:\dev\hivex-unity-project-<environment>` |
| Training pipelines, configs, players, tools, results | `D:\dev\hivex` |
| Paper | `D:\dev\hivex-paper` (`main.tex`; reviews in `ICML_2026_Review.md`, `NeurIPS_2026_AI4GOOD_workshop.md`) |

Branches: `task-reward-redesign` in the Unity repo, `<env>-rework` in hivex and in the paper.

---

## Status

| Environment | State | Next |
|---|---|---|
| Wind Farm Control | Done: physics, tasks, baselines, ablations, MAPPO, held-out, paper. Branches pushed, not merged. | Release: Linux player, `hivex-environments`, `hivex-results`; `WFC_process.pdf` |
| Ocean Plastic Collection | Reworked on `task-reward-redesign` (pushed, not merged); nothing propagated (configs, player, paper, results still old) | Phases 4-6, then check it against the reviewer criteria below (references, ablations, seeds) |
| Wildfire Resource Management | Not started | Phase 0 |
| Drone-Based Reforestation | Not started | Phase 0 |
| Aerial Wildfire Suppression | Not started. Local test results do not match the AWS row in the paper's results figure | Phase 0; find out which results are canonical |

---

## What every environment must answer (from the reviews)

Each point needs evidence in the paper, not only a description.

- [ ] **Why is it multi-agent?** Name each coupling (physics, reward, information) and show its
      effect with an ablation that switches it off. WFC: no wakes, own reward only, no neighbour
      observations.
- [ ] **What is a good return?** Random, no-op and rule-based reference returns per task and level;
      returns on a stated, normalised range.
- [ ] **What does the agent actually do?** An environment metric that is not a training statistic
      (WFC replaced "Policy Loss" with Farm Efficiency, Wake Loss and Damage), logged for every task.
- [ ] **How certain are the numbers?** 3 independent training seeds, mean and standard deviation,
      test on held-out seeds.
- [ ] **Does it generalise?** Held-out structure, not only held-out seeds (WFC: policies trained on
      random layouts tested on the fixed layouts).
- [ ] **Beyond PPO?** At least independent PPO against MAPPO (TorchRL pipeline), same budget.
- [ ] **What makes a setting hard?** Say which factor (coupling strength, observability, sparsity).
- [ ] **How realistic is it?** Ground the dynamics in cited models where possible; state the
      simplifications in the limitations.
- [ ] **Does scaling hold?** If agent counts vary: retrain per count, per-agent returns, a reference
      policy per count, error bars.

---

## Phase 0. Recon

- [ ] Read every `Agent` subclass, manager and scene manager. List the env params read from
      `EnvironmentParameters` and what each actually does (WFC: several were hardcoded and ignored).
- [ ] From the agent prefab: `VectorObservationSize`, stacks, `BranchSizes`, `MaxStep`,
      `DecisionPeriod`, sensors. Note prefab variants and which scene is in the build.
- [ ] List tasks (enum and index) and the exact reward code path of each.
- [ ] Pull the hivex configs (ML-Agents, TorchRL, RLlib) and the old baseline test returns; read the
      training curves from tfevents (value near step 0 approximates a random policy).
- [ ] Read the paper sections for the environment: main text, spec table, reward equations, task
      list and reward-scale table, limitations, results figures and their numbers.
- [ ] Map the reviewer comments to this environment.
- [ ] Write a "paper claims vs code does" table. Every mismatch becomes a code fix or a paper fix.

## Phase 1. Diagnose each task

- [ ] **Reward decomposition and range.** Terms, magnitudes, theoretical maximum, random-policy value.
- [ ] **Degenerate optimum.** Does doing nothing, parking, oscillating or a sprint score well?
- [ ] **Saturation.** Does the old baseline sit near the maximum while random already scores a lot?
      Then the task teaches little.
- [ ] **Is it multi-agent?** Does any agent's reward or observation depend on another agent's action?
- [ ] **Learnability.** Can the agent observe every quantity its reward depends on, in a frame where
      the right action is easy to read? (WFC: avoid_damage did not learn until the yaw error was
      observed directly, as a nacelle vane would measure it.) Does gamma cover the delay between an
      action and its effect? (WFC: 0.5 deg per step needs gamma 0.99, the old 0.9 was too short.)
- [ ] **Reward scale.** ML-Agents release 19 PPO does not normalise advantages; per-step rewards of
      order 1e-3 drown in the entropy bonus. Aim for per-step rewards of order 0.05 (WFC: return =
      100 x episode mean).
- [ ] **Episode lifecycle.** Who ends episodes, fixed horizon or not, lockstep reset of the shared
      world, `MaxStep` consistent with the manager.
- [ ] **Determinism.** World dynamics must step with the Academy (not `Update`), and all randomness
      must come from a seeded generator.
- [ ] **Per-step cost and diagnostics.** O(N*M) scans per step; which stats exist and whether they
      are populated for every task.

## Phase 2. Design (decide with the user before implementing)

- [ ] Present the open decisions as a short list of options with a recommendation; record the
      choice in the environment's rework record.
- [ ] **Prototype the incentive offline before writing C#.** A few lines of Python with the same
      equations show whether the intended behaviour pays off at all and by how much (WFC: realistic
      wake deflection gave 0.5-3% from steering, too little to learn; a prevailing wind made wakes
      frequent enough to matter).
- [ ] **Check reward mixing with a best-response analysis** when the reward mixes own and team terms:
      what do selfish learners converge to compared with the team optimum? (WFC: own weight 0.5 kept
      35-50% of the steering gain, 0.25 about 85%.)
- [ ] One `TaskConfig` resolved from the task enum (horizon, termination, which terms are on).
- [ ] Every coupling is an env param that can be switched off (WFC: `wake`,
      `neighbour_observations`, `own_power_weight`). This gives ablations and curricula for free.
- [ ] Fixed-size observations: k nearest neighbours with a present flag and zero padding, so every
      agent count uses the same network. Old `.onnx` models become invalid; say so.
- [ ] Sub-tasks that isolate one skill, or one coupling, for ablations.
- [ ] Built-in reference policies behind an env param (`reference_policy`: 0 agent, 1 random,
      2 rule-based), so references come from the same player as the results.
- [ ] Diagnostics that separate "learned the skill" from "farmed the reward".

## Phase 3. Implement

- [ ] Step the world once per Academy step from `Academy.Instance.AgentPreStep`, subscribed before
      the agents exist; end all agents together with `EpisodeInterrupted` at a fixed horizon; also
      subscribe the world reset to `OnEnvironmentReset`.
- [ ] Seed per arena from the env `seed` (or the trainer seed) plus an offset from the worker's
      `--mlagents-port`, so parallel workers see different but reproducible worlds.
- [ ] Delete dead paths (single-agent and communication variants, data writers, per-step logs,
      legacy scenes); gate all visuals and UI on `training == false`.
- [ ] Keep serialized references when renaming fields (`[FormerlySerializedAs]`); update
      `VectorObservationSize` in every remaining prefab.
- [ ] Repo-relative local package paths in `Packages/manifest.json` (`file:../../packages/...`).
- [ ] Demo-mode visuals that show the couplings (WFC: wake outlines whose glow follows the wake
      strength, gust waves as enlarged wind arrows), and the `-screenshotDir <dir>
      -screenshotEvery <steps>` player flags for figures and visual checks.
- [ ] Editor smoke-test configs per task in `packages/ml-agents-release_19/config/ppo/`.
- [ ] Commit on `task-reward-redesign` with messages that list the per-task changes.

## Phase 4. Validate

- [ ] Build a headless player in batch mode (`Unity.exe -batchmode -nographics -quit -projectPath
      ... -buildWindows64Player <exe>`); the Editor must be closed.
- [ ] Reference returns (random, no-op, rule-based) for every task and level, 8 episodes each.
- [ ] 2M-step PPO smoke runs on the hardest settings: curves rise, diagnostics move the right way,
      no NaN, episode length equals the horizon, learned behaviour beats the rule-based reference.
- [ ] When a change should not affect a task, prove it: same seed, same returns to the last digit.
- [ ] Profile with the player's `ML-Agents/Timers/*_timers.json` (`TimerStack` is internal, so custom
      timers are not possible; headless root self time covers the world step).
- [ ] Look at the demo mode: no exceptions in `Player.log`, visuals react. Use the player's own
      screenshots; never capture the desktop.
- [ ] Explain the change against the old baseline in one paragraph.

## Phase 5. Experiments for the paper

Tools: `hivex/tools/wfc/` (driver, reference evaluator, scalar extraction, figures). Generalise
them per environment by changing the job lists and the plotted tags.

- [ ] Full grid: every task x level x 3 seeds, seed 5000 + run id for training, 6000 + run id for
      testing, test 10 episodes with learning off. Run 6 jobs in parallel with 4 envs each
      (`run_baselines.py`, resumable; failed jobs: move the broken run folder aside and rerun).
- [ ] Ablations: one coupling off at a time, paired with the full model on the same seeds.
- [ ] Held-out structure: train on one distribution (random layouts, some difficulty levels), test
      on unseen ones without further training.
- [ ] Algorithm comparison: TorchRL independent PPO against MAPPO at the same agent-step budget
      (`run_coordination.py`). The TorchRL default `eval_max_steps` is 1000; set it per environment.
- [ ] Scalability (if applicable): retrain per agent count; a reference policy per count.
- [ ] Budget: about 1 h per 4M-step run, 6 in parallel; WFC's full set (99 runs) took about 15 h.
- [ ] Keep superseded results next to the new ones (`results/<Env>_pre_rework`,
      `results/_<reason>_pre_<fix>`), never overwrite them.

## Phase 6. Propagate

- [ ] hivex: ML-Agents and TorchRL configs (tasks, observation size, gamma, `num_envs`,
      `test_max_steps`), README notes, player rebuilt into `dev_environments/Hivex_<Env>_win`
      (keep the old one as `_pre_rework`). Never rebuild a player while runs use it.
- [ ] Paper: main description with the multi-agent paragraph, spec table, reward equations, task
      list and reward-scale table, reference-return table, results (splice the environment's row
      into the composite figure and crop the old one, so other environments stay as published),
      ablation table, discussion, limitations, hyperparameters, appendix figures, suite task count.
      Compile with `latexmk` and fix overfull tables.
- [ ] Rework record and memory notes: what changed, why, numbers, what is open.
- [ ] Push the branches. Release steps (Linux player, `hivex-environments`, `hivex-results`) and
      merging are the user's.

---

## Tooling gotchas

- Shell heredocs in this setup can drop backslashes; write Python edit scripts to a file first,
  especially for LaTeX.
- Python environments: the ML-Agents conda env (`hivex-research-mlagents`) reads tfevents but its
  numpy is too old for matplotlib; plot with the system Python. The hivex `.venv` runs TorchRL (CPU).
- `mlagents-learn` occasionally dies at start-up or shutdown under heavy load (broken pipe). Rerun
  the job after moving its folder aside.
- The ML-Agents pipeline used to give every repeat the same seed; fixed in `utils.py`
  (seed + run id). The other environments' published repeats predate that fix.
- `wandb` is optional: the TorchRL pipeline writes `metrics.jsonl` per run.
