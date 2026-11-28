# BVB — Binary Vector Boost

**A small, criterion-vector advantage rule for agent reinforcement learning.**

By **Chunhui Li** and **Churui Peng**, City University of Hong Kong (Dongguan).  
Contact: **72501004@cityu-dg.edu.cn**

[Read the algorithm paper](paper/BVB.pdf) · [Core implementation](bvb.py) · [CPU checks](verify.py)

## The idea

Evaluate a complete rollout with a vector of binary checks. Within a group sampled from the **same initial input**, reward the rollouts that nobody dominates and penalize the others through group centering.

A vector dominates another when it is at least as good on every coordinate and strictly better on at least one. Equal vectors do not dominate each other. BVB uses only the nondominated frontier, not a full ranking of all layers.

For one group of $G$ rollouts:

$$z_i=\mathbf{1}\{\nexists j:\mathbf{b}_j\succ\mathbf{b}_i\},\qquad p=\frac{1}{G}\sum_{j=1}^{G}z_j,\qquad A_i=z_i-p.$$

- $i$ and $j$ index rollouts from the same input; $\mathbf b_i$ is rollout $i$'s binary criterion vector.
- $\succ$ denotes strict coordinate-wise dominance; $\mathbf1$ is the indicator function.
- $z_i$ is the frontier label, $p$ is the fraction of frontier rollouts, and $A_i$ is the rollout's policy advantage.
- Repeated vectors count separately in the group mean. There is **no standard-deviation normalization**.
- If every rollout is nondominated, all advantages are zero. There is no resampling or cross-input pooling.
- Every action row of a complete rollout receives the same advantage. Loss weights give each complete rollout equal total token weight.

Example with eight rollouts, showing three varying criteria:

| Pattern | Count | Advantage per rollout |
| --- | ---: | ---: |
| `000` | 4 | −0.125 |
| `001` | 2 | −0.125 |
| `011` | 1 | −0.125 |
| `111` | 1 | +0.875 |

## Quick start

Python 3.10 or newer and PyTorch are required. A GPU is not required for the example or checks.

```bash
git clone https://github.com/FLAT-L/BVB.git
cd BVB
python -m pip install -r requirements.txt
python example.py
python verify.py
```

The CPU checks exercise binary thresholds, same-input grouping, repeated patterns, zero-advantage groups, trajectory-equal weighting, loss/gradient consistency across microbatches, and optimizer-state restoration in a small synthetic run. They do not start training on a server.

## Files

| File | Purpose |
| --- | --- |
| `bvb.py` | Criterion adapter, frontier advantages, complete-rollout weighting, clipped policy loss, and optional rollout archive |
| `example.py` | Executable eight-rollout example using the same `prepare` function |
| `verify.py` | CPU numerical checks of the actual implementation |
| `paper/BVB.pdf` | Algorithm-only manuscript; the experiments section is intentionally empty |
| `CITATION.cff` | Author and citation metadata |

This release contains the algorithm and its batch-level training integration. It does not bundle a language model, datasets, a rollout engine, or a complete distributed training launcher. An existing trainer supplies sampled action rows and policy log probabilities.

## Connecting a trainer

`prepare(batch, step)` accepts an object with `batch` and `non_tensor_batch` attributes. A lightweight example is in `verify.sample`.

`batch.batch` contains the tensor fields:

```text
responses, input_ids, position_ids, attention_mask, old_log_probs
```

`batch.non_tensor_batch` contains one entry per **active action row**:

| Field | Meaning |
| --- | --- |
| `uid` | Initial-input group identifier, shared by independently sampled rollouts of that input |
| `traj_uid` | Complete-rollout identifier, shared across all its interaction rows |
| `bvb_mode` | Integer encoding of its binary vector; a negative value denotes unavailable verification evidence |
| `bvb_score` | Original task score, used only for metrics |
| `bvb_won` | Original task-success flag, used only for metrics |

The implementation groups rows by `traj_uid`, compares complete rollouts within each `uid`, and returns training tensors plus metrics. Missing verification evidence is omitted from advantage construction and counted separately; task metrics still include those sampled trajectories.

The returned `advantages` are final: **do not run scalar-reward GRPO centering or normalization on them again**. Keep `old_log_probs` frozen during the update. Pass the returned `bvb_weight`, the valid output-token mask, and current/old log probabilities to `actor_loss`. Each weight already includes the complete-rollout token denominator and the actual number of used rollouts; do not add a second microbatch average. Action rows may be partitioned into minibatches without replacing the rollout-level denominator.

`actor_loss` uses the standard token-ratio clipped policy objective with an optional entropy term. It does not add a KL penalty. It assumes supplied masks and probabilities correspond to the same generated tokens and sampling temperature.

## Included eight-criterion adapter

`vector(infos, done, goal_id)` implements a WebShop-style adapter. Coordinates are stored in this order, from the most significant bit to the least significant bit:

1. Product type reaches the evaluator's full-match level.
2. At least half of required attributes match.
3. All required attributes match.
4. At least half of required options match.
5. All required options match.
6. The price constraint is satisfied.
7. At least half of action replies pass the environment's `is_action_valid` check.
8. All action replies pass that check.

Empty attribute/option requirements are treated as satisfied. If the trajectory has not completed a purchase, the first six bits are zero and the action-format bits are retained. A completed purchase requires matching `goal_identity`, `purchase_completed`, `r_type`, `attribute_results`, `option_results`, and `price_constraint_satisfied` evidence. See `verify.py` for concrete dictionaries and edge cases.

The last two bits inherit the host environment's check; they do not necessarily mean the action executed successfully. In the originating WebShop integration, this check also required complete thought/action tags and no Chinese characters. The adapter itself does not parse text or enforce a language rule.

The paper describes the general binary-vector rule. This released adapter and its diagnostic counters use eight criteria. Different verifiers can supply their own encoded outcomes, with corresponding changes to task-specific diagnostic counters.

Set `BVB_ROLLOUT_DIR` only if optional compressed rollout/label archival is desired. By default no archive is written. Archival failures produce a warning rather than interrupting optimization.

## Paper and related work

The manuscript specifies the method, a worked example, and finite-group mathematical properties. It contains no experimental results or performance claims and does not yet have an arXiv identifier.

BVB's clipped objective builds on [PPO](https://arxiv.org/abs/1707.06347), and its sampling setting is related to [GRPO](https://arxiv.org/abs/2402.03300). The training interface was developed alongside [verl-agent / GiGPO](https://github.com/langfengQ/verl-agent). Relevant vector-feedback methods include [POLPO](https://arxiv.org/abs/2611.19064) and [ParetoPO](https://arxiv.org/abs/2606.16111); see the paper for the distinction between frontier labels, partial-order likelihood, and layered ranking.

## License and citation

Released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

```bibtex
@misc{li_peng_bvb_2026,
  title = {Binary Vector Boost: Simple Frontier-Based Advantages for Multi-Criterion Agent Learning},
  author = {Li, Chunhui and Peng, Churui},
  year = {2026},
  howpublished = {Algorithm manuscript and software},
  url = {https://github.com/FLAT-L/BVB}
}
```
