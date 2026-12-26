# QuantForge search protocol

QuantForge runs fresh controlled searches. The controller enforces a fixed model, calibration data, metric, budget and operand format. The API supplies research proposals and tensor programs. An interrupted run can reuse its own completed evaluations.

## Protocols

| Configuration | Starting program | Visible target | Transfer policy |
|---|---|---|---|
| [Production](../configs/production.json) | [Bare GPTQ](../src/quantforge/programs/gptq.py) | Qwen3-4B Fit-3 | A paired Llama-3.1-8B comparison for a fresh, safe improvement over its parent |
| [Matched comparison](../configs/comparison.json) | Bare GPTQ | Qwen3-4B Fit-3 | Evaluate the final champion after the search |
| [RTN study](../configs/rtn.json) | [RTN](../src/quantforge/programs/rtn.py) | Qwen3-4B WikiText-2 PPL | Single lineage with private Llama-3.1-8B checkpoints every 20 calls |

The comparison configuration runs the QuantForge arm. The repository contains no third-party search implementation. The RTN checkpoints use the last fully adjudicated champion at each boundary. Held-out checkpoints and the final comparison are outside the search budget. For independent repeats, use distinct seeds and workspaces. All scores are minimized.

## API and seed control

[The prompt module](../src/quantforge/agents/prompts.py) contains the complete role instructions, phase templates and JSON context builder used here. [The client](../src/quantforge/agents/api.py) uses HTTP POST to `/chat/completions`. It never shells out to an interactive coding assistant. Each role accepts `model` or `model_env`, `base_url` or `base_url_env`, `key_env`, and optional `temperature`, `reasoning_effort`, `max_completion_tokens` and `send_seed`. Environment-based settings take precedence. Keep literal credentials out of configuration files.

The default base is `https://api.openai.com/v1`. Use HTTPS for remote providers. Plain HTTP is accepted only on loopback. Inputs sent to the provider include program text, visible model statistics and prior decisions. Use an endpoint authorized for these inputs.

The default calibration seed is always 0. The search configuration seed controls the optional API seed. For zero-based round index `i`, phase index `j` in `choose, plan, code, analyze` and correction attempt `k`, the request seed is `seed + 16*i + 4*j + k`. Enable `send_seed` for providers that accept it. Transport retries repeat the same body. Sampling may vary even with identical seeds. Provider-reported prompt, completion, cached and reasoning token counts are grouped by role. Missing reports are counted separately. Cached and reasoning tokens can already be included in their parent totals.

## One round

1. **Choose.** The [controller](../src/quantforge/search/engine.py) maintains executable programs and unresolved questions separately. Each question points to a parent. Open questions are sorted by descending priority (0–3), then ascending insertion ID. The proposer chooses an eligible question with a rationale. A different choice also selects a different parent when appropriate. Production can revisit admitted branches. RTN restricts the frontier to the incumbent.
2. **Plan.** The proposer specifies a change, a focal explanation, competitors, predictions and an allowed control pool. It selects a separating subset before the coding call. The controller checks that selection and the remaining budget. Each local metric compares against the same parent's local slice.
3. **Implement.** The coding agent receives the selected parent source and registered plan. It returns the candidate and all proposed control programs. The [contract checker](../src/quantforge/search/contracts.py) checks syntax, signatures, target scope and control differences. Invalid proposals return for correction up to three attempts per phase.
4. **Freeze and measure.** The controller saves a content-addressed packet before execution. The packet binds the program, parent, residual, suggested controls, predictions, execution probe and evaluator identity. The evaluator runs in a child process without API credentials. Exponents, W4 decoding and actual A4 operands are checked at the evaluator boundary.
5. **Analyze.** The proposer receives the observed signature and target result. It selects an evidence-compatible verdict, states its reason and specifies the next code requirement. The controller persists this decision before calling the transfer evaluator.
6. **Retain and reopen.** The controller applies the protocol-specific acceptance rule, preserves unaffected questions, and opens the requested follow-up on the admitted child or restored parent. A retained child also gets a fresh question based on its remeasured residuals.

## Editable interface

The two seed files are programs in a [bounded Python expression language](../src/quantforge/programs/tensor.py). The interpreter evaluates a straight-line tensor graph. It provides no Python imports, attributes, file operations or arbitrary bytecode. This defines the search space of the public implementation. The discovery space is limited by the exposed operations and hook locations.

| Function | Input | Output or effect |
|---|---|---|
| `transform(x,w)` | Calibration rows and weight | Identity, one invertible 32×32 matrix per block, or a column permutation and transform |
| `reconstruct(x,w)` | Transformed inputs and weights | Decoded BF16 matrix, E2M1 codes and per-block exponents |
| `statistics(x,w,q)` | Inputs, transformed weights and decoded weights | Optional block-local activation metadata |
| `activate(x,state)` | Runtime input and metadata | Strict E2M1 values at the original block exponents |
| `calibrate(y,target)` | Sampled branch output and its BF16 target on the same input | Optional scalar or channel metadata |
| `recover(y,state)` | Attention or MLP projection output and its metadata | Corrected branch output |

Bare GPTQ starts with a 1% mean-diagonal ridge, inverse-Hessian feedback, nearest activations, identity geometry and identity recovery. RTN replaces reconstruction with independent nearest rounding. All seven projection roles use the same program. An activation or recovery change may include its paired statistics function. A control may differ from the candidate in exactly one declared function. Dead assignments are rejected. The [executor](../src/quantforge/programs/executor.py) validates operands and shapes. Use isolated, resource-limited workers for untrusted suggestions. The interpreter cannot bound the memory cost of every legal tensor expression.

## Control selection and evidence

For each control the proposer predicts `lower`, `same` or `higher` for every registered explanation. A local control runs on at most 256 tokens from the first calibration window at the configured layer and projection. The optional independent probe uses the second window. Reported metrics include relative squared output, weight and activation errors, and relative squared recovery displacement. The tolerance is absolute. The local recovery diagnostic exercises the declared computation on the selected projection. A full run applies recovery at the two output branches.

[The Eq. 12 solver](../src/quantforge/search/controls.py) first removes explanation pairs distinguished by the primary condition. It enumerates subsets of up to 16 proposed controls, checks that every remaining pair is distinguished and minimizes total cost. Ties prefer fewer controls, then lexicographically sorted IDs. Each control costs one evaluator call in these configurations. The certificate contains the pairwise distinction matrix and selected IDs. Optimality is relative to the submitted pool and predictions. The solver cannot certify the completeness of the pool or the truth of scientific predictions.

| Verdict | Required successor response |
|---|---|
| Supported | Extend or compose the mechanism |
| Target only | Repair the explanation |
| Mediator only | Repair transfer to the target |
| No effect | Retire the parent-equivalent intervention |
| Unresolved | Introduce a new distinguishing control |
| Unsafe | Reject the candidate and restore its parent |

Each successor inherits a target scope and a concrete research requirement. The controller checks a live program change and a preregistered numeric predicate on the measured execution path. Scientific adequacy of a formula remains a proposer judgment. A positive target result can be retained even when the explanation is unsupported.

## Budget and transfer

The starting score and BF16 references are uncharged. An independent full evaluation (F), local control (C), separately executed probe (P), failed entry check (E) or paired transfer comparison (G) consumes one call. A failed primary entry replaces F with E. A probe computed from a primary result has no additional charge. A cached condition with the same complete execution identity is reused. Formatting, comments and function order are ignored when comparing programs. Unsafe and parent-equivalent candidates are retired for the same parent. Budgets reserve room for a possible production gate before launching a packet.

For production, the candidate must pass the execution contract and strictly lower visible Fit-3 versus **its parent** on a fresh assessment. The gate passes only if that same candidate strictly lowers transfer Fit-3 versus that same parent. The API receives only the pass/fail decision. An unavailable comparison cannot admit the candidate. An admitted child may remain in the archive without becoming champion. Promotion additionally requires a strictly lower visible score than the incumbent. A reused visible score never triggers another gate.

## Resume and independently evaluate

```bash
quantforge search --config configs/production.json --run runs/discovery --steps 1
quantforge audit --run runs/discovery
quantforge evaluate --config configs/production.json --program runs/discovery/best.py --suite fit3
```

Run state, proposed programs, usage and packets live under the user-selected workspace. `audit` checks local hashes, control selection, lineage, charges, gating and promotions. It checks local consistency without providing an external timestamp. Reusing a workspace requires matching code, configuration, model and data identities. Keep these inputs immutable during a run. A single-writer lock prevents concurrent updates.

If an evaluator was interrupted without a result, first confirm it has stopped. `quantforge resolve --run runs/discovery` marks that call failed and keeps its charge. Rerun the original search command to resume. Use a fresh workspace if the initial baseline itself failed. `quantforge evaluate` rebuilds the exported program on the visible model outside the search budget and needs no API key.
