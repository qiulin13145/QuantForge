# QuantForge

The [proposer](../src/quantforge/agents/prompts.py) formulates the hypothesis, competing predictions, interventions and success criteria. The coder writes Python. The [controller](../src/quantforge/search.py) registers each experiment before execution and keeps two lists, one of programs with measured scores and one of open questions.

## Evaluation environment

Build a local dependency image with Docker on the evaluation host. On GPU, use a compatible CUDA driver and NVIDIA container runtime. Set `device` to `cpu` for CPU runs.

```bash
docker build -t quantforge-worker:local - <<'DOCKER'
FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.8.0 transformers==4.57.1 accelerate==1.11.0 numpy==1.26.4 pyarrow==18.1.0
DOCKER
```

Use a dedicated evaluation host and [input directories](data.md) readable by UID 65534. The [launcher](../src/quantforge/evaluator.py) runs generated Python in a disposable network-disabled container. It stages the program, experimental code, shared MX operations and scoring code, and mounts one model and its inputs read-only. Only a newly requested projection cache needs a writable directory. Keep credentials, private data and source checkouts outside input directories.

## Program interface

Begin with the [GPTQ](../src/quantforge/seed/gptq.py) or [RTN](../src/quantforge/seed/rtn.py) program. The coder edits the complete Python source by replacing unique strings. A fresh main program starts from the selected parent. Each control independently edits the main program.

- `quantize(model, windows, device, install)` controls calibration. Call `install(projection, inputs)` once for each of the seven projections per layer.
- `fit(inputs, w)` returns weight codes, block exponents and the state needed by the activation rule.
- `activate(x, state)` returns the pre-round operand, activation codes and block exponents. Codes are uint8 in 0–15. Each group of 32 elements has one int16 exponent in −127 to 127.
- An optional `finalize(model, windows, device)` runs after installation and can fit parameters or attach model hooks.

Set `freeze` in a fresh plan to save the fitted projections for later experiments. Use this when calibration only installs projections and the activation state contains tensors or basic Python values. Keep all subsequent edits inside the standalone `finalize` function. The worker restores matching projections in the same run and applies the edited function. Changes to upstream code produce a new cache key. Transfer scoring and standalone evaluation rebuild independently.

## Writing an experiment

Name a site such as `0.q_proj` for a default local experiment. The worker shares two BF16 input windows and the original weight across conditions. It measures relative squared weight, activation and output errors and the maximum count of activation code changes per block. A separate probe uses the second window.

For other observables the coder supplies an ordinary Python module defining `measure(lab, program)`. It returns a dictionary of finite scalars. Define `probe(lab, program)` for a separate execution check. Both functions run against the selected program and its comparison parent. A control uses the same measurement function with its own edited program.

```python
def measure(lab, program):
    import torch
    ids = lab.windows[:1, :64].to(lab.device)
    if "teacher" not in lab.memo:
        teacher = lab.model().to(lab.device)
        lab.memo["teacher"] = teacher(ids, use_cache=False).logits.float().softmax(-1)
        del teacher
    p = lab.memo["teacher"]
    model = lab.build(program)
    log_q = model(ids, use_cache=False).logits.float().log_softmax(-1)
    kl = torch.nn.functional.kl_div(log_q, p, reduction="none").sum(-1)
    return {"token_kl": kl.mean().item()}
```

Use `lab.fixture(site)` for a local matrix and BF16 weight, `lab.model()` for a new BF16 model, and `lab.build(program)` for the quantized model. Use PyTorch hooks for intermediate states. Reserve `lab.memo` for fixed inputs or reference outputs shared within the experiment. A whole-model measurement can cost more than a projection test.

## Selection and admission

1. Choose an eligible parent. Optionally select a registered residual by id. Its change and numeric probe carry into the proposal. A finding can yield several distinct questions or inform a later parent.
2. Predict lower, same or higher for each explanation and condition. Each condition can specify a scalar name and a fixed numeric reference. Defaults are the main metric and its measured parent value. The tolerance defines the range for same.
3. The [selector](../src/quantforge/protocol.py) checks the smallest subset of up to 16 proposed controls that separates every pair of explanations together with the primary condition. Each new control costs one call. Sorted names break ties.
4. Register the source, edits, predictions, evaluator identity and thresholds. An optional entry criterion runs before task scoring. For a new edit the probe must satisfy the registered comparison and change under reversion on the same inputs. A revisit only checks existing behavior.
5. Interpret results before the transfer gate. A fresh strict visible improvement triggers a paired production check against its parent. Admission requires a safe result and strict improvement on both models. The champion changes only on a better visible score.

| Observation | Verdict | Next response |
|---|---|---|
| Failed test or execution | Unsafe | Restore the parent |
| Equivalent behavior and scores with unchanged signal | No effect | Retire the intervention |
| Focal signature with a gain | Supported | Extend the finding |
| Focal signature without a gain | Mediator only | Improve transfer to the objective |
| Gain contradicting the primary prediction or matching only a rival | Target only | Revise the explanation |
| Inconclusive signature | Unresolved | Add a discriminator |

A revisit with no matching account remains unresolved even if the task score is unchanged.

## Local measurements and call accounting

| Action | Charge |
|---|---|
| New task score | F |
| Failed candidate entry in place of task scoring | E |
| Revisit with a new diagnostic, or each selected control | C |
| Separate execution probe | P |
| Paired transfer comparison | G |

Use `revisit` to name a scored program independently of the comparison parent. Its source stays fixed, the controller retrieves its objective, and only new measurements consume calls. Set `probe_only` for a single P on a revisit. An inline check uses an existing observation. Entry failures retain charges for executed controls and probes.

The [production template](../configs/production.json) allows 81 rounds within 253 calls. [RTN](../configs/rtn.json) keeps a single active lineage with limits of 141 candidate slots, 69 controls and 30 probes. The 240-round ceiling leaves room for diagnostic-only rounds. The audit lists unspent calls and completed checkpoints. Its isolated held-out evaluation runs at each 20-call boundary using the last fully adjudicated champion. In `comparison` mode transfer runs once at the end. Initialization, BF16 references and held-out measurements fall outside the search budget.

## Run management

Follow the [launch instructions](../README.md#run-quantforge). Repeat the search command with the same configuration and run path to resume. Run `quantforge audit --run DIR` to check the packets, decisions and ledger offline. After an interrupted evaluation, inspect the run and use `quantforge resolve --run DIR` to close that call as failed before resuming.

The [API client](../src/quantforge/agents/api.py) derives request seeds from the configured seed, round, phase and retry count. Specify matching local tokenizers for token counts. The input and memory limits default to 65,536 and 16,384 respectively. Without a tokenizer the corresponding limit uses UTF-8 bytes.

Use `quantforge usage --run DIR` for per-role requests, provider token counts, missing fields and elapsed times. Set `api.max_api_attempts` or `api.stop_after_tokens` to limit dispatch. Thresholds are checked before each request. The audit reports worker times separately from API calls, container startup and held-out scores.
