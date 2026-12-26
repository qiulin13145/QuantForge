# QuantForge

## Execution boundary

This release runs **new searches**. The [GPTQ seed](../src/quantforge/programs/gptq.py) has just two functions. `reconstruct` uses a sample Gram matrix, 1% diagonal damping and GPTQ error propagation. `activate` rounds to nearest. The [RTN variant](../src/quantforge/programs/rtn.py) replaces only the weight rule. The initial queue contains one open question with no intervention selected.

The [interface and complete prompts](../src/quantforge/agents/prompts.py) describe the [interpreter](../src/quantforge/programs/tensor.py). Its operation list is shared by the proposer and coder. It provides tensor arithmetic, indexing, factorizations, block products, MX encoding and bare GPTQ. Flat assignment loops have a bounded literal trip count. No candidate bytecode, imports, file access or model-specific code is executed. Use an isolated worker with resource limits because tensor expressions can still exhaust memory.

The [format and runtime utilities](../src/_mxcore/) are shared with the standalone quantizer. Search never imports the standalone algorithm. The earlier packaged search exposed high-level algorithm operators. This version removes them, so earlier programs using those operators are incompatible. The current interface is a reconstruction for prospective runs. Neither the starting vocabulary of a historical run nor the round when a particular operation first appeared can be inferred from this release.

### Editable surface

- The [executor](../src/quantforge/programs/executor.py) checks the decoded weights against stored E2M1 codes and E8M0 exponents. Online activations must remain on the input block lattice. Per-token functions cannot consult other tokens.
- A candidate may define a column permutation and invertible per-block map, compact calibration statistics, or an MLP input recapture schedule. The host verifies both inverse products. The candidate supplies the formulas.
- An optional [decoder hook](../src/quantforge/programs/evaluation.py) can map layer inputs and outputs with zero to eight scratch vectors per token. The program chooses the width and defines all updates. Scratch resets on each forward. The evaluator fits and installs decoder hooks after calibrating all projections. A hook can alter later inference states, but cannot change the inputs used to calibrate downstream weights. This interface therefore excludes interleaved recovery and weight recalibration. Optional state fitting uses up to eight uniformly spaced positions per window in the first three quarters of calibration, with paired BF16 targets and the unmodified quantized network. Global next-token KL uses alternating windows in the last quarter for evaluation and a separate probe. If the program defines a readout statistic, local fitting takes the first half and readout fitting uses the third quarter. No preset objective solver or residual directions are provided.
- Optional [submodule events](../src/quantforge/programs/events.py) switch the hook to each attention and MLP residual addition. The evaluator can supply a matching BF16 submodule response on the same student input, including the corresponding branch normalization. A candidate can summarize every calibration window and pool its own statistics. An optional readout provides logits and the frozen head’s directional derivatives along the program’s own scratch vectors. The program supplies its own sampling stride, statistics, objectives, optimizer and output function. It receives no teacher signals at inference.

These entry points define a bounded family of programs. They do not imply unrestricted Python editing or guarantee that a new run can reproduce the exact standalone implementation.

## One search iteration

1. **Choose a parent and a question.** The [controller](../src/quantforge/search/engine.py) sorts open questions by priority 3 through 0 and then insertion order. The proposer chooses a visible entry and supplies a rationale. The archive retains successful branches. A parent with no remaining question reopens from measured high-error sites. A successor can target another archived parent explicitly. Each obligation stores its originating round.
2. **Register predictions.** The proposer supplies a site, observable, absolute tolerance, focal and rival accounts, expected labels against that parent's site, candidate formula and feasible controls. The proposal includes the exact functions to change. It fixes a numerical predicate and whether a separate execution is needed. Inherited predicates, sites and function specifications cannot be weakened.
3. **Select controls.** The [selector](../src/quantforge/search/controls.py) enumerates subsets of up to 16 proposed controls. The primary and selected controls must distinguish every pair of accounts. The proposer first supplies the unit-cost solution. The compiler then recomputes the minimum using zero marginal cost for matching completed controls. Ties prefer fewer controls and then sorted IDs. Optimality is confined to this registered pool.
4. **Compile and freeze.** The [compiler](../src/quantforge/search/contracts.py) checks that the proposed definitions are valid in context. The coder supplies the complete programs. The controller checks live expressions and compares syntax trees, including constants and paired helpers. An invalid reply gets correction feedback. Repeated invalid coding replies return planning to the proposer on resume. The controller freezes the source, hypotheses, predictions, evaluator identity, lineage and selection certificate before executing any condition.
5. **Measure and adjudicate.** The proposer sees visible observations, the measured signature and probe output. It submits an interpretation and the next enforceable edit. The controller rejects contradictions. Scientific support and code retention are tracked independently. An unchanged-parent revisit requires a fresh diagnostic and cannot earn another gate from its cached score.

The **primary signature** means the observed primary label agrees with the focal account's prediction. **Identification** requires agreement on the entire selected vector and exclusion of the rivals. Controls that separate predictions before execution can still yield an unanticipated outcome. We operationalize the distinction in the following priority order.

| First applicable condition | Verdict | Required response |
| --- | --- | --- |
| Execution, operand or mandatory check failed | UNSAFE | Restore the parent |
| Parent-equivalent change outside a diagnostic revisit | NO_EFFECT | Retire that edit |
| Focal account identified with a gain | SUPPORTED | Extend or compose |
| Focal account identified without a gain | MEDIATOR_ONLY | Repair transfer to the target |
| Gain with a missing primary signature or a full vector identifying only a rival | TARGET_ONLY | Repair the explanation |
| Otherwise the focal mechanism remains unresolved | UNRESOLVED | Add a new discriminator |

For example, suppose both accounts predict lower primary error. One predicts higher control error, the other lower. If primary error falls and control error stays unchanged, neither account explains the full observation. If instead both errors fall, the full vector identifies only the rival and a gain is target-only. In either case a strict Fit-3 gain can trigger a transfer comparison. The required response differs. An unresolved result requires a new discriminator. A target-only result requires a revised explanation. No round identifiers enter the rule.

### Measurements and charges

The visible objective is [Fit-3](data.md). A new score costs F. A caught entry failure replaces F with E. Each fresh control costs C. Inline checks reuse measured signals. A separate probe costs P and uses a different calibration window. Independent conditions can still run after a primary failure. BF16 reference preparation and seed initialization are outside this budget.

Local checks use up to 256 token positions in a window and up to 256 token/block pairs. They capture the installed prefix, including earlier operations in the same layer. The controller compares the specified projection's output to its BF16 reference. Precision controls isolate weight or activation error only in that local multiplication. They never produce an objective score. The activation check compares candidate codes with nearest rounding at fixed coordinates. A separate map check compares up to 256 channel blocks across calibration tokens. It holds the input permutation fixed, independently re-encodes both operands with and without the entire matrix chain, and counts increases in relative output loss. For two matrices the additional `last_*` fields isolate the last step at a fixed prefix. These fields do not certify the full chain. Neither comparison measures the effect of the permutation itself. Weight trials use nearest encoding and activation trials use the candidate rule. The controller refuses to certify a map change with activation-only probes. Decoder hook edits use the global KL measurement.

For a fresh strict visible improvement, G funds a paired comparison against the same parent on the transfer model. A strict decrease in transfer Fit-3 passes. A tie, failed measurement or failed safety check blocks admission. Only the boolean comparison is visible to the proposer. Offline audit recomputes it from the two private aggregate scores. A candidate must also beat the incumbent to become champion. The controller reserves potential gate capacity before committing to a new candidate.

The optional comparison mode defers transfer until the final champion. RTN mode uses the RTN seed, WikiText-2, one lineage and isolated held-out calls at 20-call boundaries. Each boundary has its own identity. A packet crossing a boundary contributes only after its verdict is complete.

## API and recovery

[API transport](../src/quantforge/agents/api.py) uses Chat Completions with JSON responses. Each role accepts a model name, base URL and key environment variable. The template sends distinct API seeds derived from the configured seed, round index, phase and correction history. Transport retries repeat the same body. Disable unsupported optional parameters explicitly. A provider may produce different results even with a fixed seed.

The [context builder](../src/quantforge/agents/context.py) budgets 65,536 input units including 16,384 memory units per request. The production template requires the matching proposer tokenizer JSON at `api.proposer.tokenizer`. For the coder you may also set `api.coder.tokenizer`. The counter tokenizes the full serialized messages with padding and truncation disabled. Removing a role's tokenizer field switches that role to a serialized UTF-8 byte limit. That fallback does not reproduce the paper's proposer-token allowance. Proposals, including explanations and controls, and correction records count toward the memory allowance. The client drops oldest recent history and then the queue tail. It preserves the active obligation. Provider usage is tracked per role, including retries and missing reports.

[Workspace identity](../src/quantforge/search/store.py) covers code, inputs, versions and configuration. Use a fresh run directory when these change. The optional rolling projection cache reuses a matching upstream program for decoder hook edits. Set `cache_projections` to false to disable it. A run stores private observations, source and charges locally. A process interruption during a reserved call requires `quantforge resolve --run DIR` before resuming. Charged failures remain charged. Failed zero-cost prerequisites can retry.

[Audit](../src/quantforge/search/audit.py) replays controller decisions offline from registered packets and observations. It checks charges, identities, control selection, probe outcomes, verdicts, obligations, acceptance and promotion. This is a consistency check. It cannot authenticate an untrusted workspace or replace rerunning model inference.


## Measuring inference cost

Run `quantforge usage --run runs/discovery` between invocations, even for a partial search. A completed search and the offline audit also return this report. Keep the workspace private. It includes request bodies, registered programs, observations and provider usage. The API client omits authorization headers from these records.

- `overall`, `roles` and `phases` separate logical calls from HTTP attempts and retries. A correction to an invalid reply is a new call. The proposer handles choose, plan and analyze. The coder handles code.
- `tokens` gives input, output, cached input and reasoning counts. Missing provider fields produce null totals for those fields, with observed subtotals in `reported_tokens` and gaps in `missing_attempts`. Cached and reasoning tokens are subsets of input and output. Do not add them twice.
- `wall_time.active_seconds` sums completed search invocations, including model evaluation, API waits, retries and program export. It excludes installation, idle time between resumes and the subsequent offline audit. `elapsed_including_pauses_seconds` spans the first start to the last finish. Interrupted invocations without a closing record are counted separately. HTTP timing measures request duration alone.
- Optional `api.max_api_attempts` limits all dispatch attempts, including retries. Optional `api.stop_after_tokens` stops before the next request once reported input plus output reaches a threshold. The last request can overshoot. Unknown input or output usage blocks further dispatch under this option. Set budgets before starting a run.

Evaluator calls, active time and API usage measure different resources. These counters describe the current run only. They do not establish historical token parity or contain other frameworks' runs.
