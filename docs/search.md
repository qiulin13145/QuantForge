# QuantForge

## Execution boundary

The [seed](../src/quantforge/programs/gptq.py) contains six functions. There is no input transform, activation state or recovery in the seed. The [interpreter](../src/quantforge/programs/tensor.py) evaluates a bounded tensor language. It never runs Python bytecode supplied by an API. Use an isolated process with host and GPU resource limits. Tensor operations can still exhaust memory.

The [interface and full prompts](../src/quantforge/agents/prompts.py) describe the available primitives and signatures. A program may introduce a coordinated terminal group for branch statistics, cross-layer accumulation, teacher contrasts, a two-dimensional solver and one pre-normalization injection. The current primitive library includes geometric and discrete solvers shared with HiRes. Composing these operators into a candidate establishes what the current search space supports. It does not establish an earlier discovery trajectory.

The [executor](../src/quantforge/programs/executor.py) decodes weights from E2M1 codes with one E8M0 exponent per 32 entries, checks decoded equality and validates the activation lattice at the original block exponents. Paired transforms must pass the two-sided inverse check. Online functions see a single token through a vectorized map. Calibration can aggregate across tokens. Only O and down projections support local output corrections. An optional schedule can refit the MLP after installing attention.

## One search iteration

1. **Choose a parent and a question.** The [controller](../src/quantforge/search/engine.py) sorts open questions by priority 3 through 0 and then insertion order. The proposer chooses a visible entry and supplies a rationale. The archive retains successful branches. A parent with no remaining question reopens from measured high-error sites. A successor can target another archived parent explicitly. Each obligation stores its originating round.
2. **Register predictions.** The proposer supplies a site, observable, absolute tolerance, focal and rival accounts, expected labels against that parent's site, candidate formula and feasible controls. The proposal includes the exact functions to change. It fixes a numerical predicate and whether a separate execution is needed. Inherited predicates, sites and function specifications cannot be weakened.
3. **Compile and freeze.** The [compiler](../src/quantforge/search/contracts.py) checks that the proposed definitions are valid in context. The coder supplies the complete programs. The controller checks live expressions and compares syntax trees, including constants and paired helpers. An invalid reply gets correction feedback. Repeated invalid coding replies return planning to the proposer on resume. The controller freezes the source, hypotheses, predictions, evaluator identity, lineage and selection certificate before executing any condition.
4. **Select controls.** The [selector](../src/quantforge/search/controls.py) enumerates subsets of up to 16 proposed controls. The primary and selected controls must distinguish every pair of accounts. The proposer first supplies the unit-cost solution. The compiler then recomputes the minimum using zero marginal cost for matching completed controls. Ties prefer fewer controls and then sorted IDs. Optimality is confined to this registered pool.
5. **Measure and adjudicate.** The proposer sees visible observations, the measured signature and probe output. It submits an interpretation and the next enforceable edit. The controller rejects contradictions. Scientific support and code retention are tracked independently. An unchanged-parent revisit requires a fresh diagnostic and cannot earn another gate from its cached score.

| Evidence | Verdict | Response |
|---|---|---|
| Execution, operand or probe failure | UNSAFE | Restore parent |
| Parent-equivalent change | NO_EFFECT | Retire that edit |
| Focal signature with a gain | SUPPORTED | Extend or compose |
| Gain without the focal signature | TARGET_ONLY | Repair explanation |
| Identified signature without a gain | MEDIATOR_ONLY | Repair transfer and identify the matched account, including a rival if applicable |
| No matching account and no gain | UNRESOLVED | Add a distinct discriminator |

### Measurements and charges

The visible objective is [Fit-3](data.md). A new score costs F. A caught entry failure replaces F with E. Each fresh control costs C. Inline checks reuse measured signals. A separate probe costs P and uses a different calibration window. Independent conditions can still run after a primary failure. BF16 reference preparation and seed initialization are outside this budget.

Local checks use up to 256 token positions in a window and up to 256 token/block pairs. They capture the installed prefix, including earlier operations in the same layer. The controller compares the specified projection's output to its BF16 reference. Precision controls isolate weight or activation error only in that local multiplication. They never produce an objective score. The diagonal trial metric compares scaled and identity re-encodings on a calibration sample. The A4 check separately compares candidate codes to nearest codes at fixed coordinates. Terminal checks report full KL and teacher Top-2 KL on alternating verification windows.

For a fresh strict visible improvement, G funds a paired comparison against the same parent on the transfer model. A strict decrease in transfer Fit-3 passes. A tie, failed measurement or failed safety check blocks admission. Only the boolean comparison is visible to search. A candidate must also beat the incumbent to become champion. The controller reserves potential gate capacity before committing to a new candidate.

The optional comparison mode defers transfer until the final champion. RTN mode uses the RTN seed, WikiText-2, one lineage and isolated held-out calls at 20-call boundaries. Each boundary has its own identity. A packet crossing a boundary contributes only after its verdict is complete.

## API and recovery

[API transport](../src/quantforge/agents/api.py) uses Chat Completions with JSON responses. Each role accepts a model name, base URL and key environment variable. The template sends distinct API seeds derived from the configured seed, round index, phase and correction history. Transport retries repeat the same body. Disable unsupported optional parameters explicitly. A provider may produce different results even with a fixed seed.

The [context builder](../src/quantforge/agents/context.py) budgets 65,536 input units including 16,384 memory units for the proposer. Set `api.proposer.tokenizer` to the provider's local tokenizer JSON for token counting. Otherwise the limit uses serialized UTF-8 bytes. The client drops oldest recent history and then the queue tail. It preserves the active obligation. Provider usage is tracked per role, including retries and missing reports.

[Workspace identity](../src/quantforge/search/store.py) covers code, inputs, versions and configuration. Use a fresh run directory when these change. The optional rolling projection cache reuses a matching upstream program for terminal-only updates. Set `cache_projections` to false to disable it. A run stores private observations, source and charges locally. A process interruption during a reserved call requires `quantforge resolve --run DIR` before resuming. Charged failures remain charged. Failed zero-cost prerequisites can retry.

[Audit](../src/quantforge/search/audit.py) replays controller decisions offline from registered packets and observations. It checks charges, identities, control selection, probe outcomes, verdicts, obligations, acceptance and promotion. This is a consistency check. It cannot authenticate an untrusted workspace or replace rerunning model inference.
