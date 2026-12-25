# MossInfer

MossInfer runs MOSS-Image on consumer GPUs. The caller chooses the model and quality. The engine decides
how to fit the work into memory, explains refusals and reports what actually ran.

## Code Review Rules

Before judging a change, read the relevant section of [the design guide](ARCHITECTURE.md), the contract at
the call site and a test that exercises it. Trace the changed value through its producers and consumers.
Use the PR's stated intent and the history of the affected lines to resolve a surprising design choice.
If they disagree, check the observable behaviour against the public contract.

1. **Preserve the requested computation.** With the same inputs, engine version, GPU and build, changing a
   memory budget, residency or exact tiling must preserve the image. Check a second request on the same
   engine for stale state. For approximate algorithms, use the selected path's reference and error bound.
   Flag a silent quality change, a wrong cache hit or a report that hides what ran.
2. **Prove that the work fits and the storage stays valid.** Follow a new allocation from the model's
   size query through the planner to peak live use. Check a tight budget as well as a resident run.
   On success, error and cancellation, trace the last reader of each reused buffer across streams and
   threads. Same-stream ordering can be sufficient. A host-side arena rollback alone cannot order GPU work.
   In a hot loop, look for a new per-step allocation, transfer or synchronization that defeats reuse or overlap.
3. **Protect existing callers.** Exercise the old request or struct size, the newly supported case and a
   refused case. Check which surfaces expose the change. Preserve ABI bounds, job ownership, protocol
   events and the distinction between an unavailable capability and an invalid request.

Report each concrete defect introduced by the diff at the narrowest relevant changed line. Give a triggering configuration
or call sequence, the broken guarantee, the user-visible consequence and a way to reproduce or test it.
Check for an existing guard or a documented exception before reporting. Missing benchmark data alone
does not prove a slowdown. Leave style and routine checks to CI.

For build commands, available test data and performance comparisons, see [Contributing](CONTRIBUTING.md).
