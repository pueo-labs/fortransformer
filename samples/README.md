# Build your own tools in Fortran

The [public module](../src/fortransformer.f90) lets a Fortran program load
weights, manage the KV cache, generate text and supply its own checks.
In the [numerical routing example](../docs/inference-comparison.md#routing-over-a-resident-array),
the model chooses one operation or declines. Fortran computes the result
over 1,048,576 samples and checks it independently. The prompt contains
the task and the available choices. It never contains the array.

Eight standalone companion projects show how to use that API.

- [Validate a corpus](corpus_preflight/README.md) before loading weights.
- [Extract structured records](maintenance_extract/README.md) with source lines or abstain.
- [Verify measurements](measurement_evidence/README.md) against a bench, timestamp and exact source span before conversion.
- [Investigate a handoff](handoff_investigator/README.md) using a time-filtered graph and resumable tasks.
- [Check a stopped solver](solver_checkout/README.md) and compare two run logs with read-only tools.
- [Review a draft](chat_workbench/README.md) with an operator in the loop.
- [Train a tiny decoder](model_foundry/README.md), check its gradients and export GGUF. Training lives entirely in this companion.
- [Test soft-target decision distillation](decision_distill/README.md) and continual retention across disjoint and conflicting families without modifying base weights.
