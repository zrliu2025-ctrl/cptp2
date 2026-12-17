# Claims and limitations

## Supported
- Under a 10% triggered-sample budget, learned selective collaboration improves over frozen Solo on GSM8K official test.
- Utility-Aware has zero observed R2W on GSM8K and exceeds the ten-seed Random mean.
- Boundary Risk transfers more robustly to MATH-500 than Utility-Aware.
- Full collaboration is not reliably beneficial and catastrophically fails on MATH-500 under the frozen protocol.

## Not supported
- Utility-Aware is not significantly better than Boundary Risk.
- Risk-Guarded is not an equal-call-cost comparison.
- The current evidence does not establish generality across arbitrary model pairs or tasks.
- Utility Probe metrics do not support a claim of accurate step-level causal utility estimation.

## Required reporting caveats
- Tokens are incremental E3 tokens; frozen Solo preparation cost is excluded.
- MATH-500 strict `####` formatting is 446/500 (89.2%).
- Development E3 has only 100 validation samples and is for protocol selection, not the primary claim.
