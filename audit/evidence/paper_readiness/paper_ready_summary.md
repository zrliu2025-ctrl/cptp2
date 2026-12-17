# CPTP paper-readiness summary

## Decision
The existing frozen GSM8K and MATH-500 runs are sufficient to begin paper writing. Do not rerun or tune against these test sets.

## Core result
GSM8K Utility-Aware: 93.707% vs Solo 92.798%, net +12, observed R2W 0, exact McNemar p=0.000488. MATH-500 Boundary Risk: 83.8% vs Solo 82.2%, net +8, exact McNemar p=0.0386 before multiplicity correction.

## Main weakness
The Utility Probe is label-sparse and weak at step-level validation (gain AUROC 0.625; damage AUROC 0.521). Frame the contribution as risk-constrained budgeted selective collaboration, not precise causal utility prediction.

## No new online experiments recommended
Finish tables, figures, sensitivity analyses, error cases, and manuscript text. A new trained method would invalidate the current tests as untouched final evaluation unless confirmed on another unseen dataset.
