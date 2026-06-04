| Split / Support | Frames | Construction rule | Leakage control / role |
| --- | --- | --- | --- |
| Candidate paired-building pool | 1217 | All frames with at least one detected building in both views after removing the benchmark frames. | Defines the cohort universe used for split design; benchmark frames excluded before auto-selection. |
| Auto train | 126 | First six frames from each selected 8-frame route group inside the ID pool. | Provides weakly labeled supervision for matcher training; later E2E banks exclude landmarks whose +-3 frame window touches training frames. |
| Auto validation | 20 | Validation hold-out frames interleaved with train inside the same ID blocks. | Used for pool-level tau selection and matcher comparison; no-match pools respect \|delta frame\| >= 10. |
| ID test | 24 | Interleaved held-out frames from the same route blocks as train/validation, including short-tail remainders. | Measures in-distribution generalization without leaving the route neighborhood. |
| OOD test | 30 | Entire held-out building-presence block selected by maximum cohort-distribution JSD; frames 850-987. | Provides contiguous regional shift for robustness evaluation. |
| Human golden benchmark | 10 | Manually annotated benchmark frames (1, 10, 14, 30, 31, 32, 33, 34, 35, 47). | Never used for auto split construction; reserved for exact-label audits and matcher-level sanity checks. |
