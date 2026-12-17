# Roadmap

| Version | Content |
| --- | --- |
| **1.00** | Team accounts, chat, queued reports with provenance, quote check, backups and administration on the PC |
| **1.01** | Every analysis reads the full text of every document; codebooks print checked quotes ([changes](../CHANGELOG.md)) |
| **1.02** | Evidence before labels; a report check that prints only counts |
| **1.03** | Current: reports load nothing from outside; documentation for research with people |
| **1.10** | On hold: SLURM scaling: run analyses on a cluster instead of the shared GPU |
| **1.20** | New cognitive architectures, defined by the researcher |

These are product versions, set by the owner on 2026-12-16. The analysis engine (`monkey-core`) still numbers itself 2.0.0.
For 1.10, the executor is already separate from the queue, and `GATEWAY_SHARED_GPU=false` ends the wait for quiet chat. For 1.20,
`monkey_core/processing.py` takes a path name; the only path today is `general` (CogArc).
