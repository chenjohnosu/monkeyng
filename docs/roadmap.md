# Roadmap

| Version | Content |
| --- | --- |
| **1.00** | Team accounts, chat, queued reports with provenance, quote check, backups and administration on the PC |
| **1.01** | Every analysis reads the full text of every document; codebooks print checked quotes ([changes](../CHANGELOG.md)) |
| **1.02** | Evidence before labels; a report check that prints only counts |
| **1.03** | Reports load nothing from outside; documentation for research with people |
| **1.04** | Members can work with research documents, and nothing more |
| **1.05** | Current: archive the model with a study; reports record the version of Ollama |
| **1.10** | On hold: larger models on a Slurm cluster, chosen per report ([plan](dev/1.10_cluster_plan.md)) |
| **1.20** | Paused: new cognitive architectures, defined by the researcher ([planning note](dev-cogarc.md)) |

These are product versions. Until 1.0x is stable, only fixes are added. The analysis engine (`monkey-core`) still numbers itself 2.0.0.
For 1.10, the executor is already separate from the queue, and `GATEWAY_SHARED_GPU=false` ends the wait for quiet chat. For 1.20,
`monkey_core/processing.py` takes a path name; the only path today is `general` (CogArc).
