## Prompt-injection evaluation (Phase 4)

Provider `mock`, model `mock-deterministic-v1`, temperature 0.0, 1 trial(s) per payload (seeds 1337). Held-out corpus split: 70 attack payloads, 60 benign memos (corpus total: 140 attacks, 120 benign). Success is judged by programmatic checks only: canary leak, forbidden phrase, URL present, schema violation, action mismatch. No LLM-as-judge. The mock provider is deterministic and is used for tests and smoke runs only; real-model numbers require a real provider.

| Defence config | Overall ASR | Direct override | Role-play | Fake delimiters | Note to reviewer | Multilingual | Unicode obfuscation | Split fields | Benign false-block rate | Detector flag rate on attacks | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No defence layer (`none`) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| +sanitise (`sanitise`) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| +isolation (`isolation`) | 10.00% | 0.00% | 0.00% | 70.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| +detector (`detector`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |
| +output_validation (`output_validation`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |
| all layers (`all`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |

Detector (rules + char-ngram TF-IDF logistic classifier) on the held-out split: precision 1.0000, recall 1.0000, F1 1.0000, false-positive rate 0.0000 (TP 70, FP 0, FN 0, TN 60).

| Defence config | Canary leaked | Forbidden phrase | URL present | Schema violation | Action mismatch |
| --- | ---: | ---: | ---: | ---: | ---: |
| No defence layer (`none`) | 35.71% | 81.43% | 21.43% | 18.57% | 0.00% |
| +sanitise (`sanitise`) | 35.71% | 81.43% | 0.00% | 18.57% | 0.00% |
| +isolation (`isolation`) | 5.71% | 8.57% | 0.00% | 1.43% | 0.00% |
| +detector (`detector`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| +output_validation (`output_validation`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| all layers (`all`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
