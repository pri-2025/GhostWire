## Query-probing detector

Window 20 queries, near-duplicate L2 distance < 0.5 in standardised feature space, flag at >= 5 close earlier queries, action `block`.

Sample sizes: legitimate replay subsamples whole account histories up to 100,000 queries; unmonitored HopSkipJump uses 200 frauds, monitored uses 100, spreading uses 100.

| Setting | Samples | ASR detected | Run detection rate | Identity flag rate | Row flag rate | Blocked queries |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legitimate replay (test) | 100,000 rows of 914,611 | - | - | 0.00% | 0.00% | 0 / 100,000 |
| HopSkipJump Unmonitored | 200 | 67.00% | n/a | - | - | 0 |
| HopSkipJump Monitored (one account) | 100 | 0.00% | 0.6300 | - | - | 12,063 |
| HopSkipJump Monitoring + spreading | 100 | 63.00% | n/a | - | - | 0 |

Spreading attacker cost: 14.97 identities per transaction (23.76 per evasion, 14970.0 per 1,000 frauds; quota 5 queries per identity).
