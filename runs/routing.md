# Routing audit

Held-out mode counts are descriptive. No held-out labels select the modes.

|Bank|Arithmetic|Lookup|Order|Exceptions|No edit|Paired p vs clean|
|---|---|---|---|---:|---:|---:|
|ordered|late 0+ (53)|early 2- (38)|late 1+ (61)|40|0|0.7539|
|shuffle|late 0- (56)|late 1- (61)|late 1- (63)|12|0|0.5078|
|passage|late 0- (55)|both 2- (61)|both 2- (57)|19|0|0.7539|
|token|late 2+ (64)|early 1- (63)|both 1- (64)|1|0|0.0574|
|random|both 0+ (55)|early 1+ (63)|late 1- (33)|41|0|1.0000|

Paired p is the two-sided exact sign test on changed correctness, unadjusted across banks.
The token policy differs from its family modes on at most the reported exception count of prompts.
A family mode here describes choices after the run. It is not a training-only baseline.

## Training-only family baseline and within-family shuffles

|Bank|Learned|Family fixed|Family net|Wins / losses vs family|Shuffle mean|Shuffle p|
|---|---:|---:|---:|---:|---:|---:|
|ordered|0.641|0.635|0.635|2 / 1|0.634|0.2386|
|shuffle|0.646|0.651|0.651|0 / 1|0.645|0.7842|
|passage|0.641|0.641|0.640|3 / 3|0.630|0.1398|
|token|0.672|0.651|0.651|6 / 2|0.667|0.0136|
|random|0.635|0.635|0.622|5 / 5|0.637|0.7366|

Family fixed uses the best mean training reward per known family. Shuffle p tests accuracy above 4,999 within-family permutations of the learned choices, counting ties.
