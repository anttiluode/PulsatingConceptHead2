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
