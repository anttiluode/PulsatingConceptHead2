# Button experiment

384 training and 192 held-out problems. Push strength 0.25.

|Bank|Policy|Correct|Arithmetic|Lookup|Order|Spend|Net|Wins / losses vs clean|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|ordered|clean|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|ordered|fixed|0.651|0.219|1.000|0.734|0.019|0.651|6 / 2|
|ordered|learned|0.641|0.250|0.984|0.688|0.328|0.634|6 / 4|
|ordered|shuffled decisions|0.656|0.250|1.000|0.719|0.327|0.650|8 / 3|
|ordered|oracle ceiling|0.745|0.391|1.000|0.844|0.053|0.744|22 / 0|
|shuffle|clean|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|shuffle|fixed|0.651|0.219|1.000|0.734|0.019|0.651|6 / 2|
|shuffle|learned|0.646|0.219|0.984|0.734|0.055|0.645|6 / 3|
|shuffle|shuffled decisions|0.651|0.219|1.000|0.734|0.055|0.650|6 / 2|
|shuffle|oracle ceiling|0.734|0.391|1.000|0.812|0.042|0.734|20 / 0|
|passage|clean|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|passage|fixed|0.641|0.203|1.000|0.719|0.019|0.640|4 / 2|
|passage|learned|0.641|0.250|1.000|0.672|0.668|0.627|6 / 4|
|passage|shuffled decisions|0.651|0.234|1.000|0.719|0.668|0.638|7 / 3|
|passage|oracle ceiling|0.734|0.406|1.000|0.797|0.048|0.733|20 / 0|
|token|clean|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|token|fixed|0.646|0.219|1.000|0.719|0.019|0.645|4 / 1|
|token|learned|0.672|0.234|1.000|0.781|0.663|0.659|11 / 3|
|token|shuffled decisions|0.646|0.234|1.000|0.703|0.661|0.633|5 / 2|
|token|oracle ceiling|0.771|0.453|1.000|0.859|0.079|0.769|27 / 0|
|random|clean|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|random|fixed|0.630|0.188|1.000|0.703|0.000|0.630|0 / 0|
|random|learned|0.635|0.188|0.969|0.750|0.792|0.620|6 / 5|
|random|shuffled decisions|0.641|0.219|0.969|0.734|0.791|0.625|6 / 4|
|random|oracle ceiling|0.755|0.422|1.000|0.844|0.053|0.754|24 / 0|

The oracle uses held-out answers. It is an upper bound only.