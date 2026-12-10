# KR-PG vs KR vs oracle FBP: study summary

3 complete samples (3 images, 1 dose levels, seeds [np.int64(1)]). Mean ± standard error over images (noise draws averaged first). NRMSE = ‖f̂−f‖/‖f‖ on the disc (lower is better); PSNR-HVS in dB and UQI-HVS (higher is better). Gain = % reduction in NRMSE; wins = samples where the first method has the lower NRMSE.

## By dose level

| level | images | NRMSE FBP | NRMSE KR | NRMSE KR-PG | PSNR-HVS KR | PSNR-HVS KR-PG | gain KR-PG vs KR (%) | wins KR-PG/KR | gain KR vs FBP (%) |
|---|---|---|---|---|---|---|---|---|---|
| ultra_low_s30 | 3 | 0.519 ± 0.098 | 0.424 ± 0.090 | 0.416 ± 0.087 | 16.66 ± 0.92 | 16.87 ± 1.06 | 1.9 ± 2.1 | 2/3 | 19.2 ± 2.6 |
| all | 3 | 0.519 ± 0.098 | 0.424 ± 0.090 | 0.416 ± 0.087 | 16.66 ± 0.92 | 16.87 ± 1.06 | 1.9 ± 2.1 | 2/3 | 19.2 ± 2.6 |

## By image (all levels)

| image | levels | NRMSE FBP | NRMSE KR | NRMSE KR-PG | gain KR-PG vs KR (%) | wins KR-PG/KR |
|---|---|---|---|---|---|---|
| amoeba | 1 | 0.648 | 0.539 | 0.510 | 5.4 | 1/1 |
| cell | 1 | 0.325 | 0.246 | 0.241 | 2.2 | 1/1 |
| head_ct | 1 | 0.583 | 0.487 | 0.496 | -1.8 | 0/1 |

## Every sample

| image | level | seed | NRMSE FBP | KR | KR-PG | gain (%) | PSNR-HVS FBP | KR | KR-PG | KR s (+Gram) | KR-PG s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| amoeba | ultra_low_s30 | 1 | 0.6479 | 0.5389 | 0.5098 | 5.4 | 15.22 | 16.80 | 17.42 | 2 (+0) | 5 |
| cell | ultra_low_s30 | 1 | 0.3254 | 0.2462 | 0.2409 | 2.2 | 15.58 | 18.18 | 18.36 | 1 (+1) | 2 |
| head_ct | ultra_low_s30 | 1 | 0.5829 | 0.4871 | 0.4958 | -1.8 | 13.20 | 15.01 | 14.83 | 1 (+0) | 2 |
