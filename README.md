# DrillOpt MSE

Founder point detection, a weight on bit (WOB) road map and mechanical specific energy (MSE) for rotary drilling logs, as a PERD workflow. The method and the synthetic benchmark well come from [DrillOpt-Engine](https://github.com/meilantiago/drilling-optimization-engine) by Tiago Meilan, released under the MIT licence. This rework adds PERD operations, a page, a held-out check of the fitted ROP response and a study over fresh noise seeds.

**All results come from a synthetic well.** The generator of the original builds the ROP response with the same shape that the method looks for. The results show that the estimator works under its own assumptions. They do not validate it on real rock.

## Method

Dupriest and Koederitz (2005) define the founder point as the WOB at which the rate of penetration (ROP) stops rising in proportion to WOB. Above it, extra WOB buys little ROP and the MSE climbs.

In each formation the method keeps on-bottom samples, scales ROP to the median RPM and fits a straight line and a continuous hinge line of ROP against WOB.

$$\mathrm{ROP} = c + s_1 W + (s_2 - s_1) \max(0, W - W_b)$$

where:

- $W$ is the WOB in klbf
- $W_b$ is the breakpoint, searched on a grid between the 10th and 90th WOB percentiles
- $c$ is the intercept in m/hr
- $s_1$ and $s_2$ are the slopes below and above the breakpoint

The breakpoint counts as the founder when the hinge beats the line with $F > 10$ and $s_2 < 0.5 \, s_1$. A residual bootstrap gives a 90 % interval. The recommended WOB is $0.9 \, W_b$, kept inside the tested range and below the top drive torque rating. These thresholds are choices of the original author, not values from the literature.

The MSE follows Teale (1965) in oilfield units.

$$\mathrm{MSE} = \frac{W}{A_b} + \frac{120 \pi N T}{A_b R}$$

where:

- $W$ is the WOB in lbf
- $A_b$ is the bit area in square inches
- $N$ is the rotary speed in rev/min
- $T$ is the torque in ft-lbf
- $R$ is the ROP in ft/hr

## Operations

| Operation | Mode | Use |
| --- | --- | --- |
| `analyze` | output stream | Founder, recommended WOB, ROP projection and held-out scores per formation, with binned curves and samples for charts |
| `recovery_study` | output stream | Founder recovery check over several noise seeds of the synthetic well |
| `mse` | unary | Teale MSE of one reading |
| `mse_stream` | bidirectional stream | MSE and its rolling median for a live stream of readings |
| `founder_from_samples` | input stream | Founder analysis of one interval from a stream of readings, as JSON text |

A log of your own has the columns `depth` (m), `rop` (m/hr), `wob` (klbf), `rpm` (rev/min) and `torque` (ft-lbf), and an optional `formation` column. Common mnemonics such as `DEPT`, `ROPA`, `SWOB` and `TORQ` are also accepted. Without one, the operations use the synthetic benchmark well of the original, so a first run needs no data.

## A file of your own

On the page, choose **My file** and press **Depth log**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"depth": 2100.0, "rop": 18.2, "wob": 21.5, "rpm": 120, "torque": 9800}, ...]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Results

### Reproduction

The founder recovery table of the original README for seed 42 is reproduced to the last digit.

| Formation | True founder (klbf) | Estimated (klbf) | Error | Quadratic peak error | Projected ROP change |
| --- | --- | --- | --- | --- | --- |
| Shale | 24.0 | 24.25 | +1.0 % | +23.1 % | +7.0 % |
| Sandstone | 32.0 | 32.21 | +0.7 % | +33.8 % | +6.4 % |
| Limestone | 38.0 | 38.13 | +0.3 % | +47.5 % | +18.8 % |
| Dolomite | 42.0 | 42.18 | +0.4 % | +61.6 % | +14.9 % |
| Sandstone_Lower | 30.0 | 30.30 | +1.0 % | +33.2 % | +18.0 % |

The 20-seed study of the original (seeds 0 to 19) is also reproduced, with all 100 founders detected, mean absolute errors of 0.8 % to 1.2 % per formation and a worst case of 3.0 %.

### Benchmark for the founder

The quadratic peak, the WOB at the top of a parabola fitted to the same data, is the simple benchmark of the original. On seeds 1000 to 1019, which the original never used, the hinge has a mean absolute founder error of 1.1 % (worst case 3.0 %, all 100 founders detected). The quadratic peak has a mean absolute error of 39.5 %, always above the true founder.

### Held-out check of the ROP response

The original fits and projects on the same samples. This rework adds a check on unseen depth. The models are fitted on even blocks of 35 m, the length of one WOB sweep, and scored on the odd blocks. Root mean square errors in m/hr, mean over seeds 1000 to 1019 and all formations, are these.

| Model | Held-out RMSE (m/hr) |
| --- | --- |
| Hinge (this method) | 0.42 |
| Parabola | 0.74 |
| Straight line | 1.34 |
| Mean ROP | 5.75 |

The hinge wins in all 100 formation runs. Its error matches the ROP noise of 0.4 m/hr in the generator, which is the lowest possible error. This is expected, because the generator uses the hinge shape. Real logs respond also to bit wear, RPM, hydraulics and changes of rock within a formation, and the margin over the benchmarks will be smaller there.

### Limitations

- Synthetic data only. No field data has been run through the method.
- The founder check is partly circular, as explained above.
- The projected ROP changes are in-sample and measured against the median of an artificial WOB sweep, so they are not expected savings.
- RPM, flow and hydraulics are not optimized.
- The method has no random initial weights. The bootstrap uses a fixed seed, and the spread over noise seeds stands in for the spread over training seeds.

## Data

The data are synthetic and come from `src/data/generator.py` of the original repository, under its MIT licence. The files in `data/processed/` are the benchmark well for seed 42, generated by the same code. The operations regenerate the well and do not read these files.

## Files

- `drillopt_mse.py` holds the method as plain functions on top of `src/`, importable without PERD.
- `workflow.py` holds the PERD operations.
- `page.py` holds the page.
- `src/` and the original tests are unchanged. The original README is in `docs/UPSTREAM_README.md`.

## Credits

Method, generator and library by Tiago Meilan, [DrillOpt-Engine](https://github.com/meilantiago/drilling-optimization-engine), copyright Tiago Meilan, MIT licence. See `LICENSE`.

## References

1. Teale, R. (1965). The Concept of Specific Energy in Rock Drilling. International Journal of Rock Mechanics and Mining Sciences, 2(1), 57 to 73.
2. Dupriest, F. E. and Koederitz, W. L. (2005). Maximizing Drill Rates with Real-Time Surveillance of Mechanical Specific Energy. SPE/IADC 92194.
