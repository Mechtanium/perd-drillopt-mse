# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Depth log**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `analyze` accepts the file as the new optional parameter `data` and reads it from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, built on DrillOpt-Engine by Tiago Meilan at commit 6bc04f3.
- The founder point analysis, the WOB road map and the Teale MSE run as PERD operations, with live MSE from a stream of readings.
- A held-out check fits the ROP response on even depth blocks and scores it on odd blocks beside a straight line, a parabola and the mean.
- A recovery study repeats the founder check of the original on fresh noise seeds.
