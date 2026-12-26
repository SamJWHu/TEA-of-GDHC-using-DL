# TEA of geothermal district energy using deep learning

This research branch contains two synthetic experiments on combined heat and power. It demonstrates how to check annual energy accounting and constrain the outputs of a neural network using a thermal availability bound. The examples use a single liquid stream divided between parallel heat and electricity branches. They do not simulate a reservoir, an actual power cycle or a cooling plant.

## Quick check

Use Python 3.10 or later from the repository root. This command needs only the standard library.

```sh
python -B -m unittest -v test_gd_hc_checks
```

- [Annual energy, costs and emissions example](TEA-LCA-LCOE-NPV-GHG-of-GDHC-using-DL.py) uses illustrative annual output from synthetic labels, an explicit auxiliary load and a shared cost allocation.
- [Two-scenario example](Electricity-Heat-Scenarios-of-GDHC-using-DL.py) evaluates decoded predictions on held-out calendar blocks.
- [Shared checks](gd_hc_checks.py) reject impossible raw values and malformed hourly series. The decoder takes dimensionless logits. Historical weights and raw kW predictions are incompatible with the new network targets.
- [Methods and reproduction](RESEARCH_NOTES.md) explains the assumptions, required packages, units and limits. [Tests](test_gd_hc_checks.py) exercise the constraints independently of TensorFlow.

## Interpretation

The historical two-year calculation inflated both full-cost ratios by 4.38 for that specific input series. Reproducing that diagnostic holds all other assumptions fixed. The revised experiment also changes the synthetic generator, delivery boundary, allocation and discounting, so the two types of results must be kept separate.

Passing a physical upper bound does not establish forecast accuracy. The scripts do not use the predictions to price energy. Their results cannot establish feasibility, financing eligibility or avoided emissions for a real project. No trained model or measured plant data is distributed here.

See [LICENSE](LICENSE) for licensing terms.
