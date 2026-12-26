# Geothermal CHP research corrections

This branch contains two **synthetic** single-phase demonstrations. T is the
TEA script and S is the two-scenario script. The equations, label generator,
training targets and partitions have changed. Keep historical results under
the original commit. Earlier scalers and network weights are incompatible.

## Reproduction

From the repository root run the standard-library tests on Python 3.10+.

```sh
python -B -m unittest -v test_gd_hc_checks
```

These tests check the arithmetic, invalid inputs, output constraints,
calendar blocks and script wiring. Running the experiments separately needs
NumPy, pandas, Matplotlib, seaborn, SciPy, scikit-learn, TensorFlow with Keras
and numpy-financial. Start in a fresh working directory to keep prior files.

```sh
python /path/to/repo/TEA-LCA-LCOE-NPV-GHG-of-GDHC-using-DL.py
python /path/to/repo/Electricity-Heat-Scenarios-of-GDHC-using-DL.py
```

Each experiment may run up to 1,000 epochs, open plots and write CSV files
prefixed with parallel_T_ or parallel_S_. Repeat runs in the same directory
replace those new CSV files. The tests do not run TensorFlow. Check model
accuracy, site transfer and calibration separately before any decision use.

## Annual energy and cost

The old T calculation summed two years of hourly mean kW, divided by 8,760
and treated the result as a single-year power basis with a GWh conversion.
For this precise 17,520-row input, that understates the lifetime denominator
by 4.38, inflating both full-cost ratios by the same factor. Never apply a
fixed multiplier to another series. Each mean kW times one hour is kWh.
Sum these energies and divide by the number of complete 8,760-hour years.
An input year must include zero production during outages. Reindexing a
gapped series to hide gaps invalidates the result. Leap calendars, variable
intervals and annual decline need their own time accounting.

T uses the new synthetic labels directly for its teaching cost example.
No neural predictions feed valuation. Gross electricity minus the illustrative
10% auxiliary load gives net power. Heat is assumed delivered without network
loss. Capital enters at year zero. Both recurring operating costs and the
representative annual delivered energies are discounted at the same year-end
dates. The illustrative electricity/heat split of 65%/35% assigns joint costs
exactly once. Change the explicit share and auxiliary assumption to reflect a
reviewed cost allocation and actual meter boundary. No allocation is inferred
from the model. The old undiscounted full-cost ratios cannot be compared
directly to this new case.

The separate fixed-revenue NPV and IRR example takes sales and credits as
inputs independent of generation. Do not use these amounts to infer tariffs
or financeability. The operating emissions factor now multiplies undiscounted
gross kWh over the project life. The ratio of the entire inventory to gross
electricity is unallocated across products. The inventory lacks verified
factors, product allocation and a counterfactual for avoided emissions.

## Physics and evaluation

For flow m in kg/s and constant heat capacity 4.18 kJ/(kg K), use temperatures
in kelvin in the logarithm and a reference temperature T0 of 293.15 K.
The thermal input Q and reversible work bound B in kW follow from integrating
the available heat and its Carnot factor along the cooling path.

```
Q = 4.18 m (Tin - Tout)
B = 4.18 m [(Tin - Tout) - T0 ln(Tin/Tout)]
```

See the [constant-pressure derivation by Xu, page 21 of the PDF](https://openaccess.city.ac.uk/id/eprint/28576/1/Xu%20thesis%201991%20PDF-A.pdf#page=21).
This ideal thermal screen excludes pressure work, phase change, added energy,
chemical effects, fluid-specific enthalpy and entropy, heat grade and losses.
It cannot validate an actual plant. At 50 kg/s and 140 to 70 °C, B is about
3,255.96 kW. Reject raw values above B, or gross plus heat above Q, with
1e-7 kW rounding tolerance. An invalid point stops valuation. Never clip raw
predictions or feed historical kW into the dimensionless decoder.

The **new parallel-stream example** devotes a fraction f of the source to
direct heat. Heat equals f Q. Gross electricity equals (1 - f) B times
a utilization fraction. The synthetic generator selects seasonal fractions
for a numerical exercise only. The encoder checks feasible training labels,
then maps interior fractions to logits. In both scripts, the MSE is on
scaled logits. Inverse-transform the target scaler and apply prediction_kw
to the matching rows to evaluate errors in kW. Checkpoints stay in memory to
avoid distributing networks whose standalone outputs are scaled logits.
The hard bound follows from this decoding rule regardless of model accuracy.
Series or cascade CHP layouts require different assumptions.

Both scripts group by calendar hour modulo 8,760 across all years and
scenarios. The first 6,132 phases train, the next 1,314 validate and the last
1,314 test. Scalers fit only on training rows. The additional T stress year
shares seasonal phases with training. No split here tests generalization to
a new physical site. Use independent sites, well groups, future time blocks
and representative meter data before reporting predictive capability.
