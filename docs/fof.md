# FOF (feedback) file comparison

Feedback files are data-assimilation output: observations plus the model's equivalent
of each observation (`veri_data`). Probtest compares two of them, e.g. from a CPU and a
GPU run. They have their own parser (`parse_probtest_fof`), which returns two frames:

- `reports`: variables along `d_hdr`, one row per report
- `observation`: variables along `d_body`, plus `veri_data`

Two commands use the same check, `check_file_with_tolerances`:

- `check` uses tolerances that `tolerance` derived from an ensemble.
- `fof-compare` uses one constant tolerance (`--tolerance`) for all rows.

## The check has two parts

1. **Exact match** (`check_multiple_solutions_from_dict`), on both frames. Columns
   without a rule must be identical; NaN equals NaN. Columns named in `--rules` may
   differ if both values are in the allowed list. If this part fails, `veri_data` is
   not checked.
2. **Tolerance check of `veri_data`**, with the same relative difference and
   `check_variable` as stats files. The tolerance must have exactly as many rows as
   `veri_data`, otherwise a `ValueError` is raised.

### Limits of `--rules`

- A rule lists allowed values, e.g. `{"check":[13,18,32]}`. It suits codes and flags,
  not continuous fields.
- A column with a rule fails where it is NaN in both files, unlike one without.

### What is not compared

- `source`, `i_body`, `l_body` and `record` (`list_to_skip` in
  `compare_var_and_attr_ds`)
- variables present in only one of the files
- variables that have neither `d_hdr` nor `d_body` as first dimension, e.g.
  `veri_model` along `d_veri`

## Sorting establishes row correspondence

Row *i* of one file is compared with row *i* of the other, but the model may write
observations in a different order. `split_feedback_dataset` therefore sorts both files:

| Data | Sort keys |
|---|---|
| Reports | `lat, lon, statid, time_nomi, codetype` |
| Observations | `lat, lon, statid, varno, level, time_nomi` |
| Radar observations | `dlat, dlon, statid, varno, level, time_nomi` |

For radar, `lat`/`lon` is the position of the station, the same for all its
observations. `dlat`/`dlon` is the position of the observation.

If the keys are not unique, tied rows keep their file order and unrelated observations
may be compared without any warning. The keys were unique on the real files examined so
far, but the code does not check this.

A file counts as radar if every real report has `obstype == 13` and `dlat`/`dlon` lie
along `d_body`. The presence of `dlat` alone is not enough: TEMP files have it too, all
NaN.

## Padding: `n_*` and `d_*`

- `n_hdr`, `n_body` (attributes): the **real** number of reports and observations
- `d_hdr`, `d_body` (dimensions): the **allocated** size

Radar (EMVORADO) files can be allocated larger than their content; the rest is padding.

- **Use `n_*` for anything about the data**, such as row counts or tolerance length.
- **Strip padding by count, never by NaN.** Missing reflectivity is also NaN, so NaN
  does not identify padding. `split_feedback_dataset` strips it before anything else;
  `replace_nan_with_sentinel_float64` must only run afterwards.
- **Real data must come first in the arrays.** For radar files this is verified with
  `dlat`, which is NaN only in the padding; otherwise a `ValueError` is raised. Other
  files are not verified.
- **Select variables by dimension name, not size.** Sizes can coincide, e.g. with one
  observation per report.

## Several verification runs

`veri_data` can have the dimensions `(d_veri, d_body)`. All runs are compared, giving
`n_body * d_veri` rows. `fof-compare` first requires equal `(n_body, d_veri)` in both
files.

Both files must store the runs in the same order. This is not checked, because
`veri_model` and similar variables are not compared.

## NaN against a real value

If `veri_data` is NaN in only one file, an observation appeared or disappeared, and the
difference is set to infinity so that it fails. NaN in both files passes.

This works only where the tolerance is a number. `fof-compare` always has one. With
`check`, the tolerance is NaN wherever the reference is NaN or all members are NaN, and
any current value then passes (see the known issues in [AGENTS.md](../AGENTS.md#known-issues)).

## Open questions

- **Exact match may be too strict for model-derived fields.** Fields such as `mdlsfc` or
  `qual` can differ between CPU and GPU runs, because rounding can flip a
  classification. It is undecided which fields should be exact, have a tolerance, or be
  skipped. Do not loosen the check without a decision by the maintainers.
- **Files with different `n_body`** cannot be compared by position; that would need a
  join on identifying keys. `fof-compare` raises an error. The CPU/GPU pairs examined so
  far had equal `n_body`, so confirm the need before building a join.
