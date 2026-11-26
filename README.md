# Clinic no-shows: should the clinic overbook this slot?

Classification tree of appointment no-shows, then an overbook/hold rule.

## Reproduce the numbers

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```

`analysis.py` splits the appointments, fits v1, evaluates baseline vs v1 on the test set, applies the overbook/hold rule to appointments D and E, and writes:

- `figures/tree_v1.png`
- `figures/test_metrics.png`
- `figures/value_per_appointment.png`
- `outputs/slide_numbers.txt`

The random split uses `random_state=42` (70% train / 30% test) and `stratify` on the no-show label. The tree uses `max_depth=3`, `min_samples_leaf=10`, and `random_state=42`. Every printed number is determined by those seeds.

## Data

`clinic_appointments.csv` — 400 past appointments, one row each.

Features used in v1: `prior_no_shows`, `sms_reminder`.

Left out of the fit: `lead_time_days`, `age`, `distance_miles`, `new_patient`, `appointment_hour` (they did not split the tree once prior no-shows and the text reminder were in the model).

Outcome: `no_show` (`no-show` vs `checked-in`).
