# Assignment 58: Sports Player Tracking, Expected Threat (xT) & Fatigue Analytics Platform

**Institution:** Ramdeobaba University, Nagpur • B.Tech. CSE (Honors in AI & ML)  
**Course:** Advanced Python for Machine Learning (`25CS03HT0301`)  
**Domain Track:** Sports Science & Tracking (30 Marks — Units I–V Integrated)

## Project Structure

```text
assignment_58_sports_analytics/
├── demo_assignment_58.py              # Standalone end-to-end demo script
├── pyproject.toml                     # PEP 517/518 build configuration for .whl
├── setup.py                           # Setuptools packaging entry point
├── requirements.txt                   # Python dependencies
├── README.md                          # Project setup & usage guide
├── docs/
│   └── TECHNICAL_REPORT.md            # Unit-by-unit architecture & rubric alignment
├── sports_analytics/                  # Installable Python package
│   ├── __init__.py
│   ├── domain.py                      # Unit I: OOP hierarchy, exceptions, merge_asof sync
│   ├── xg_model.py                    # Unit II: Patsy design matrices, statsmodels Logit, calibrated xG
│   ├── spatial_kinematics.py          # Unit III: Strided finite differences & Numba @guvectorize Voronoi
│   ├── storage_xt.py                  # Unit IV: Structured HDF5 storage, @njit Markov xT, Seaborn/Matplotlib viz
│   └── spark_dl.py                    # Unit V: PySpark lake audit & PyTorch GRU trajectory/fatigue net
├── tests/
│   └── test_sports_analytics.py       # Pytest verification suite covering Units I–V
└── dist/                              # Built distributable wheel (.whl) for PySpark --py-files
```

## Quickstart

1. **Install dependencies & editable package:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

2. **Run the standalone demo program:**
   ```bash
   python demo_assignment_58.py
   ```

3. **Run unit tests:**
   ```bash
   pytest -v
   ```

4. **Build distributable `.whl` for PySpark (`--py-files`):**
   ```bash
   python setup.py bdist_wheel
   ```
