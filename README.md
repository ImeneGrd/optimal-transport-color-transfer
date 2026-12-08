# Color Transfer using Optimal Transport

Academic project carried out during my second year of Master's in Computer Science (Imaging and 3D Technologies) at Claude Bernard Lyon 1 University.

## Implemented methods

- Reinhard color transfer
- Channel-wise 1D optimal transport
- Sliced optimal transport
- Palette-based optimal transport
- Smooth palette-based optimal transport

All methods are implemented in Python using the lab (Ruderman) color space.

## Results

![Color transfer comparison](src/results/comparaison_grille.png)

The methods are compared using the Sliced Wasserstein distance (SW2), luminance correlation and execution time.

| Method | Time (s) | SW2 | Structure |
|---|---:|---:|---:|
| Before transfer | - | 0.1152 | 1.000 |
| Reinhard | 0.00 | 0.0454 | 1.000 |
| Channel-wise 1D OT | 0.02 | 0.0174 | 1.000 |
| Sliced OT | 4.79 | 0.0020 | 0.999 |
| Palette-based OT (k = 64) | 0.33 | 0.0067 | 0.998 |

Sliced OT execution time includes the computation of SW2 at each iteration.

## Additional experiments

### Sliced OT convergence

![Convergence](src/results/convergence_sliced_ot.png)

### Influence of palette size

![Palette comparison](src/results/comparaison_palettes_grille.png)

### Influence of the smoothing parameter

![Smoothing comparison](src/results/comparaison_lissage.png)

More detailed analysis and discussion can be found in the [report (in French)](rapport.pdf)

## Project structure

- `src/tp_color_transfer.py`: method implementations and experiments.
- `src/utils.py`: utility functions provided for the course.
- `src/data/`: input images provided for the course.
- `src/results/`: experimental results.
- `src/requirements.txt`: Python dependencies.
- `rapport.pdf`: project report.

## Installation

```bash
cd src
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

From the `src/` directory:

```bash
python tp_color_transfer.py
```
