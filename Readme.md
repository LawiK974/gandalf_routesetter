# My scripts to play with moonboard

## Boulder generator

```sh
pip install -r requirements.txt
flask --app frontend/app.py run --debug
```

## Filling TB2 holds (dev tool)

The hold-fill button is dev-only and hidden by default. Enable it with the `TB2_DEV_FILL` env var:

```sh
TB2_DEV_FILL=1 flask --app frontend/app.py run --debug
# add --port 5001 if 5000 is already taken
```

Then open http://127.0.0.1:5000/tb2, click **Fill Holds**, and click cells to place holds (each cell saves one row to `dataset/tb2.csv`).

## Running tests

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements_dev.txt
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only build, like the Dockerfile
.venv/bin/python -m pytest
```

## TODO

- [ ] Train MoonboardRNN on 2019 dataset
- [ ] Select version of moonboard
- [ ] CSS styling
