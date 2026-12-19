# My scripts to play with moonboard

## Boulder generator

```sh
pip install -r requirements.txt
flask --app frontend/app.py run --debug
```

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
