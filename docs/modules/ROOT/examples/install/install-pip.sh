cd {checkout-dir}
python -m venv .venv
source .venv/bin/activate
pip install -e ".[relate]"
