import sys
from streamlit.web import cli as stcli


def main():
    sys.argv = ["streamlit", "run", "streamlit_app.py"]
    raise SystemExit(stcli.main())
