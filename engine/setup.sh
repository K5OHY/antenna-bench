#!/bin/sh
# Installs both solvers for the antenna engine: nec2c (system) and momwire (engine/.venv).
# Linux or macOS. Then run models with engine/.venv/bin/python.
set -e
cd "$(dirname "$0")"
if ! command -v nec2c >/dev/null; then
    if command -v brew >/dev/null; then brew install nec2c
    else
        SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
        $SUDO apt-get update -qq && $SUDO apt-get install -y -qq nec2c
    fi
fi
python3 -m venv .venv
.venv/bin/pip install -q --disable-pip-version-check -r requirements.txt ${DEV:+-r requirements-dev.txt}
.venv/bin/python -c "import antenna; antenna._exe('nec2c'); antenna._exe('momwire-nec42'); print('engine ready')"
