#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SCRIPTS = [
    ('Fig1',   'plot_Fig1_HFD_Characteristics.py'),
    ('Fig2',   'plot_Fig2_new.py'),
    ('Fig3',   'plot_Fig3_new.py'),
    ('FigEOF', 'plot_eof_sah_wnpsh_connection.py'),
]
def main():
    env = os.environ.copy(); env['MPLBACKEND'] = 'Agg'; failed = 0
    for tag, script in SCRIPTS:
        print(f'[{tag}] {script}', flush=True)
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, env=env)
        status = 'OK' if r.returncode == 0 else f'FAILED({r.returncode})'
        print(f'  {status}', flush=True)
        failed += r.returncode != 0
    return failed
if __name__ == '__main__':
    raise SystemExit(main())
