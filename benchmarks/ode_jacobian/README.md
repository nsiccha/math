# Jacobian benchmark build

The model generator needs Python 3.9 or newer and SymPy. Install the declared
dependency into an environment of your choice:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade -r requirements.txt
PYTHON="$PWD/.venv/bin/python" ./build.sh -j2
```

Run these commands from this directory. `build.sh` builds `bench` and
`bench_push`; it does not run either benchmark. It uses this checkout's
`make/standalone` settings, including `make/local`, `CXX`, `O`, and the selected
Eigen, Boost, TBB and SUNDIALS paths. Required libraries, including ARKODE on
the dogfood line, are built and linked through that shared configuration.

Pass ordinary Make options to the script, for example `./build.sh O=1 bench`.
Generated headers are replaced only after the generator succeeds. To regenerate
after changing the Python environment, remove `models.hpp` and rebuild.

The checked-in result files are historical measurements; rebuilding the programs
does not refresh those results or establish new timing or numerical evidence.
