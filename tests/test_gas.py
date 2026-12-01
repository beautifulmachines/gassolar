"tests for gassolar.gas"

import pytest
from gpkit.util.small_scripts import mag

from gassolar.gas.gas import Mission


def test_gas_gp():
    model = Mission()
    model.substitutions[model.loiter.t] = 6
    model.cost = model.get_var("MTOW")
    sol = model.solve(verbosity=0)
    assert mag(sol.cost) == pytest.approx(102.379, rel=1e-3)


def test_gas_sp():
    model = Mission(sp=True)
    model.substitutions[model.loiter.t] = 6
    model.cost = model.get_var("MTOW")
    # every signomial constraint carries a first guess, so no penalty start
    sol = model.localsolve(verbosity=0, use_pccp=False)
    assert mag(sol.cost) == pytest.approx(103.474, rel=1e-3)
