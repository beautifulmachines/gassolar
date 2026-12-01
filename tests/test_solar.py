"tests for gassolar.solar"

import pytest
from gpkit.util.small_scripts import mag

from gassolar.solar.solar import Mission


def test_solar_gp():
    model = Mission(latitude=11)
    model.cost = model.solar.Wtotal
    sol = model.solve(verbosity=0)
    assert mag(sol.cost) == pytest.approx(39.181, rel=1e-3)


def test_solar_sp():
    model = Mission(latitude=11, sp=True)
    model.cost = model.solar.Wtotal
    # every signomial constraint carries a first guess, so no penalty start
    sol = model.localsolve(verbosity=0, use_pccp=False)
    assert mag(sol.cost) == pytest.approx(40.431, rel=1e-3)
