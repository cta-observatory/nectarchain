import sys

from PyQt5.QtWidgets import QApplication

from nectarchain.acceptance_verification_package import (
    hillas_validation,
    ped_vs_time,
    spe_fit_white_target,
)
from nectarchain.trr_verification_package import deadtime
from nectarchain.trr_verification_package.gui import TestRunner


class AcceptanceTestRunner(TestRunner):
    """GUI test runner for acceptance verification tests.

    Inherits from the TRR verification tests GUI.
    """

    test_modules = {
        "Hillas parameter validation": hillas_validation,
        "Pedestal evolution in time": ped_vs_time,
        "Deadtime Test": deadtime,
        "SPE white target gain calibration": spe_fit_white_target,
    }


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = AcceptanceTestRunner()
    sys.exit(app.exec())
