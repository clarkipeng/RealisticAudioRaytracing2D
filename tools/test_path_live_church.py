import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import path_live_church as plc  # noqa: E402


class RequirePlayerTests(unittest.TestCase):
    def test_a_smoke_without_a_build_stops_and_names_the_build_command(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plc, 'BUILDS', Path(tmp)):
            with self.assertRaises(SystemExit) as stop:
                plc.require_player('smoke', False)
            self.assertIn('path_live_church.py build', str(stop.exception))
            plc.require_player('build', False)   # building needs no build
            (Path(tmp) / 'LiveShowcase').mkdir()
            (Path(tmp) / 'LiveShowcase' / plc.PLAYER).mkdir()
            plc.require_player('smoke', False)


if __name__ == '__main__':
    unittest.main()
