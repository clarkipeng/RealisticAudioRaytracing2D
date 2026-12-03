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

    def test_scenes_and_player_arguments_combine(self):
        # Before parse_intermixed_args this was "unrecognized arguments: -pathPopulation 8000" (2026-12-03).
        a = plc.parse(['smoke', '--scenes', 'TrainStation', '--', '-pathPopulation', '8000'])
        self.assertEqual((a.scenes, a.player), (['TrainStation'], ['-pathPopulation', '8000']))
        a = plc.parse(['smoke', '--', '-pathPopulation', '8000', '-pathLiveScenes', 'TrainStation'])
        self.assertEqual((a.scenes, a.player), ([], ['-pathPopulation', '8000', '-pathLiveScenes', 'TrainStation']))

    def test_the_pc_smoke_has_a_small_window_and_stays_muted(self):
        pc = plc.smoke_command(Path('p.exe'), Path('o'), [], False, False, [], True)
        self.assertNotIn('-batchmode', pc)
        self.assertIn('-pathLiveSmoke', pc)   # PathLive mutes the output for it
        self.assertNotIn('-disable-audio', pc)   # the underruns are counted in the audio callbacks
        self.assertEqual(pc[pc.index('-screen-width') + 1], '640')
        self.assertEqual(pc[pc.index('-screen-fullscreen') + 1], '0')
        self.assertIn('-batchmode', plc.smoke_command(Path('p'), Path('o'), [], False, False, [], False))


if __name__ == '__main__':
    unittest.main()
