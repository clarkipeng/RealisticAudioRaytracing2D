"""Checks for the PC's solid-bake Python (tools/dlss_jobs.py); run with unittest. No Unity, GPU or network."""
from pathlib import Path
import unittest
from unittest import mock

import dlss_jobs as dj
import heavy_guard as hg


class SolidPythonTests(unittest.TestCase):
    def test_on_the_pc_it_is_a_windows_venv_made_by_uv_exe(self):
        # Unity is the Windows editor: a Linux venv (bin/python) cannot run there.
        if not hg.WSL:
            self.skipTest('the Windows venv exists only on the PC')
        self.assertEqual(dj.SOLID_PYTHON.name, 'python.exe')
        self.assertIn(str(hg.WINDOWS_WORK), str(dj.SOLID_PYTHON))
        calls = []
        dj_uv = str(hg.WINDOWS_WORK.parents[1] / '.local/bin/uv.exe')
        self.assertTrue(Path(dj_uv).exists(), 'uv.exe is the Windows side uv')
        with mock.patch.object(dj.subprocess, 'run', side_effect=lambda c, **k: calls.append(c)), \
                mock.patch.object(dj, 'SOLID_PYTHON', Path('/nonexistent/python.exe')), \
                mock.patch.object(hg, 'windows_path', lambda p: 'C:' + str(p)):
            dj.ensure_solid_python()
        self.assertEqual([c[:2] for c in calls], [[dj_uv, 'venv'], [dj_uv, 'pip']])
        self.assertTrue(all(a.startswith('C:') for c in calls for a in c if '/' in a and a != dj_uv or '\\' in a))

    def test_an_existing_venv_is_left_alone(self):
        with mock.patch.object(dj.subprocess, 'run', side_effect=AssertionError('rebuilt')), \
                mock.patch.object(dj, 'SOLID_PYTHON', Path(__file__)):
            dj.ensure_solid_python()


class SyncRunnerTests(unittest.TestCase):
    def test_a_worktree_with_lfs_pointers_stops_before_copying(self):
        # git lfs ls-files: '-' is a pointer checked out in place of the file, '*' the file itself.
        listed = '7fc1002c41 - Assets/StreamingAssets/church.roommodes.bytes\n0123456789 * Assets/other.bytes\n'
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            return mock.Mock(stdout=listed)
        with mock.patch.object(dj.subprocess, 'run', side_effect=run):
            with self.assertRaisesRegex(RuntimeError, r'church\.roommodes\.bytes\); run `git lfs pull`'):
                dj.sync_runner(Path('/nonexistent/runner'))
        self.assertEqual(len(calls), 1, 'nothing is copied to the runner')


if __name__ == '__main__':
    unittest.main()
