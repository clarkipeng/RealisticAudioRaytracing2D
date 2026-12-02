import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heavy_guard as hg  # noqa: E402


class HeavyGuardTests(unittest.TestCase):
    def setUp(self):
        # Never contend with real jobs holding the machine-wide lock.
        self._tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(hg, 'LOCK_PATH', Path(self._tmp.name) / 'heavy-jobs.lock')
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        self._held = os.environ.pop(hg.HELD_ENV, None)
        self.addCleanup(lambda: self._held and os.environ.__setitem__(hg.HELD_ENV, self._held))

    def test_footprint_counts_a_child_allocation(self):
        child = subprocess.Popen([sys.executable, '-c', 'b = bytearray(300 * 1024 * 1024); b[::4096] = b"x" * len(b[::4096]); import time; time.sleep(5)'])
        try:
            for _ in range(50):
                if hg.tree_footprint(os.getpid()) - hg.footprint(os.getpid()) > 250 * 1024 * 1024:
                    break
                subprocess.run(['sleep', '0.1'])
            self.assertGreater(hg.tree_footprint(os.getpid()) - hg.footprint(os.getpid()), 250 * 1024 * 1024)
        finally:
            child.kill()
            child.wait()
        self.assertEqual(hg.footprint(child.pid), 0)

    def test_system_readings_are_sane(self):
        self.assertIn(hg.memory_pressure(), (hg.NORMAL, hg.WARNING, hg.CRITICAL))
        self.assertTrue(0 <= hg.memory_level() <= 100)
        self.assertGreaterEqual(hg.swap_used(), 0)

    def test_system_watch_reports_swap_growth_and_low_memory(self):
        with mock.patch.object(hg, 'swap_used', return_value=0):
            watch = hg.SystemWatch()
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL), \
                mock.patch.object(hg, 'memory_level', return_value=50), \
                mock.patch.object(hg, 'swap_used', return_value=5 * hg.GIB):
            self.assertIn('swap grew', watch.problem())
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL), \
                mock.patch.object(hg, 'memory_level', return_value=5), \
                mock.patch.object(hg, 'swap_used', return_value=0):
            self.assertIn('available fell', watch.problem())
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.CRITICAL), \
                mock.patch.object(hg, 'memory_level', return_value=50), \
                mock.patch.object(hg, 'swap_used', return_value=0):
            self.assertIn('critical', watch.problem())
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL), \
                mock.patch.object(hg, 'memory_level', return_value=50), \
                mock.patch.object(hg, 'swap_used', return_value=0):
            self.assertIsNone(watch.problem())

    def test_lock_is_exclusive_across_processes_and_reentrant_in_children(self):
        probe = ('import fcntl, sys; f = open(sys.argv[1], "a+")\n'
                 'try:\n    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print("free")\n'
                 'except BlockingIOError:\n    print("held")')
        with mock.patch.object(hg, 'memory_level', return_value=100), mock.patch.object(hg, 'WSL', False), \
                mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL):   # the Mac's lock
            with hg.HeavyLock(log=lambda m: None):
                out = subprocess.run([sys.executable, '-c', probe, str(hg.LOCK_PATH)],
                                     capture_output=True, text=True).stdout.strip()
                self.assertEqual(out, 'held')
                with hg.HeavyLock(log=lambda m: None):   # nested use in the holder must not deadlock
                    pass
        out = subprocess.run([sys.executable, '-c', probe, str(hg.LOCK_PATH)], capture_output=True, text=True).stdout.strip()
        self.assertEqual(out, 'free')


    def test_on_the_pc_the_gate_is_the_only_scheduler(self):
        # Under the gate nothing waits: not on a lock, memory, another Unity or GPU load; outside it, heavy work refuses.
        busy = mock.patch.object(hg, 'memory_level', side_effect=AssertionError('waited on memory'))
        with mock.patch.object(hg, 'WSL', True), busy, mock.patch.object(hg, 'windows', side_effect=AssertionError('waited on Unity')), \
                mock.patch.object(hg.subprocess, 'run', side_effect=AssertionError('waited on GPU load')), \
                mock.patch.object(hg.fcntl, 'flock', side_effect=AssertionError('took a lock')):
            with mock.patch.dict(os.environ, {'AGENTWORLD_GATE_JOB': '1'}):
                with hg.HeavyLock(log=lambda m: None):
                    pass
            with mock.patch.dict(os.environ, {}, clear=False):
                for k in (hg.GATED_ENV, 'AGENTWORLD_GATE_JOB', 'AGENTWORLD_GPU_JOB'):
                    os.environ.pop(k, None)
                with self.assertRaises(SystemExit):
                    hg.HeavyLock(log=lambda m: None).__enter__()

    def test_windows_job_gets_windows_paths_in_arguments_and_environment(self):
        # Unity.exe cannot read /mnt/c/... : a path argument, a path in the job file and a path variable (the solid-bake
        # Python) must all reach it as C:\\...; other ACOUSTIC_ variables pass unchanged.
        to_windows = lambda p: 'C:' + str(p).removeprefix('/mnt/c').replace('/', '\\')
        env = {'ACOUSTIC_SOLID_PYTHON': '/mnt/c/aw/solid/Scripts/python.exe', 'ACOUSTIC_TEST_WORK_FRACTION': '0.5', 'PATH': '/bin'}
        with mock.patch.object(hg, 'WSL', True), mock.patch.object(hg, 'windows_path', to_windows):
            command, out = hg.host_command(['nice', '-n', '19', '/mnt/c/Unity.exe', '-batchmode', '-projectPath', '/mnt/c/aw/runner'], env)
            self.assertEqual(hg.host_path(Path('/mnt/c/aw/out')), 'C:\\aw\\out')
        self.assertEqual(command, ['/mnt/c/Unity.exe', '-batchmode', '-projectPath', 'C:\\aw\\runner'])
        self.assertEqual(sorted(out['WSLENV'].split(':')), ['ACOUSTIC_SOLID_PYTHON/p', 'ACOUSTIC_TEST_WORK_FRACTION'])

    def test_gpu_gate_hands_the_job_to_the_gate_once(self):
        # Like the real gate: take its flags, run the job with the gate's own marker. The job must run, not enter the
        # gate again, and only a timing run passes a flag (--alone): other jobs run at the size the gate measured.
        gate = Path(self._tmp.name) / 'gate'
        gate.write_text('#!/bin/sh\nf=; while [ "${1#--}" != "$1" ]; do f="$f $1"; shift; done\n'
                        'echo "gate$f" >> "$OUT"; [ "$(wc -l < "$OUT")" -lt 5 ] || exit 9\n'
                        'AGENTWORLD_GATE_JOB=1 exec "$@"\n')
        gate.chmod(0o755)
        out = Path(self._tmp.name) / 'out'
        code = (f'import sys; sys.path.insert(0, {str(Path(hg.__file__).parent)!r}); import heavy_guard as hg; from pathlib import Path; '
                f'hg.WSL, hg.GATE = True, Path({str(gate)!r}); hg.gpu_gate(); open({str(out)!r}, "a").write("job\\n")')
        env = {k: v for k, v in os.environ.items() if k not in (hg.GATED_ENV, 'AGENTWORLD_GATE_JOB', 'AGENTWORLD_GPU_JOB', hg.HELD_ENV, hg.QUIET_ENV)}
        job = Path(self._tmp.name) / 'job.py'   # a file, since the gate reruns sys.argv
        job.write_text(code)
        subprocess.run([sys.executable, str(job)], env={**env, hg.QUIET_ENV: '1', 'OUT': str(out)}, capture_output=True, text=True, timeout=30)
        subprocess.run([sys.executable, str(job)], env={**env, 'OUT': str(out)}, capture_output=True, text=True, timeout=30)
        self.assertEqual(out.read_text().split('\n')[:-1], ['gate --gpu --alone --', 'job', 'gate --gpu --', 'job'])
        gate.unlink()   # a missing gate stops the job instead of running it outside the queue
        missing = subprocess.run([sys.executable, str(job)], env={**env, 'OUT': str(out)}, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('missing', missing.stderr)
        self.assertEqual(out.read_text().split('\n')[:-1][-1], 'job')
        self.assertEqual(len(out.read_text().split('\n')[:-1]), 4)

    def test_start_allows_warning_pressure_but_not_critical_or_low_memory(self):
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.WARNING), \
                mock.patch.object(hg, 'memory_level', return_value=40):
            self.assertIsNone(hg.start_problem())
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.CRITICAL), \
                mock.patch.object(hg, 'memory_level', return_value=40):
            self.assertIn('critical', hg.start_problem())
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.WARNING), \
                mock.patch.object(hg, 'memory_level', return_value=10):
            self.assertIn('available', hg.start_problem())

    def test_wait_out_pauses_until_memory_recovers_and_resets_swap_baseline(self):
        calls = []
        with mock.patch.object(hg, 'swap_used', return_value=0):
            watch = hg.SystemWatch()
        pressure = iter([hg.CRITICAL, hg.CRITICAL, hg.WARNING])
        with mock.patch.object(hg, 'memory_pressure', side_effect=lambda: next(pressure)), \
                mock.patch.object(hg, 'memory_level', return_value=40), \
                mock.patch.object(hg, 'swap_used', return_value=hg.GIB), \
                mock.patch.object(hg.time, 'sleep'):
            hg.SystemWatch.wait_out(watch, log=lambda m: None,
                                    pause=lambda: calls.append('pause'), resume=lambda: calls.append('resume'))
        self.assertEqual(calls, ['pause', 'resume'])
        self.assertEqual(watch.swap_start, hg.GIB)
        with mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL), \
                mock.patch.object(hg, 'memory_level', return_value=40), \
                mock.patch.object(hg, 'swap_used', return_value=hg.GIB):
            self.assertEqual(watch.wait_out(log=lambda m: None, pause=lambda: calls.append('x')), 0.0)
        self.assertEqual(calls, ['pause', 'resume'])

    def test_cli_runs_a_command_and_stops_one_that_exceeds_its_limit(self):
        with mock.patch.object(hg, 'memory_level', return_value=100), mock.patch.dict(os.environ, {'AGENTWORLD_GATE_JOB': '1'}), \
                mock.patch.object(hg, 'memory_pressure', return_value=hg.NORMAL), \
                mock.patch.object(hg, 'swap_used', return_value=0):
            self.assertEqual(hg.run([sys.executable, '-c', 'pass'], log=lambda m: None), 0)
            hog = 'b = bytearray(400 * 1024 * 1024); b[::4096] = b"x" * len(b[::4096]); import time; time.sleep(30)'
            started = __import__('time').monotonic()
            self.assertEqual(hg.run([sys.executable, '-c', hog], limit=200 * 1024 * 1024, log=lambda m: None), 3)
            self.assertLess(__import__('time').monotonic() - started, 20)


    def test_tree_kill_reaches_a_helper_in_its_own_group_after_the_parent_exits(self):
        # Like Unity's shader compiler: a child that calls setsid and outlives its parent.
        parent = ('import os, subprocess, sys, time\n'
                  'c = subprocess.Popen([sys.executable, "-c", "import os, time; os.setsid(); time.sleep(60)"])\n'
                  'print(c.pid, flush=True); time.sleep(1)')
        process = subprocess.Popen([sys.executable, '-c', parent], stdout=subprocess.PIPE, text=True,
                                   start_new_session=True)
        helper = int(process.stdout.readline())
        jobs = hg.ProcessTree(process.pid)
        for _ in range(20):
            jobs.footprint()
            if helper in jobs.seen:
                break
            subprocess.run(['sleep', '0.05'])
        process.wait()                                  # parent gone; helper reparented, own group
        self.assertIsNotNone(hg.start_time(helper))
        self.assertIn(helper, jobs.alive())
        jobs.kill(grace=5)
        for _ in range(50):
            if hg.start_time(helper) is None:
                break
            subprocess.run(['sleep', '0.1'])
        self.assertIsNone(hg.start_time(helper))


if __name__ == '__main__':
    unittest.main()
