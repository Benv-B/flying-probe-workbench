"""Late controller power-on/reset recovery; in-memory serial only, no hardware access."""
import pathlib
import runpy
import threading
import unittest

fixture = runpy.run_path(str(pathlib.Path(__file__).with_name("motion_reconnect_selftest.py")))
Machine = fixture["Machine"]


class BootRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.machine = Machine("fake-controller", 115200)
        self.machine.initializing = False
        self.machine.state = "Idle"
        self.writes = []
        self.machine._write = self.acknowledge

    def acknowledge(self, data):
        self.writes.append(data)
        if data == b"$$\n":
            self.machine._handle("$13=0")
        self.machine._handle("ok")

    def banner(self):
        self.machine._handle("Grbl test ['$' for help]", source=self.machine.ser)

    def idle(self):
        self.machine._handle("<Idle|MPos:0,0,0>", source=self.machine.ser)

    def test_late_power_on_recovers_units_once_without_movement(self):
        self.machine.command_synced = False  # Initial M5 timed out before controller power-on.
        self.machine.homed = True
        self.machine.report_inches = True
        self.banner()
        self.assertTrue(self.machine.initializing)
        self.assertFalse(self.machine.homed)
        self.assertIsNone(self.machine.report_inches)
        self.assertIn("初始化", self.machine.home())
        self.idle()
        self.machine._recover_modes()
        self.machine._recover_modes()
        self.assertEqual(self.writes, [b"M5\n", b"G90\n", b"G21\n", b"$$\n"])
        self.assertIs(self.machine.report_inches, False)
        self.assertFalse(self.machine.initializing or self.machine.homed)
        self.assertIn("请先回零", self.machine.msg)

    def test_waits_for_status_before_initializing(self):
        self.banner()
        self.machine._recover_modes()
        self.assertEqual(self.writes, [])
        self.assertTrue(self.machine.initializing)

    def test_stop_owns_reset_initialization(self):
        self.machine.stopping = True
        self.banner()
        self.idle()
        self.machine._recover_modes()
        self.assertEqual(self.writes, [])
        self.assertTrue(self.machine.init_modes(source=self.machine.ser))
        self.machine.stopping = False
        self.machine._recover_modes()
        self.assertEqual(len(self.writes), 4)

    def test_old_port_and_session_cannot_initialize_new_session(self):
        self.banner()
        self.idle()
        old_port, old_session = self.machine.ser, self.machine.serial_session
        self.machine._drop(old_port, OSError("unplug"))
        self.machine.open_port()
        self.assertIsNone(self.machine.init_modes(source=old_port, expected_session=old_session))
        self.machine._handle("Grbl stale", source=old_port)
        self.assertIsNone(self.machine.init_requested)
        self.assertEqual(self.writes, [])

    def test_reset_during_initialization_preserves_new_recovery_request(self):
        self.banner()
        self.idle()
        def reset_on_write(data):
            self.writes.append(data)
            self.banner()
            self.idle()
        self.machine._write = reset_on_write
        self.machine._recover_modes()
        self.assertEqual(self.writes, [b"M5\n"])
        self.assertEqual(self.machine.init_requested, self.machine.serial_session)
        self.assertTrue(self.machine.initializing)
        self.machine._write = self.acknowledge
        self.machine._recover_modes()
        self.assertFalse(self.machine.initializing)
        self.assertEqual(len(self.writes), 5)

    def test_timeout_does_not_automatically_replay_commands(self):
        self.banner()
        self.idle()
        def timeout(cmd, timeout=5, guard=None):
            self.assertTrue(guard())
            self.writes.append(cmd)
            self.machine._invalidate_position("test timeout", desynced=True)
            raise TimeoutError()
        self.machine.send_line = timeout
        self.machine._recover_modes()
        self.machine._recover_modes()
        self.assertEqual(self.writes, ["M5"])
        self.assertFalse(self.machine.command_synced or self.machine.homed)
        self.assertIn("初始化未完成", self.machine.msg)

    def test_duplicate_recovery_owner_does_not_overwrite_success(self):
        self.banner()
        self.idle()
        expected = self.machine.serial_session
        self.assertTrue(self.machine.init_modes())  # Startup/stop owner completed first.
        self.assertIsNone(self.machine.init_modes(expected_session=expected))
        self.assertEqual(len(self.writes), 4)

    def test_supervisor_recovers_connected_controller(self):
        self.banner()
        self.idle()
        original = self.machine._recover_modes
        def recover_once():
            original()
            self.machine.running = False
        self.machine._recover_modes = recover_once
        worker = threading.Thread(target=self.machine._supervisor)
        worker.start()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.writes, [b"M5\n", b"G90\n", b"G21\n", b"$$\n"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
