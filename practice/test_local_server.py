from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import psutil

import local_server as server


def endpoint(port, peer=None):
    return SimpleNamespace(
        laddr=SimpleNamespace(port=port, ip="127.0.0.1"),
        raddr=SimpleNamespace(port=peer, ip="127.0.0.1") if peer else None,
        status=psutil.CONN_ESTABLISHED if peer else psutil.CONN_LISTEN,
    )


class LocalServerTests(TestCase):
    def setUp(self):
        # No real process creation, listener or network client in these tests.
        self.launch = self.enterContext(patch("local_server.subprocess.Popen"))
        self.probe = self.enterContext(patch("local_server._free_port"))
        self.verify = self.enterContext(patch("local_server.verify_server"))
        self.processes = self.enterContext(patch("local_server.psutil.process_iter", return_value=[]))
        self.enterContext(patch("local_server.SHA256", sha256(b"pinned").hexdigest()))
        self.binary = self.enterContext(patch("local_server.Path.read_bytes", return_value=b"pinned"))
        self.running = Mock(info={"name": "RLBotServer.exe"})
        self.running.exe.return_value = "RLBotServer.exe"
        self.running.cmdline.return_value = ["RLBotServer.exe", "23234"]
        self.running.net_connections.return_value = [endpoint(23234), endpoint(23233)]

    def test_reuse_pinned_server_and_verify_actual_game_link(self):
        game = Mock(info={"name": "RocketLeague.exe"})
        self.processes.return_value = [self.running, game]
        self.running.net_connections.return_value.append(endpoint(23233, 50100))
        game.net_connections.return_value = [endpoint(50100, 23233)]
        self.assertEqual(server.ensure_local_server(), server.ServerStatus(False, 23234, 23233, True))
        game.net_connections.return_value = [endpoint(50101, 23233)]
        self.assertFalse(server.ensure_local_server().connected)
        self.launch.assert_not_called()
        self.probe.assert_not_called()

    def test_do_not_replace_a_different_or_unverifiable_running_server(self):
        self.processes.return_value = [self.running]
        self.binary.return_value = b"other"
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            server.ensure_local_server()
        self.running.exe.side_effect = psutil.AccessDenied()
        with self.assertRaisesRegex(RuntimeError, "verify"):
            server.ensure_local_server()
        self.processes.return_value = [self.running, self.running]
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            server.ensure_local_server()
        self.launch.assert_not_called()

    def test_pinned_release_and_game_port_are_required_before_start(self):
        self.verify.side_effect = RuntimeError("checksum")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            server.ensure_local_server()
        self.probe.assert_not_called()
        self.verify.side_effect = None
        self.probe.side_effect = OSError()
        with self.assertRaisesRegex(RuntimeError, "23233"):
            server.ensure_local_server()
        self.launch.assert_not_called()

    def test_launch_only_hidden_server_and_wait_for_both_listeners(self):
        self.probe.side_effect = [23233, OSError(), 50000]
        self.running.cmdline.return_value = ["RLBotServer.exe", "50000", "23233"]
        self.running.net_connections.side_effect = [[endpoint(50000)], [endpoint(50000), endpoint(23233)]]
        self.launch.return_value.pid = 100
        with patch("local_server.psutil.Process", return_value=self.running) as child, \
                patch("local_server.sleep") as sleep, \
                patch("local_server.subprocess.CREATE_NO_WINDOW", 1, create=True), \
                patch("local_server.subprocess.CREATE_NEW_PROCESS_GROUP", 2, create=True):
            status = server.ensure_local_server()
        self.assertEqual(status, server.ServerStatus(True, 50000, 23233, False))
        self.verify.assert_called_once_with()
        self.assertEqual(self.probe.call_args_list, [
            call(23233, client=False), call(23234, client=True), call(0, client=True)])
        child.assert_called_once_with(100)
        sleep.assert_called_once()
        self.launch.assert_called_once_with(
            [str(server.SERVER), "50000", "23233"], cwd=server.SERVER.parent, shell=False, close_fds=True,
            stdin=server.subprocess.DEVNULL, stdout=server.subprocess.DEVNULL, stderr=server.subprocess.DEVNULL,
            creationflags=3)

    def test_partial_or_mismatched_listener_is_not_a_ready_server(self):
        self.processes.return_value = [self.running]
        self.running.cmdline.return_value = ["RLBotServer.exe", "23234", "23235"]
        with self.assertRaisesRegex(RuntimeError, "port"):
            server.ensure_local_server()
        self.running.is_running.return_value = False
        with self.assertRaisesRegex(RuntimeError, "listeners"):
            server.ensure_local_server()
        self.launch.assert_not_called()
