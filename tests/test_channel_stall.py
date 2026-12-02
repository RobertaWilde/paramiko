"""
Acceptance tests for channel send-window backpressure and stall detection.

Three peer behaviors are exercised for write operations:

* a peer that reads normally -- writes complete successfully;
* a slow peer that reads in small chunks but keeps the window moving --
  writes still complete and no stall error is raised;
* a peer that never reads -- once the window is exhausted, the write raises
  `.ChannelStallTimeout` within the configured threshold instead of
  blocking forever.
"""

import socket
import threading
import time
import unittest

from paramiko import (
    Channel,
    ChannelStallTimeout,
    RSAKey,
    Transport,
)

from ._loop import LoopSocket
from ._util import TestServer, _support

# Small remote window so the window is exhausted quickly without pushing
# megabytes through the in-memory loop sockets.
SERVER_WINDOW = 16 * 1024
SERVER_PACKET = 8 * 1024

# Payload large enough to exhaust the remote window several times over.
PAYLOAD = b"x" * (SERVER_WINDOW * 4)

STALL_TIMEOUT = 0.5
# Generous ceiling for any write call that is expected to return (success or
# expected error).  The tests fail rather than hanging if this is exceeded.
HARD_DEADLINE = 10.0


class ChannelStallTest(unittest.TestCase):
    def setUp(self):
        self.socks = LoopSocket()
        self.sockc = LoopSocket()
        self.sockc.link(self.socks)

        self.tc = Transport(self.sockc)
        self.ts = Transport(
            self.socks,
            default_window_size=SERVER_WINDOW,
            default_max_packet_size=SERVER_PACKET,
        )
        host_key = RSAKey.from_private_key_file(_support("rsa.key"))
        self.ts.add_server_key(host_key)

        event = threading.Event()
        self.ts.start_server(event, TestServer())
        self.tc.connect(
            hostkey=RSAKey(data=host_key.asbytes()),
            username="slowdive",
            password="pygmalion",
        )
        event.wait(5.0)
        self.assertTrue(event.is_set())

        self.chan = self.tc.open_session()
        self.chan.invoke_shell()
        self.schan = self.ts.accept(5.0)
        self.assertIsNotNone(self.schan)

        self.chan.set_stall_timeout(STALL_TIMEOUT)

    def tearDown(self):
        self.tc.close()
        self.ts.close()
        self.socks.close()
        self.sockc.close()

    def _run_in_thread(self, func):
        result = {}

        def runner():
            try:
                result["value"] = func()
            except BaseException as error:
                result["error"] = error

        thread = threading.Thread(target=runner)
        thread.daemon = True
        thread.start()
        return thread, result

    def test_normal_reader_write_completes(self):
        """A peer that continuously drains the channel lets writes finish."""
        received = bytearray()

        def drain():
            while len(received) < len(PAYLOAD):
                chunk = self.schan.recv(SERVER_PACKET)
                if not chunk:
                    break
                received.extend(chunk)

        reader = threading.Thread(target=drain)
        reader.daemon = True
        reader.start()

        thread, result = self._run_in_thread(
            lambda: self.chan.sendall(PAYLOAD)
        )
        thread.join(HARD_DEADLINE)

        self.assertFalse(
            thread.is_alive(), "sendall blocked despite active reader"
        )
        self.assertNotIn("error", result)
        reader.join(HARD_DEADLINE)
        self.assertEqual(bytes(received), PAYLOAD)

    def test_slow_reader_write_completes_without_stall_error(self):
        """A slow but progressing peer never trips the stall timeout."""
        received = bytearray()

        def drain_slowly():
            while len(received) < len(PAYLOAD):
                chunk = self.schan.recv(2048)
                if not chunk:
                    break
                received.extend(chunk)
                # Sleep long enough that the writer experiences multiple
                # zero-window waits, but well under the stall threshold.
                time.sleep(STALL_TIMEOUT / 4)

        reader = threading.Thread(target=drain_slowly)
        reader.daemon = True
        reader.start()

        thread, result = self._run_in_thread(
            lambda: self.chan.sendall(PAYLOAD)
        )
        thread.join(HARD_DEADLINE)

        self.assertFalse(
            thread.is_alive(), "sendall blocked on a slow reader"
        )
        self.assertNotIn("error", result)
        reader.join(HARD_DEADLINE)
        self.assertEqual(bytes(received), PAYLOAD)

    def test_non_reader_write_raises_stall_timeout(self):
        """A peer that never reads causes a bounded error, not a hang."""
        thread, result = self._run_in_thread(
            lambda: self.chan.sendall(PAYLOAD)
        )

        start = time.time()
        thread.join(HARD_DEADLINE)
        self.assertFalse(
            thread.is_alive(), "sendall blocked forever on a stalled peer"
        )

        error = result.get("error")
        self.assertIsInstance(error, ChannelStallTimeout)
        # It remains a socket.timeout for backwards-compatible except clauses.
        self.assertIsInstance(error, socket.timeout)
        # The error must fire around the stall threshold, not the hard
        # deadline.
        self.assertLess(time.time() - start, HARD_DEADLINE / 2)

    def test_stall_timeout_does_not_shadow_operation_timeout(self):
        """The shorter per-operation timeout still wins when configured."""
        self.chan.settimeout(STALL_TIMEOUT / 4)

        thread, result = self._run_in_thread(
            lambda: self.chan.sendall(PAYLOAD)
        )
        thread.join(HARD_DEADLINE)

        self.assertFalse(thread.is_alive())
        error = result.get("error")
        self.assertIsInstance(error, socket.timeout)
        self.assertNotIsInstance(error, ChannelStallTimeout)

    def test_stall_detection_disabled_by_default(self):
        """Newly created channels keep the historical unbounded default."""
        chan = Channel(0)
        self.assertIsNone(chan.stall_timeout)
        self.assertIsNone(chan.get_stall_timeout())
