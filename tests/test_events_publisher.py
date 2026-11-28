"""The event publisher must keep trying: an outage must not silence navigator until it is restarted."""
import socket
import threading
import time

import pytest

pytest.importorskip("nats")

from navigator import events  # noqa: E402


class FakeBus:
    """Speaks just enough of the NATS protocol to accept a publisher and record what it sends."""

    def __init__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]  # reserved for later: the server starts out down
        self.subjects = []
        self._listener = None
        self._conns = []

    def start(self):
        self._listener = socket.socket()
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", self.port))
        self._listener.listen()
        threading.Thread(target=self._accept, args=(self._listener,), daemon=True).start()

    def _accept(self, listener):
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            if listener is not self._listener:
                conn.close()
                return
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            conn.sendall(b'INFO {"server_id":"fake","version":"2.10.0","proto":1,"max_payload":1048576}\r\n')
            reader = conn.makefile("rb")
            for line in reader:
                fields = line.split()
                if fields[:1] == [b"PING"]:
                    conn.sendall(b"PONG\r\n")
                elif fields[:1] == [b"PUB"]:
                    reader.read(int(fields[-1]) + 2)
                    self.subjects.append(fields[1].decode())
        except OSError:
            pass

    def stop(self):
        listener, self._listener = self._listener, None
        for sock in ([listener] if listener else []) + self._conns:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        self._conns = []


def delivers(bus, publisher, event_type, when):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        publisher.publish(events._new_event(events.TraceContext(), event_type, "info", "operational", {}))
        time.sleep(0.05)
        if any(s.endswith("." + event_type) for s in bus.subjects):
            return
    pytest.fail(f"no event arrived {when}")


def test_publisher_survives_nats_being_away(monkeypatch):
    monkeypatch.setattr(events, "_RECONNECT_WAIT_S", 0.05)
    bus = FakeBus()
    publisher = events.Publisher(f"nats://127.0.0.1:{bus.port}")  # NATS is not up yet
    try:
        time.sleep(1.5)
        bus.start()
        delivers(bus, publisher, "after_late_start", "after NATS started late")
        bus.stop()
        time.sleep(1.5)
        bus.start()
        delivers(bus, publisher, "after_outage", "after an outage")
    finally:
        publisher.close()
        bus.stop()
