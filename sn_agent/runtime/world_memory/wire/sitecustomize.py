"""Wire log for the world map (memory N2), loaded by the python kernel and exec scripts via PYTHONPATH.

Since learn12 the agent talks to the game from python clients; the map saw rooms come back but
not which way it went (0 edges in learn12-14). This records, per TCP connection and in order,
the sent lines that match ``SN_WIRE_KEEP`` (move commands; nothing else, so passwords are never
written) and the received text, into ``SN_WIRE_LOG``. Failing to log never breaks the socket.
"""

import codecs
import json
import os
import re
import socket
import threading
import time

_PATH = os.environ.get("SN_WIRE_LOG")
_KEEP = os.environ.get("SN_WIRE_KEEP")

if _PATH and _KEEP:
    _keep = re.compile(_KEEP)
    _lock = threading.Lock()
    _base = socket.socket

    _telnet = re.compile(rb"\xff[\xfb-\xfe].|\xff[\xf0-\xfa]", re.S)  # IAC negotiation, before decoding
    _decoders = {}  # per socket and direction: a character split across two packets still decodes

    def _text(sock, direction, data):
        key = (id(sock), direction)
        if key not in _decoders:
            _decoders[key] = codecs.getincrementaldecoder("utf-8")("replace")
        return _decoders[key].decode(_telnet.sub(b"", bytes(data)))

    def _log(sock, direction, data):
        try:
            if sock.family not in (socket.AF_INET, socket.AF_INET6) or not data:
                return
            text = _text(sock, direction, data)
            if direction == "out":
                text = "\n".join(line for line in text.replace("\r", "").split("\n") if _keep.match(line.strip()))
                if not text:
                    return
            record = {"t": time.time(), "c": f"{os.getpid()}-{sock.fileno()}", "d": direction, "x": text}
            with _lock, open(_PATH, "a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - the game connection matters more than the map
            pass

    class _Socket(_base):
        def send(self, data, *args):
            sent = super().send(data, *args)
            _log(self, "out", memoryview(data)[:sent])
            return sent

        def sendall(self, data, *args):
            result = super().sendall(data, *args)
            _log(self, "out", data)
            return result

        def recv(self, *args):
            data = super().recv(*args)
            _log(self, "in", data)
            return data

        def recv_into(self, buffer, nbytes=0, *args):
            count = super().recv_into(buffer, nbytes, *args)
            _log(self, "in", memoryview(buffer)[:count])
            return count

    socket.socket = _Socket
