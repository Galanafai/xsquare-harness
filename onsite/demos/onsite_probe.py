#!/usr/bin/env python3
"""On-site pre-flight probe for the robot station.

Run it once the organizers hand over the connection package, before starting
any relay. It answers the questions that otherwise cost a failed first run:

* which local IP the robot must use in ``ws://<ip>:8001``;
* whether the relay port can be bound (port free, no firewall surprise);
* whether the assigned robot answers on HTTP (WebUI) and SSH;
* whether this machine can reach WALLX with the credentials we hold.

Nothing here starts a relay, moves the robot or stores images. It only opens
short TCP/WebSocket connections and prints a summary.

Usage (from the repository root)::

    # Full pre-flight once the robot IP is known
    participant-guide/.venv/bin/python -m demos.onsite_probe \
        --robot 10.136.22.169 --port 8001 \
        --guide-key API_Tutorial_and_User_Guide.docx

    # Skip the cloud check when the station endpoint is LAN-only
    participant-guide/.venv/bin/python -m demos.onsite_probe --robot 10.0.0.42 --no-wallx
"""

import argparse
import asyncio
import json
import re
import socket
import subprocess
import sys

import msgpack
from websockets.asyncio.client import connect

from demos.harness import resolve_headers, WALLX_URL


def local_ipv4s():
    """Return ``(interface, address)`` for every non-loopback IPv4 address."""
    found = []
    try:
        result = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5)
        interface = "?"
        for line in result.stdout.splitlines():
            if line and not line[0].isspace():
                interface = line.split(":")[0]
            match = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)", line)
            if match and not match.group(1).startswith("127."):
                found.append((interface, match.group(1)))
    except (OSError, subprocess.SubprocessError):
        pass
    if not found:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("8.8.8.8", 80))
                found.append(("default", probe.getsockname()[0]))
        except OSError:
            pass
    # en0/en1 first: those are the LAN candidates on a MacBook.
    found.sort(key=lambda item: (not item[0].startswith("en"), item[0]))
    return found


def can_bind(host, port):
    """True when the relay could listen on this address:port right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((host, port))
            server.listen(1)
            return True
        except OSError:
            return False


def tcp_open(host, port, timeout):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def wallx_check(headers, timeout):
    """Handshake only: confirms endpoint and credentials, sends no images."""
    async with connect(WALLX_URL, additional_headers=headers, open_timeout=timeout,
                       max_size=None, proxy=None) as socket_:
        metadata = await asyncio.wait_for(socket_.recv(), timeout * 2)
    data = msgpack.unpackb(metadata, raw=False)
    transport = data.get("image_transport") or {}
    return {
        "model": data.get("model"),
        "model_version": data.get("model_version"),
        "valid_rows": data.get("valid_rows"),
        "encodings": transport.get("supported_view_encodings"),
        "default_encoding": transport.get("default_view_encoding"),
        "overload_close_code": (data.get("serving_capacity") or {}).get("overload_close_code"),
    }


def emit(ok, label, detail=""):
    mark = "PASS" if ok is True else ("FAIL" if ok is False else "INFO")
    print(f"[{mark}] {label}{': ' + detail if detail else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", help="assigned robot hostname or IP (WebUI + SSH)")
    parser.add_argument("--port", type=int, default=8001, help="local relay port (default 8001)")
    parser.add_argument("--headers", help="JSON file with upstream handshake headers")
    parser.add_argument("--guide-key", help="participant DOCX containing the WALLX key")
    parser.add_argument("--no-wallx", action="store_true", help="skip the WALLX handshake")
    parser.add_argument("--timeout", type=float, default=10.0, help="per-check timeout, seconds")
    parser.add_argument("--strict", action="store_true", help="exit 1 if a required check fails")
    args = parser.parse_args()

    report = {"local": [], "checks": {}}
    print("== onsite probe ==", flush=True)

    addresses = local_ipv4s()
    report["local"] = [{"interface": name, "address": address} for name, address in addresses]
    if not addresses:
        emit(False, "local IPv4", "no non-loopback address; are you on the venue network?")
    for name, address in addresses:
        emit(None, f"local IPv4 {name}", address)
    lan_address = addresses[0][1] if addresses else None

    bind_ok = can_bind("0.0.0.0", args.port)
    report["checks"]["bind"] = bind_ok
    emit(bind_ok, f"relay can bind 0.0.0.0:{args.port}",
         "" if bind_ok else "port in use -> pick another --port or stop the old relay")

    if args.robot:
        for port, what in ((80, "WebUI HTTP"), (22, "SSH")):
            ok = tcp_open(args.robot, port, args.timeout)
            report["checks"][what] = ok
            emit(ok, f"robot {args.robot}:{port} ({what})",
                 "" if ok else "check the robot IP/subnet, or ask the organizers")
        if lan_address:
            emit(None, "robot reach-back test",
                 f"on the robot run: nc -zv {lan_address} {args.port} "
                 f"(after the relay starts)")

    if not args.no_wallx:
        try:
            headers = resolve_headers(args.headers, args.guide_key)
            info = asyncio.run(asyncio.wait_for(wallx_check(headers, args.timeout),
                                                args.timeout * 3))
            report["checks"]["wallx"] = info
            emit(True, "WALLX handshake",
                 f"{info['model']} {info['model_version']}, valid_rows={info['valid_rows']}")
            emit(None, "image transport",
                 f"{info['encodings']} (default {info['default_encoding']})")
            if info.get("overload_close_code"):
                emit(None, "overload close code", str(info["overload_close_code"]))
        except Exception as error:  # noqa: BLE001 - report the on-site failure verbatim
            report["checks"]["wallx"] = False
            emit(False, "WALLX handshake", f"{type(error).__name__}: {error}")
            emit(None, "hint", "cloud key wrong/expired, or the station wants its LAN endpoint "
                               "(set WALLX_ENDPOINT=ws://host:port)")

    if args.robot:
        print("\nWebUI:", flush=True)
        print(f'  open "http://{args.robot}/" and pick Local Environment', flush=True)
        print(f"  port 80 unreachable? ssh -N -L 8080:127.0.0.1:80 <user>@<ROBOT_IP>{args.robot} "
              f"then open http://127.0.0.1:8080/", flush=True)

    if lan_address:
        print("\nnext:", flush=True)
        print(f"  1) WebUI model address: ws://{lan_address}:{args.port}", flush=True)
        print("  2) start the relay:", flush=True)
        print(f"     participant-guide/.venv/bin/python -m demos.harness --passthrough \\\n"
              f"       --host 0.0.0.0 --port {args.port} --dump-frame "
              f"--guide-key API_Tutorial_and_User_Guide.docx", flush=True)
        print(f"  3) upload the task JSON:\n"
              f"     scp demos/demo_2_snapfit_carrot/local_snapfit_carrot.json \\\n"
              f"       <user>@<ROBOT_IP>{args.robot or '<robot-ip>'}:/home/xr/diversity/", flush=True)

    print(json.dumps({"event": "onsite_probe", **report}), flush=True)

    required = [report["checks"].get("bind")]
    if args.robot:
        required += [report["checks"].get("WebUI HTTP")]
    if args.strict and not all(required):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
