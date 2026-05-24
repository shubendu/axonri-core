"""
LLM host auto-detection.

Runs once at app startup to find which hostname resolves to the
LLM server (llama.cpp or Ollama) from inside the Docker container.

Why needed:
    - Windows Docker Desktop: host.docker.internal works
    - Mac Docker Desktop:     host.docker.internal works
    - Linux Docker Engine:    host.docker.internal NOT available by default
      Fix: add extra_hosts: ['host.docker.internal:host-gateway'] to compose
      This file also tries to detect the gateway from routing tables as fallback.

The result is written to os.environ['LLM_HOST'] and cached for the session.
All subsequent LLM calls read from os.environ — no further detection needed.
"""

import os
import socket
import subprocess
from typing import Optional


def get_docker_gateway() -> Optional[str]:
    """
    Detect the Docker network gateway from inside a Linux container.
    Returns the gateway IP string, or None if detection fails.
    """
    # Method 1: /proc/net/route (Linux — most reliable)
    try:
        with open("/proc/net/route") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3 and parts[1] == "00000000":  # default route
                    hex_ip = parts[2]
                    # Convert little-endian hex to dotted-decimal
                    octets = [
                        str(int(hex_ip[i:i+2], 16))
                        for i in (6, 4, 2, 0)
                    ]
                    return ".".join(octets)
    except (FileNotFoundError, PermissionError, ValueError):
        pass

    # Method 2: ip route command
    try:
        result = subprocess.run(
            ["ip", "route"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        for line in result.stdout.splitlines():
            if "default via" in line:
                parts = line.split("via")
                if len(parts) >= 2:
                    return parts[1].strip().split()[0]
    except Exception:
        pass

    return None


def detect_llm_host(port: int) -> str:
    """
    Find which host resolves to the LLM server from inside this container.
    Result is cached in os.environ['LLM_HOST'].

    Args:
        port: the LLM server port (8080 for llama.cpp, 11434 for Ollama)

    Returns:
        The working host string (updates os.environ['LLM_HOST'])
    """
    # If LLM_HOST_DETECT is not 'auto', use the explicit config
    if os.environ.get("LLM_HOST_DETECT") != "auto":
        return os.environ.get("LLM_HOST", "localhost")

    candidates = [
        "host.docker.internal",  # Windows + Mac (+ Linux with extra_hosts fix)
    ]

    # Add detected gateway as second candidate (Linux fallback)
    gateway = get_docker_gateway()
    if gateway and gateway not in candidates:
        candidates.append(gateway)

    # Common Docker bridge subnets as last-resort fallbacks
    candidates += ["172.17.0.1", "172.18.0.1", "172.19.0.1", "127.0.0.1"]

    print(f"[network] Auto-detecting LLM host on port {port}...")

    for host in candidates:
        try:
            socket.create_connection((host, port), timeout=2).close()
            print(f"[network] LLM found at {host}:{port}")
            os.environ["LLM_HOST"] = host
            return host
        except OSError:
            continue

    print(
        f"[network] WARNING: LLM not reachable on port {port}. "
        f"Is llama.cpp or Ollama running on the host? "
        f"Using configured fallback: {os.environ.get('LLM_HOST', 'localhost')}"
    )
    return os.environ.get("LLM_HOST", "localhost")


def run_network_check(port: int) -> dict:
    """
    Diagnostic check — returns reachability of all candidate hosts.
    Used by /api/health and the network_check.py script.
    """
    candidates = [
        ("host.docker.internal", "host.docker.internal"),
        ("detected gateway",     get_docker_gateway() or "N/A"),
        ("docker bridge",        "172.17.0.1"),
        ("localhost",            "127.0.0.1"),
    ]

    results = {}
    for label, host in candidates:
        if host == "N/A":
            results[label] = {"host": host, "reachable": False, "note": "could not detect"}
            continue
        try:
            socket.create_connection((host, port), timeout=2).close()
            results[label] = {"host": host, "reachable": True}
        except OSError as e:
            results[label] = {"host": host, "reachable": False, "error": str(e)}

    return results
