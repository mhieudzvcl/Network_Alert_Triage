import json
import time
import argparse
import subprocess
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests
from inject_real_fault import REAL_FAULTS

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=int, default=60)
parser.add_argument("--cooldown", type=int, default=60)
args = parser.parse_args()

DURATION = args.duration
COOLDOWN = args.cooldown

if DURATION < 45 or COOLDOWN < 45:
    raise SystemExit("Duration and cooldown must be >= 45s")

faults = deepcopy(REAL_FAULTS)

# ==========================================
# 1. Add two new types of fault
# ==========================================

faults["backend_outage"] = {
    "title": "Backend API Outage",
    "root_device": "app-api",
    "inject_cmd": ["docker", "stop", "app-api"],
    "restore_cmd": ["docker", "start", "app-api"]
}

faults["nginx_outage"] = {
    "title": "Nginx Outage",
    "root_device": "web-nginx",
    "inject_cmd": ["docker", "stop", "web-nginx"],
    "restore_cmd": ["docker", "start", "web-nginx"]
}

# Use actual Docker network and IP
networks = json.loads(subprocess.check_output(
    [
        "docker", "inspect", "app-api",
        "--format", "{{json .NetworkSettings.Networks}}"
    ],
    text=True
))

net = next(
    (n for n in networks if n.endswith("monitoring-net")),
    None
)

if not net:
    raise SystemExit("Monitoring network not found")

ip = networks[net]["IPAddress"]

faults["network_partition"]["inject_cmd"] = [
    "docker", "network", "disconnect",
    net, "app-api"
]

faults["network_partition"]["restore_cmd"] = [
    "docker", "network", "connect",
    "--ip", ip, net, "app-api"
]

# Ensure stress process remains active during the fault
for scenario in ["cpu_stress", "memory_stress"]:
    cmd = faults[scenario]["inject_cmd"]
    cmd[cmd.index("--timeout") + 1] = f"{DURATION + 15}s"

# ==========================================
# 2. Define ten test cases
# ==========================================

cases = [
    ("01_db_outage", ["db_outage"]),
    ("02_dns_outage", ["dns_outage"]),
    ("03_cache_outage", ["cache_outage"]),
    ("04_network_partition", ["network_partition"]),
    ("05_network_latency", ["network_latency"]),
    ("06_cpu_stress", ["cpu_stress"]),
    ("07_memory_stress", ["memory_stress"]),
    ("08_backend_outage", ["backend_outage"]),
    ("09_nginx_outage", ["nginx_outage"]),
    ("10_dual_incident", ["nginx_outage", "cpu_stress"])
]

def now():
    return datetime.now(timezone.utc)

def parse_time(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

def run(cmd, allow_exit_1=False):
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, timeout=45)

    if result.returncode != 0:
        if not (allow_exit_1 and result.returncode == 1):
            raise RuntimeError(
                f"Command failed: {cmd}"
            )

def check_clean():
    requests.get(
        "http://localhost:8088/api/health",
        timeout=10
    ).raise_for_status()

    data = requests.get(
        "http://localhost:9090/api/v1/alerts",
        timeout=10
    ).json()

    if data.get("status") != "success":
        raise RuntimeError("Cannot query Prometheus")

    active = data["data"]["alerts"]

    if active:
        raise RuntimeError(
            "Lab still has active alerts: " +
            str([a["labels"].get("alertname") for a in active])
        )

# ==========================================
# 3. Execute real faults
# ==========================================

check_clean()

started = now()

out = Path("results") / (
    "benchmark10_" + started.strftime("%Y%m%d_%H%M%S")
)

out.mkdir(parents=True)

events = []

for index, (case, scenarios) in enumerate(cases, 1):

    print(f"\n=== CASE {index}/10: {case} ===")

    attempted = []
    activated = []

    try:
        for scenario in scenarios:
            cfg = faults[scenario]

            event = {
                "case_id": case,
                "incident_id": f"{case}-{scenario}",
                "scenario": scenario,
                "title": cfg["title"],
                "root_device": cfg["root_device"],
                "started_at": now().isoformat()
            }

            attempted.append((scenario, event))

            run(cfg["inject_cmd"])
            activated.append(event)

        print(f"Holding fault for {DURATION}s")
        time.sleep(DURATION)

    finally:
        errors = []

        for scenario, event in reversed(attempted):
            event["ended_at"] = now().isoformat()

            try:
                run(
                    faults[scenario]["restore_cmd"],
                    allow_exit_1=scenario in [
                        "cpu_stress", "memory_stress"
                    ]
                )
            except Exception as exc:
                errors.append(str(exc))

        events.extend(activated)

        (out / "live_ground_truth.json").write_text(
            json.dumps(events, indent=2)
        )

        if errors:
            raise RuntimeError(
                f"Restore errors: {errors}"
            )

    print(f"Cooldown: {COOLDOWN}s")
    time.sleep(COOLDOWN)

    check_clean()

# ==========================================
# 4. Collect actual alerts
# ==========================================

response = requests.get(
    "http://localhost:5000/alerts",
    timeout=15
)

response.raise_for_status()

raw = [
    a for a in response.json()["alerts"]
    if parse_time(a["timestamp"]) >= started
]

(out / "raw_alerts.json").write_text(
    json.dumps(raw, indent=2, ensure_ascii=False)
)

# ==========================================
# 5. Ground Truth matching
# ==========================================

http_alerts = {
    "HTTPServiceDown",
    "HTTP5xxServerError",
    "HighHTTPLatency"
}

network_alerts = {
    "TCPPortUnreachable",
    "ICMPHostUnreachable",
    "HighICMPLatency"
}

def related(alert, event):

    name = alert.get("alert_name")
    device = alert.get("instance")
    scenario = event["scenario"]
    root = event["root_device"]

    if scenario == "cpu_stress":
        return (
            device == "net-gateway"
            and name == "ContainerHighCPU"
        )

    if scenario == "memory_stress":
        return (
            device == "net-gateway"
            and name in {
                "ContainerHighMemory",
                "ContainerHighCPU"
            }
        )

    if scenario == "network_latency":
        return (
            device == "net-gateway"
            and name in network_alerts
        )

    if scenario == "nginx_outage":
        return (
            device == "web-nginx"
            and name in http_alerts | network_alerts
        )

    if scenario == "dns_outage":
        if device == "coredns":
            return name in network_alerts | {
                "DNSResolutionFailed",
                "HighDNSLatency"
            }

    if device == root and name in network_alerts:
        return True

    return (
        device in {"app-api", "web-nginx"}
        and name in http_alerts
    )

labeled = []
seen = set()

for alert in raw:

    key = (
        alert.get("fingerprint") or (
            alert.get("alert_name"),
            alert.get("instance"),
            str(alert.get("labels"))
        ),
        alert["timestamp"]
    )

    if key in seen:
        continue

    seen.add(key)

    timestamp = parse_time(alert["timestamp"])

    matches = [
        event for event in events
        if (
            parse_time(event["started_at"])
            <= timestamp
            <= parse_time(event["ended_at"])
               + timedelta(seconds=25)
        )
        and related(alert, event)
    ]

    item = dict(alert)

    if len(matches) == 1:
        event = matches[0]

        item["ground_truth_incident_id"] = (
            event["incident_id"]
        )

        item["is_root_cause"] = (
            alert.get("instance") == event["root_device"]
        )

    else:
        item["ground_truth_incident_id"] = "noise"
        item["is_root_cause"] = False

    labeled.append(item)

(out / "live_alerts.json").write_text(
    json.dumps(labeled, indent=2, ensure_ascii=False)
)

# ==========================================
# 6. Check incident coverage
# ==========================================

from collections import Counter

counts = Counter(
    a["ground_truth_incident_id"]
    for a in labeled
)

print("\n=== BENCHMARK SUMMARY ===")
print("Test cases:", len(cases))
print("Injected incidents:", len(events))
print("Raw alerts:", len(raw))
print("Unique alerts:", len(labeled))

missing = []

for event in events:
    incident = event["incident_id"]
    total = counts[incident]

    print(incident, ":", total)

    if total == 0:
        missing.append(incident)

print("Output:", out)

if missing:
    raise SystemExit(
        f"Incidents without matching alerts: {missing}"
    )

print("SUCCESS: All incidents have alerts.")
