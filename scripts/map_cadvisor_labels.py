import subprocess
import re
from pathlib import Path

devices = [
    "web-nginx",
    "app-api",
    "postgres-db",
    "redis-cache",
    "net-gateway",
    "coredns"
]

path = Path("config/prometheus/prometheus.yml")
content = path.read_text()

content = re.sub(
    r"(?ms)^    # BEGIN LOCAL LABELS\n.*?^    # END LOCAL LABELS\n",
    "",
    content
)

rules = [
    "    # BEGIN LOCAL LABELS",
    "    metric_relabel_configs:"
]

for name in devices:
    cid = subprocess.check_output(
        ["docker", "inspect", "--format", "{{.Id}}", name],
        text=True
    ).strip()

    rules.extend([
        "      - source_labels: [id]",
        f'        regex: "/docker/{cid}"',
        "        target_label: name",
        f'        replacement: "{name}"'
    ])

    print(f"Mapped {name}: {cid[:12]}")

rules.append("    # END LOCAL LABELS")

target = '      - targets: ["cadvisor:8080"]\n'

if content.count(target) != 1:
    raise SystemExit("Cannot identify cAdvisor scrape config.")

content = content.replace(
    target,
    target + "\n".join(rules) + "\n"
)

path.write_text(content)

print("Prometheus label mapping updated.")
