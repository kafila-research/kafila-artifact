"""One line describing a concurrency measurement, for the sweep's progress output.

A file rather than a python3 -c inside the sweep. The inline version needed
double quotes inside a single-quoted shell string inside a command
substitution, and the escaping that seemed to satisfy all three reached Python
as backslashes and failed to parse -- on the fleet, mid-cell, after the shards
were warm. Anything with quotes in it belongs in a file that can be run on its
own.
"""
import json
import sys

d = json.load(sys.stdin)
clients_ok, clients = d.get("clients_ok", 0), d.get("clients", 0)
line = f"{d.get('aggregate_tok_s', 0)} aggregate tok/s"
if clients_ok != clients:
    line += f" ({clients_ok}/{clients} clients succeeded)"
else:
    line += f" from {clients} client(s)"
if d.get("ttft_median_s") is not None:
    line += f", ttft {d['ttft_median_s'] * 1000:.0f}ms"
print(line)
