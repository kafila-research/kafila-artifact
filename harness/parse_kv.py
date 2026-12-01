"""Turn slog's key=value lines into JSON, one object per line.

The runner logs structured records that are easy to read and awkward to parse
by eye at scale. This is the smallest thing that turns them into data without
adding a second output format to the product for the benefit of a sweep.
"""
import json
import re
import sys

PAIR = re.compile(r'(\w+)=("[^"]*"|\S+)')

out = []
for line in sys.stdin:
    d = {}
    for k, v in PAIR.findall(line):
        v = v.strip('"')
        if re.fullmatch(r'-?\d+', v):
            d[k] = int(v)
        elif re.fullmatch(r'-?\d*\.\d+', v):
            d[k] = float(v)
        elif v in ("true", "false"):
            d[k] = v == "true"
        else:
            d[k] = v
    if d:
        out.append(d)
print(json.dumps(out))
