#!/usr/bin/env bash
# Put the rendezvous on an always-on host and keep it there.
#
#   ./rendezvous-deploy.sh <user>@<host> [port]
#
# The rendezvous is the one piece of this system that has to be reachable. It
# introduces machines that cannot reach each other and relays between them until
# they can, so it wants to be always-on, cheap, and somewhere outbound traffic
# from both parties is allowed. It holds no model, sees no prompt, and needs no
# GPU.
#
# It is built from protocol/cmd/rendezvous rather than the main binary: that one
# links MLX through cgo, so building it needs a GPU toolchain the rendezvous
# will never call. This is CGO_ENABLED=0, statically linked, about 4 MB, and has
# no glibc version to match against the host.
#
# Port 443 by default, deliberately. A rendezvous is only useful if both parties
# can reach it, and 443 is the port most likely to be allowed out of a
# restrictive network -- which is exactly the network whose members most need
# one. Binding it needs a capability rather than root, which the unit grants.
set -euo pipefail

TARGET="${1:?usage: rendezvous-deploy.sh <user>@<host> [port]}"
PORT="${2:-443}"

# PROTOCOL is a checkout of github.com/kafila-research/protocol. Without one,
# the version the paper's runs used (v0.7.2) is cloned.
if [ -z "${PROTOCOL:-}" ]; then
  PROTOCOL="$(mktemp -d)/protocol"
  git clone -q --branch v0.7.2 --depth 1 https://github.com/kafila-research/protocol.git "$PROTOCOL"
fi
[ -d "$PROTOCOL/cmd/rendezvous" ] || {
  echo "no protocol checkout at $PROTOCOL (set PROTOCOL=)" >&2; exit 1; }

say() { printf '\n== %s\n' "$*"; }

say "building"
BIN="$(mktemp -d)/kafila-rendezvous"
( cd "$PROTOCOL" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
    go build -trimpath -ldflags="-s -w" -o "$BIN" ./cmd/rendezvous )
printf '  %s  (%s)\n' "$(cd "$PROTOCOL" && git rev-parse --short HEAD)" "$(du -h "$BIN" | cut -f1)"

say "copying to $TARGET"
scp -q "$BIN" "$TARGET:/tmp/kafila-rendezvous"

say "installing"
# The unit and the install are one heredoc so the whole thing is a single
# privileged step the operator can read before allowing it.
ssh "$TARGET" "sudo bash -s" <<EOF
set -euo pipefail

install -m 0755 /tmp/kafila-rendezvous /usr/local/bin/kafila-rendezvous
rm -f /tmp/kafila-rendezvous

# Its own unprivileged account: this process is reachable from the internet by
# design, and it needs nothing on the machine beyond a socket.
id kafila >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin kafila

cat > /etc/systemd/system/kafila-rendezvous.service <<'UNIT'
[Unit]
Description=Kafila session rendezvous
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/usr/local/bin/kafila-rendezvous --addr 0.0.0.0:$PORT
User=kafila
Restart=always
RestartSec=2

# Binds a privileged port without being root. Nothing else here needs privilege.
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE

# It reads no files and writes none. Saying so costs nothing and means a flaw
# in it reaches no further than the socket it was given.
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6
MemoryDenyWriteExecute=yes

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now kafila-rendezvous
sleep 2
systemctl is-active kafila-rendezvous
EOF

say "listening on"
# TCP for the control connection and the relayed streams; UDP on the same port
# and the one above it for the reachability probe, which needs two so it can
# tell an address-dependent mapping from an endpoint-independent one.
ssh "$TARGET" "ss -lntu 2>/dev/null | grep -E ':($PORT|$((PORT+1)))\b' || sudo ss -lntu | grep -E ':($PORT|$((PORT+1)))\b'"

cat <<EOF

The host firewall must allow, from anywhere:

  tcp/$PORT      control connections and relayed streams
  udp/$PORT      reachability probe
  udp/$((PORT+1))      reachability probe, second port

On GCP that is:

  gcloud compute firewall-rules create kafila-rendezvous \\
      --allow tcp:$PORT,udp:$PORT,udp:$((PORT+1)) \\
      --source-ranges 0.0.0.0/0 \\
      --target-tags kafila-rendezvous
  gcloud compute instances add-tags <instance> --tags kafila-rendezvous

Check it from somewhere else with:

  research/gpu/rendezvous-check.sh <host> $PORT

EOF
