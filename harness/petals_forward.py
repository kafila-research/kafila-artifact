"""Carry local ports to other machines' tailnet addresses through an HTTP proxy.

    petals_forward.py PROXY LOCAL_PORT:HOST:PORT ...

On a container that cannot create a network device, tailscaled runs in
userspace and reaches the tailnet only through its HTTP proxy (PROXY, such as
http://localhost:1055). libp2p, which Petals connects with, has no proxy
support. So each machine announces a loopback address on a port of its own,
and on every other machine this listens on that port and opens each connection
through the proxy to the machine's tailnet address. Bytes pass unchanged; it is
the transport exo gets from the same tailnet, and nothing in Petals changes.
"""
import asyncio
import sys
from urllib.parse import urlparse


async def pipe(r, w):
    try:
        while data := await r.read(1 << 16):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


def handler(proxy, host, port):
    async def handle(cr, cw):
        try:
            pr, pw = await asyncio.open_connection(proxy.hostname, proxy.port)
            pw.write(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
            await pw.drain()
            head = await pr.readuntil(b"\r\n\r\n")
            if b" 200" not in head.split(b"\r\n", 1)[0]:
                raise ConnectionError(head.split(b"\r\n", 1)[0].decode(errors="replace"))
        except Exception as e:
            print(f"{host}:{port}: {e}", file=sys.stderr, flush=True)
            cw.close()
            return
        await asyncio.gather(pipe(cr, pw), pipe(pr, cw))
    return handle


async def main():
    proxy = urlparse(sys.argv[1])
    servers = []
    for spec in sys.argv[2:]:
        lport, host, port = spec.split(":")
        servers.append(await asyncio.start_server(handler(proxy, host, int(port)), "127.0.0.1", int(lport)))
        print(f"127.0.0.1:{lport} -> {host}:{port} via {sys.argv[1]}", flush=True)
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
