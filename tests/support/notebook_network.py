"""Run as the first cell of each test kernel. Keep Python sockets on loopback."""

import sys
from ipaddress import ip_address


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def check_socket(event: str, args: tuple) -> None:
    # connect and connect_ex share an audit event. Check names before DNS as well.
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        address = args[1]
        if not isinstance(address, tuple):  # Unix domain sockets
            return
        host = address[0]
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        host = args[0]
        if host is None:
            return
    else:
        return
    if not is_loopback(host):
        raise PermissionError(f"Notebook connections must use loopback, got {host!r}")


if __name__ == "__main__":
    sys.addaudithook(check_socket)
