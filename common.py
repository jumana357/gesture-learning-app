import socket, json

HOST = "localhost"
PORT = 65434          


def send(msg, quiet=False):
    """Send one message (a dict) to the server. Never crashes the caller."""
    try:
        with socket.socket() as s:
            s.settimeout(2)
            s.connect((HOST, PORT))
            s.sendall((json.dumps(msg) + "\n").encode())
        return True
    except OSError:
        if not quiet:
            print("(server not running - message not sent)")
        return False