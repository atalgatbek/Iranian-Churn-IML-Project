import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", 8501))
    except OSError:
        sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

url = f"http://127.0.0.1:{port}/"
print(f"Relay: {url}", flush=True)
with subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py",
     "--server.address", "127.0.0.1", "--server.port", str(port),
     "--server.headless", "true", "--browser.gatherUsageStats", "false"],
    cwd=Path(__file__).resolve().parent,
) as server:
    try:
        for _ in range(120):
            if server.poll() is not None:
                sys.exit(server.returncode or 1)
            try:
                with urllib.request.urlopen(url + "_stcore/health", timeout=1) as response:
                    if response.read() == b"ok":
                        print(f"Ready: {url}", flush=True)
                        if not os.environ.get("RELAY_NO_BROWSER"):
                            webbrowser.open(url)
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            print("Startup timed out. See the Streamlit output above.")
            sys.exit(1)
        sys.exit(server.wait())
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()
