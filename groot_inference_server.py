"""GR00T N1.6 inference server — runs in Isaac-GR00T venv.

Loads the model once and serves action predictions over TCP.
Protocol: length-prefixed JSON messages (4-byte big-endian length + JSON payload).
Numpy arrays are base64-encoded.

Usage (from Isaac-GR00T venv):
    python groot_inference_server.py --checkpoint <path> --port 9999
"""
import argparse
import base64
import io
import json
import socket
import struct
import sys
import numpy as np


def arr_to_b64(arr):
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_arr(s):
    buf = io.BytesIO(base64.b64decode(s))
    return np.load(buf)


def send_msg(conn, obj):
    data = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(conn):
    raw_len = _recvall(conn, 4)
    if raw_len is None:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data = _recvall(conn, msg_len)
    if data is None:
        return None
    return json.loads(data.decode("utf-8"))


def _recvall(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=9999)
    args = parser.parse_args()

    print(f"Loading GR00T model from {args.checkpoint}...")
    sys.path.insert(0, "/home/ubuntu/Isaac-GR00T")

    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.data.embodiment_tags import EmbodimentTag

    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.OXE_GOOGLE,
        model_path=args.checkpoint,
        device="cuda:0",
    )
    print("Model loaded.")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)
    print(f"Listening on 127.0.0.1:{args.port}")

    while True:
        conn, addr = server.accept()
        print(f"Client connected: {addr}")
        try:
            while True:
                msg = recv_msg(conn)
                if msg is None:
                    break

                if msg["type"] == "get_action":
                    image = b64_to_arr(msg["image"])
                    state = {}
                    for k, v in msg["state"].items():
                        state[k] = b64_to_arr(v)
                    language = msg["language"]

                    observation = {
                        "video": {"image": image},
                        "state": state,
                        "language": language,
                    }

                    action_dict, info = policy.get_action(observation)
                    response = {"type": "action", "action": {}}
                    for k, v in action_dict.items():
                        response["action"][k] = arr_to_b64(v)
                    send_msg(conn, response)

                elif msg["type"] == "ping":
                    send_msg(conn, {"type": "pong"})

                elif msg["type"] == "shutdown":
                    send_msg(conn, {"type": "ok"})
                    conn.close()
                    server.close()
                    print("Shutdown requested.")
                    return
        except Exception as e:
            print(f"Error: {e}")
        finally:
            conn.close()
            print("Client disconnected.")


if __name__ == "__main__":
    main()
