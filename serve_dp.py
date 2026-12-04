"""Serve a bundled LeRobot policy (DP or a project policy); localhost only."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import numpy as np
from policy_runtime import LeRobotPolicyRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    runner = LeRobotPolicyRunner(args.checkpoint, args.device)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 2_000_000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if self.path == "/metadata":
                    result = {"checkpoint": str(Path(args.checkpoint).resolve()), "image_key": runner.image_key}
                elif self.path == "/reset":
                    if payload.get("seed") is not None:
                        runner.set_episode_seed(int(payload["seed"]))
                    runner.reset()
                    result = {"ok": True}
                elif self.path == "/act":
                    image = np.frombuffer(base64.b64decode(payload["image"], validate=True), np.uint8)
                    image = image.reshape(runner.image_shape).copy()
                    state = np.asarray(payload["state"], dtype=np.float32)
                    values = runner.action({"observation.state": state,
                                            runner.image_key: image,
                                            "task": payload.get("task", "")})
                    result = {"action": values.tolist()}
                else:
                    raise ValueError("Unknown endpoint")
                status = 200
            except Exception as exc:
                status, result = 400, {"error": str(exc)}
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"Policy server at http://127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
