"""Create an API client and print its one-time secret.

  python scripts/create_client.py --art artifacts --client app-user-42 --scopes search:read --user 42
  python scripts/create_client.py --art artifacts --client wms --scopes inventory:write
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quickrank.serving.auth import create_client  # noqa: E402
from quickrank.storage import db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--art", default="artifacts")
ap.add_argument("--client", required=True)
ap.add_argument("--scopes", required=True, help="space- or comma-separated")
ap.add_argument("--user", type=int, default=None)
ap.add_argument("--secret", default=None, help="omit to generate a random one")
a = ap.parse_args()
conn = db.connect(Path(a.art) / "quickrank.db")
secret = create_client(conn, a.client, a.scopes.replace(",", " ").split(), a.user, a.secret)
print(f"client_id={a.client}\nclient_secret={secret}")
