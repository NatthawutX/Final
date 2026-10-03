"""
Accounts for the operator console.

Three roles, ordered: a viewer can only watch, an operator can also take
control of junctions and start or stop runs, an admin can also manage accounts
and kill controller processes.

Accounts live in console/users.json, which is gitignored: it holds password
hashes, and the people using a local demo copy are not something to commit.
On the first start there is no file, so one admin account is created with the
password "admin" and flagged must_change; the console shows a banner until it
is changed.
"""
import json
import os
import threading

from werkzeug.security import check_password_hash, generate_password_hash

HERE = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(HERE, "users.json")
SECRET_FILE = os.path.join(HERE, "secret.key")

ROLES = ("viewer", "operator", "admin")
ROLE_TH = {"viewer": "ผู้ดู", "operator": "ผู้สั่งการ", "admin": "ผู้ดูแลระบบ"}


def role_at_least(role, needed):
    return ROLES.index(role) >= ROLES.index(needed)


def secret_key():
    """Flask session key, generated once and kept beside the accounts file."""
    if not os.path.exists(SECRET_FILE):
        with open(SECRET_FILE, "wb") as f:
            f.write(os.urandom(32))
    with open(SECRET_FILE, "rb") as f:
        return f.read()


class Users:
    def __init__(self, path=USERS_FILE):
        self.path = path
        self.lock = threading.Lock()
        if not os.path.exists(path):
            self._data = {"admin": {"hash": generate_password_hash("admin"),
                                    "role": "admin", "name": "ผู้ดูแลระบบ",
                                    "must_change": True}}
            self._save()
        else:
            with open(path, encoding="utf-8") as f:
                self._data = json.load(f)

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def check(self, username, password):
        with self.lock:
            u = self._data.get(username)
            return bool(u) and check_password_hash(u["hash"], password)

    def get(self, username):
        with self.lock:
            u = self._data.get(username)
            return dict(u, username=username) if u else None

    def all(self):
        with self.lock:
            return [{"username": k, "name": v.get("name", k), "role": v["role"],
                     "must_change": v.get("must_change", False)}
                    for k, v in sorted(self._data.items())]

    def add(self, username, password, role, name=""):
        username = username.strip()
        if not username or not username.replace("_", "").replace(".", "").isalnum():
            raise ValueError("ชื่อผู้ใช้ใช้ได้เฉพาะตัวอักษรอังกฤษ ตัวเลข _ และ .")
        if role not in ROLES:
            raise ValueError("บทบาทไม่ถูกต้อง")
        if len(password) < 4:
            raise ValueError("รหัสผ่านต้องยาวอย่างน้อย 4 ตัวอักษร")
        with self.lock:
            if username in self._data:
                raise ValueError("มีชื่อผู้ใช้นี้แล้ว")
            self._data[username] = {"hash": generate_password_hash(password), "role": role,
                                    "name": name.strip() or username, "must_change": False}
            self._save()

    def set_role(self, username, role):
        if role not in ROLES:
            raise ValueError("บทบาทไม่ถูกต้อง")
        with self.lock:
            if username not in self._data:
                raise ValueError("ไม่พบผู้ใช้")
            if self._data[username]["role"] == "admin" and role != "admin" and self._admins() == 1:
                raise ValueError("ต้องมีผู้ดูแลระบบอย่างน้อย 1 คน")
            self._data[username]["role"] = role
            self._save()

    def set_password(self, username, password):
        if len(password) < 4:
            raise ValueError("รหัสผ่านต้องยาวอย่างน้อย 4 ตัวอักษร")
        with self.lock:
            if username not in self._data:
                raise ValueError("ไม่พบผู้ใช้")
            self._data[username]["hash"] = generate_password_hash(password)
            self._data[username]["must_change"] = False
            self._save()

    def delete(self, username):
        with self.lock:
            if username not in self._data:
                raise ValueError("ไม่พบผู้ใช้")
            if self._data[username]["role"] == "admin" and self._admins() == 1:
                raise ValueError("ต้องมีผู้ดูแลระบบอย่างน้อย 1 คน")
            del self._data[username]
            self._save()

    def _admins(self):
        return sum(1 for v in self._data.values() if v["role"] == "admin")
