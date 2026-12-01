"""Credenciales verificadas en servidor, sesiones revocables y CSRF."""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from getpass import getpass
from pathlib import Path

COOKIE = "ecu911_sesion"
TTL = 8 * 3600
LIMITE = 5
VENTANA = 15 * 60


@contextmanager
def conectar(path):
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


class Accesos:
    def __init__(self, path):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.dummy_salt = secrets.token_bytes(16)
        self.dummy_hash = secrets.token_bytes(64)
        with conectar(path) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS usuarios (nombre TEXT PRIMARY KEY, sal BLOB, clave BLOB, rol TEXT);
                CREATE TABLE IF NOT EXISTS sesiones (token TEXT PRIMARY KEY, nombre TEXT, vence REAL);
                CREATE TABLE IF NOT EXISTS intentos (clave TEXT PRIMARY KEY, cuenta INTEGER, vence REAL);
            """)

    def alta(self, nombre, clave, rol):
        if not re.fullmatch(r"[a-z0-9._-]{3,64}", nombre) or len(clave) < 14 or len(clave) > 256:
            raise ValueError("Usuario de 3 a 64 caracteres ASCII y contraseña de 14 a 256 caracteres")
        if rol not in {"lector", "operador"}:
            raise ValueError("Rol inválido")
        salt = secrets.token_bytes(16)
        with conectar(self.path) as db:
            db.execute("INSERT INTO usuarios VALUES (?, ?, ?, ?) ON CONFLICT(nombre) DO UPDATE "
                       "SET sal=excluded.sal, clave=excluded.clave, rol=excluded.rol",
                       (nombre, salt, password_hash(clave, salt), rol))
            db.execute("DELETE FROM sesiones WHERE nombre=?", (nombre,))

    def entrar(self, usuario, clave, ip):
        ahora = time.time()
        buckets = [f"ip:{digest(ip)}", f"usuario:{digest(usuario)}"]
        with conectar(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM intentos WHERE vence<=?", (ahora,))
            db.execute("DELETE FROM sesiones WHERE vence<=?", (ahora,))
            for key in buckets:
                intento = db.execute("SELECT cuenta FROM intentos WHERE clave=?", (key,)).fetchone()
                if intento is not None and intento["cuenta"] >= LIMITE:
                    return None, 429
            for key in buckets:
                db.execute("INSERT INTO intentos VALUES (?, 1, ?) ON CONFLICT(clave) DO UPDATE "
                           "SET cuenta=cuenta+1", (key, ahora + VENTANA))
            row = db.execute("SELECT * FROM usuarios WHERE nombre=?", (usuario,)).fetchone()
        salt, esperado = (row["sal"], row["clave"]) if row else (self.dummy_salt, self.dummy_hash)
        coincide = hmac.compare_digest(password_hash(clave, salt), esperado)
        if row is None or not coincide:
            return None, 401
        token = secrets.token_urlsafe(32)
        with conectar(self.path) as db:
            rev = db.execute("SELECT clave FROM usuarios WHERE nombre=?", (usuario,)).fetchone()
            if rev is None or not hmac.compare_digest(rev["clave"], esperado):
                return None, 401
            db.execute("DELETE FROM intentos WHERE clave IN (?, ?)", buckets)
            db.execute("INSERT INTO sesiones VALUES (?, ?, ?)", (digest(token), usuario, ahora + TTL))
        return token, 200

    def sesion(self, token):
        if not token or len(token) > 64:
            return None
        with conectar(self.path) as db:
            row = db.execute("SELECT u.nombre,u.rol FROM sesiones s JOIN usuarios u ON u.nombre=s.nombre "
                             "WHERE s.token=? AND s.vence>?", (digest(token), time.time())).fetchone()
        return dict(row) if row else None

    def salir(self, token):
        if token and len(token) <= 64:
            with conectar(self.path) as db:
                db.execute("DELETE FROM sesiones WHERE token=?", (digest(token),))

    @staticmethod
    def csrf(token):
        return hmac.new(token.encode(), b"ecu911-csrf-v1", hashlib.sha256).hexdigest()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("usuario")
    parser.add_argument("--rol", choices=["lector", "operador"], default="lector")
    args = parser.parse_args()
    key = getpass("Contraseña: ")
    if key != getpass("Repetir contraseña: "):
        parser.error("Las contraseñas no coinciden")
    Accesos(os.getenv("AUTH_DB", "runtime/accesos.sqlite")).alta(args.usuario, key, args.rol)
    print("Cuenta guardada y sesiones anteriores revocadas.")


if __name__ == "__main__":
    main()
