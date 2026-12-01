"""Outbox durable para predicciones, métricas, alertas y cambios de modelo."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3


class Almacen:
    TABLAS = {"predicciones", "monitoreo", "alertas", "reentrenamientos", "http", "control"}

    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.conectar()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS eventos (
                  tipo TEXT NOT NULL, id TEXT NOT NULL, payload TEXT NOT NULL,
                  subido INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(tipo,id));
                CREATE INDEX IF NOT EXISTS pendientes ON eventos(tipo, subido);
            """)

    def conectar(self):
        return sqlite3.connect(self.ruta, timeout=10)

    def guardar(self, tipo, pares, actualizar=False):
        return self.transaccion([(tipo, pares, actualizar)])

    def transaccion(self, grupos):
        with closing(self.conectar()) as db, db:
            for tipo, pares, actualizar in grupos:
                if tipo not in self.TABLAS:
                    raise ValueError("Tipo de evento inválido")
                sufijo = ("DO UPDATE SET payload=excluded.payload, subido=0 WHERE payload<>excluded.payload"
                          if actualizar else "DO NOTHING")
                db.executemany("INSERT INTO eventos(tipo,id,payload) VALUES (?,?,?) ON CONFLICT(tipo,id) " + sufijo,
                               ((tipo, key, json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True))
                                for key, row in pares))

    def leer(self, tipo, limite=-1):
        with closing(self.conectar()) as db:
            filas = db.execute("SELECT payload FROM eventos WHERE tipo=? ORDER BY rowid DESC LIMIT ?", (tipo, limite))
            return [json.loads(x[0]) for x in reversed(list(filas))]

    def obtener(self, tipo, key):
        with closing(self.conectar()) as db:
            row = db.execute("SELECT payload FROM eventos WHERE tipo=? AND id=?", (tipo, key)).fetchone()
            return json.loads(row[0]) if row else None

    def pendientes(self, tipo, limite=1000):
        with closing(self.conectar()) as db:
            return db.execute("SELECT id,payload FROM eventos WHERE tipo=? AND subido=0 LIMIT ?",
                              (tipo, limite)).fetchall()

    def confirmar(self, tipo, filas):
        with closing(self.conectar()) as db, db:
            db.executemany("UPDATE eventos SET subido=1 WHERE tipo=? AND id=? AND payload=?",
                           ((tipo, key, payload) for key, payload in filas))
