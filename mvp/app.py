"""
TeleEquidade — MVP
Canal de entrada (chat do paciente) -> modelo de IA -> painel do regulador.

Rodar:  uvicorn app:app --host 0.0.0.0 --port 8000
  Paciente: http://localhost:8000/
  Painel:   http://localhost:8000/painel
"""
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from classifier import carregar_classificador

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("DB_PATH", os.path.join(BASE_DIR, "teleequidade.db"))

# ---------------------------------------------------------------------------
# Regra de ordenação da fila
#   score = peso clínico + vulnerabilidade + tempo de espera
# Os pesos garantem que a vulnerabilidade NUNCA passa um caso para outra faixa
# clínica: ela só desempata dentro da mesma prioridade (MÉDIA máx. 50+30+9=89 < ALTA 100).
# ---------------------------------------------------------------------------
PESO_CLINICO = {"ALTA": 100, "INDEFINIDA": 100, "MÉDIA": 50, "BAIXA": 10}
PESO_POR_ITEM_VULNERABILIDADE = 10  # 3 perguntas sim/não -> 0 a 30
PONTO_POR_DIA_NA_FILA, MAX_PONTOS_ESPERA = 1, 9

classificador = None


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def criar_tabelas():
    with db() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS casos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                protocolo TEXT,
                criado_em TEXT NOT NULL,
                atualizado_em TEXT,
                nome TEXT NOT NULL,
                idade INTEGER NOT NULL,
                bairro TEXT,
                especialidade TEXT NOT NULL,
                sumario TEXT NOT NULL,
                relato TEXT,
                vuln_comunidade INTEGER DEFAULT 0,
                vuln_renda INTEGER DEFAULT 0,
                vuln_deslocamento INTEGER DEFAULT 0,
                prioridade_ia TEXT NOT NULL,
                prioridade_final TEXT NOT NULL,
                motivo_ia TEXT,
                saida_modelo TEXT,
                tempo_inferencia_ms INTEGER,
                modo_modelo TEXT,
                revisado_por_humano INTEGER DEFAULT 0,
                status TEXT DEFAULT 'AGUARDANDO'
            )"""
        )


@asynccontextmanager
async def lifespan(_app):
    global classificador
    criar_tabelas()
    print("[TeleEquidade] carregando modelo...", flush=True)
    classificador = carregar_classificador()
    print(f"[TeleEquidade] pronto: {classificador.descricao}", flush=True)
    yield


app = FastAPI(title="TeleEquidade MVP", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class CasoEntrada(BaseModel):
    nome: str = Field(min_length=1, max_length=120)
    idade: int = Field(ge=0, le=120)
    bairro: str = Field(default="", max_length=120)
    especialidade: str = Field(min_length=1, max_length=80)
    sumario: str = Field(min_length=3, max_length=4000)
    relato: str = Field(default="", max_length=4000)
    vuln_comunidade: bool = False
    vuln_renda: bool = False
    vuln_deslocamento: bool = False


class CasoAtualizacao(BaseModel):
    prioridade: Optional[Literal["ALTA", "MÉDIA", "BAIXA"]] = None
    status: Optional[Literal["AGUARDANDO", "AGENDADO"]] = None


# ---------------------------------------------------------------------------
# Regras
# ---------------------------------------------------------------------------
def calcular_score(caso: dict) -> dict:
    vuln = caso["vuln_comunidade"] + caso["vuln_renda"] + caso["vuln_deslocamento"]
    dias = (datetime.now() - datetime.fromisoformat(caso["criado_em"])).days
    pontos_espera = min(dias * PONTO_POR_DIA_NA_FILA, MAX_PONTOS_ESPERA)
    caso["indice_vulnerabilidade"] = vuln
    caso["dias_na_fila"] = dias
    caso["score"] = PESO_CLINICO.get(caso["prioridade_final"], 100) + vuln * PESO_POR_ITEM_VULNERABILIDADE + pontos_espera
    return caso


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def pagina_paciente():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/painel", include_in_schema=False)
def pagina_painel():
    return FileResponse(os.path.join(BASE_DIR, "static", "painel.html"))


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/api/info")
def info():
    return {"modo": classificador.modo, "modelo": classificador.descricao}


@app.post("/api/triagem")
def triagem(caso: CasoEntrada):
    """Recebe o caso do canal de entrada, classifica com a IA e grava na fila."""
    dados = caso.model_dump()
    resultado = classificador.classificar(dados)
    agora = datetime.now().isoformat(timespec="seconds")
    with db() as con:
        cur = con.execute(
            """INSERT INTO casos (criado_em, atualizado_em, nome, idade, bairro, especialidade, sumario, relato,
                   vuln_comunidade, vuln_renda, vuln_deslocamento, prioridade_ia, prioridade_final,
                   motivo_ia, saida_modelo, tempo_inferencia_ms, modo_modelo)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                agora, agora, dados["nome"].strip(), dados["idade"], dados["bairro"].strip(),
                dados["especialidade"].strip(), dados["sumario"].strip(), dados["relato"].strip(),
                int(dados["vuln_comunidade"]), int(dados["vuln_renda"]), int(dados["vuln_deslocamento"]),
                resultado["prioridade"], resultado["prioridade"], resultado.get("motivo", ""),
                resultado["saida_bruta"],
                resultado["tempo_ms"], classificador.modo,
            ),
        )
        caso_id = cur.lastrowid
        protocolo = f"TEQ-{datetime.now():%Y%m%d}-{caso_id:04d}"
        con.execute("UPDATE casos SET protocolo=? WHERE id=?", (protocolo, caso_id))
    # Ao paciente devolvemos só o protocolo; a prioridade é visível apenas à regulação.
    return {"id": caso_id, "protocolo": protocolo}


@app.get("/api/casos")
def listar_casos(status: Optional[str] = None):
    with db() as con:
        if status:
            linhas = con.execute("SELECT * FROM casos WHERE status=?", (status.upper(),)).fetchall()
        else:
            linhas = con.execute("SELECT * FROM casos").fetchall()
    casos = [calcular_score(dict(l)) for l in linhas]
    casos.sort(key=lambda c: (-c["score"], c["criado_em"]))  # maior score primeiro; empate = quem chegou antes
    return casos


@app.patch("/api/casos/{caso_id}")
def atualizar_caso(caso_id: int, alt: CasoAtualizacao):
    """Decisão humana: o regulador pode corrigir a prioridade da IA e agendar."""
    campos, valores = [], []
    if alt.prioridade:
        campos += ["prioridade_final=?", "revisado_por_humano=1"]
        valores.append(alt.prioridade)
    if alt.status:
        campos.append("status=?")
        valores.append(alt.status)
    if not campos:
        raise HTTPException(400, "Nada para atualizar")
    campos.append("atualizado_em=?")
    valores += [datetime.now().isoformat(timespec="seconds"), caso_id]
    with db() as con:
        cur = con.execute(f"UPDATE casos SET {', '.join(campos)} WHERE id=?", valores)
        if cur.rowcount == 0:
            raise HTTPException(404, "Caso não encontrado")
    return {"ok": True}
