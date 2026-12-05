"""
Camada de IA do TeleEquidade.

Dois modos (variável de ambiente MODEL_MODE):
  - "llm"  -> carrega o Llama 3.1 8B fine-tunado (QLoRA/Unsloth). Precisa de GPU (T4 do Colab serve).
  - "mock" -> classificador por palavras-chave, só para testar a interface sem GPU.

O prompt abaixo está sincronizado com o FineTuning.py (chat template nativo do Llama 3.1,
system prompt do "médico auditor do SISREG", saída JSON com "prioridade" e "motivo").
"""
import json
import os
import re
import threading
import time
import unicodedata

# ---------------------------------------------------------------------------
# PROMPT — sincronizado com o FineTuning.py
# ---------------------------------------------------------------------------
# Idêntico ao usado em formatar_para_llama_native() e avaliar_modelo_gold() no FineTuning.py
SYSTEM_PROMPT = (
    "Você é um médico auditor do SISREG. Analise o caso e responda estritamente em JSON "
    "com as chaves 'prioridade' e 'motivo'."
)

# Usado só se PROMPT_STYLE=alpaca (formato dos notebooks padrão do Unsloth)
ALPACA_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instrucao}

### Input:
{entrada}

### Response:
"""


def montar_entrada(caso: dict) -> str:
    """Transforma os dados do chat no mesmo formato dos casos de treino:
    "Paciente 68 anos, dor precordial há 2 dias e histórico de IAM." """
    sumario = caso.get("sumario", "").strip().rstrip(".")
    texto = f"Paciente {caso.get('idade', '?')} anos, {sumario[:1].lower() + sumario[1:]}."
    relato = (caso.get("relato") or "").strip().rstrip(".")
    if relato:
        texto += f" Paciente relata: {relato}."
    if caso.get("especialidade"):
        texto += f" Encaminhado para {caso['especialidade']}."
    return texto


# ---------------------------------------------------------------------------
# Leitura da saída do modelo
# ---------------------------------------------------------------------------
def _sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalizar_prioridade(valor: str) -> str | None:
    v = _sem_acento(str(valor)).strip().upper()
    return {"ALTA": "ALTA", "MEDIA": "MÉDIA", "BAIXA": "BAIXA"}.get(v)


def extrair_motivo(texto: str) -> str:
    """Pega a chave "motivo" do JSON gerado (justificativa da IA)."""
    m = re.search(r"\{.*?\}", texto, re.S)
    if m:
        try:
            return str(json.loads(m.group(0)).get("motivo", "")).strip()
        except (json.JSONDecodeError, AttributeError):
            pass
    m = re.search(r'"motivo"\s*:\s*"([^"]*)', texto)
    return m.group(1).strip() if m else ""


def extrair_prioridade(texto: str) -> str:
    """Lê {"prioridade": "..."} da saída; se não achar JSON, procura a palavra.
    Se nada servir, devolve INDEFINIDA (o caso vai para revisão manual)."""
    m = re.search(r"\{.*?\}", texto, re.S)
    if m:
        try:
            p = normalizar_prioridade(json.loads(m.group(0)).get("prioridade", ""))
            if p:
                return p
        except (json.JSONDecodeError, AttributeError):
            pass
    m = re.search(r"\b(ALTA|MEDIA|BAIXA)\b", _sem_acento(texto).upper())
    if m:
        return normalizar_prioridade(m.group(1))
    return "INDEFINIDA"


# ---------------------------------------------------------------------------
# Modo LLM (o modelo de vocês)
# ---------------------------------------------------------------------------
class LLMClassifier:
    def __init__(self, model_path: str, max_seq_length: int = 2048):
        import torch  # noqa: F401
        from unsloth import FastLanguageModel

        # model_path pode ser a pasta salva com model.save_pretrained("lora_model")
        # (o Unsloth lê o adapter_config.json e baixa o modelo base sozinho)
        # ou um repositório do Hugging Face (ex.: "usuario/teleequidade-llama31-8b").
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(self.model)
        self.estilo = os.getenv("PROMPT_STYLE", "chat").lower()
        self.lock = threading.Lock()  # uma inferência por vez na GPU
        self.modo = "llm"
        self.descricao = f"Llama 3.1 8B fine-tunado ({os.path.basename(model_path.rstrip('/'))})"

    def _prompt(self, caso: dict) -> str:
        entrada = montar_entrada(caso)
        if self.estilo == "alpaca":
            return ALPACA_TEMPLATE.format(instrucao=SYSTEM_PROMPT, entrada=entrada)
        mensagens = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": entrada},
        ]
        return self.tokenizer.apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)

    def classificar(self, caso: dict) -> dict:
        import torch

        prompt = self._prompt(caso)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        inicio = time.time()
        with self.lock, torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=128,  # mesmo valor do avaliar_modelo_gold (o "motivo" precisa caber)
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        texto = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return {
            "prioridade": extrair_prioridade(texto),
            "motivo": extrair_motivo(texto),
            "saida_bruta": texto,
            "tempo_ms": int((time.time() - inicio) * 1000),
        }


# ---------------------------------------------------------------------------
# Modo MOCK (sem GPU) — NÃO é o modelo; serve só para testar telas
# ---------------------------------------------------------------------------
_ALTA = [
    "neoplasia", "cancer", "tumor", "maligno", "metastase", "nodulo", "massa",
    "sangramento", "hemorragia", "perda de peso", "dor toracica", "angina", "sincope",
    "perda visual", "perda subita", "deficit", "convuls", "gestante", "dispneia",
    "rapida progressao", "biopsia", "piorou muito", "insuficiencia",
]
_MEDIA = [
    "descompensad", "piora", "piorando", "persistente", "refratari", "dor cronica",
    "arritmia", "palpitac", "diabetes", "hipertens", "limitacao", "nao consigo",
]


class MockClassifier:
    modo = "mock"
    descricao = "Modo demonstração (regras por palavra-chave, sem GPU)"

    def classificar(self, caso: dict) -> dict:
        texto = _sem_acento(f"{caso.get('sumario', '')} {caso.get('relato', '')}").lower()
        texto = re.sub(r"\b(sem|nega)\s+(\w+\s+){0,3}\w+", " ", texto)  # ignora negações: "sem déficit neurológico"
        if any(k in texto for k in _ALTA):
            p = "ALTA"
        elif any(k in texto for k in _MEDIA):
            p = "MÉDIA"
        else:
            p = "BAIXA"
        motivo = "Classificação de demonstração por palavras-chave (não é o modelo)."
        saida = json.dumps({"prioridade": p, "motivo": motivo}, ensure_ascii=False)
        return {"prioridade": p, "motivo": motivo, "saida_bruta": saida, "tempo_ms": 1}


def carregar_classificador():
    modo = os.getenv("MODEL_MODE", "mock").lower()
    if modo == "llm":
        return LLMClassifier(os.getenv("MODEL_PATH", "/content/drive/MyDrive/sisreg_llama31_lora"))
    return MockClassifier()
