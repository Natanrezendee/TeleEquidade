# TeleEquidade — MVP

Sistema de telemonitoramento e estratificação de risco para a regulação do acesso a consultas especializadas (SISREG/RJ).

```
┌──────────────────────┐   POST /api/triagem   ┌─────────────────────────────┐   SQLite   ┌──────────────────────┐
│  Canal de entrada    │ ────────────────────▶ │  IA (classifier.py)         │ ─────────▶ │  Painel do regulador │
│  chat estilo WhatsApp│                       │  Llama 3.1 8B + QLoRA       │            │  fila ordenada       │
│  (static/index.html) │ ◀──── protocolo ───── │  → {"prioridade": "ALTA"}   │            │  (static/painel.html)│
└──────────────────────┘                       └─────────────────────────────┘            └──────────────────────┘
```

1. **Paciente** conversa com o assistente: nome, idade, bairro, especialidade, sumário do encaminhamento, relato dos sintomas e 3 perguntas de vulnerabilidade (comunidade/área de conflito, baixa renda, dificuldade de deslocamento).
2. **Modelo fine-tunado** lê o caso clínico e devolve `{"prioridade": "ALTA" | "MÉDIA" | "BAIXA"}`.
3. **Painel** mostra a fila ordenada por score e atualiza sozinho a cada 3 s. O regulador pode **ajustar a prioridade** da IA (fica registrado "IA: X → ajustado") e **agendar**.

## Regra da fila

```
score = peso clínico (ALTA 100 · MÉDIA 50 · BAIXA 10)
      + 10 por fator de vulnerabilidade (0 a 30)
      + 1 por dia na fila (máx. 9)
```
A vulnerabilidade **desempata dentro da mesma faixa clínica**, mas nunca passa um caso MÉDIA à frente de um ALTA (máx. MÉDIA = 89 < 100). Se a saída do modelo não puder ser lida, o caso entra como **REVISAR** (peso 100) para revisão manual. Os pesos ficam no topo de `app.py`.

## Rodar

### No Colab com o modelo de verdade (GPU T4)
Abra `TeleEquidade_MVP_Colab.ipynb` e siga as células. Usa o adapter salvo pelo `FineTuning.py` em `MyDrive/sisreg_llama31_lora`.

### Local, sem GPU (só para testar as telas)
```bash
pip install -r requirements.txt
uvicorn app:app --port 8000        # MODEL_MODE=mock é o padrão
python seed.py                      # opcional: casos de exemplo
```
- Paciente: http://localhost:8000/
- Painel: http://localhost:8000/painel

O modo `mock` usa regras simples por palavra-chave e **não é o modelo**; o painel mostra qual modo está ativo.

## Prompt sincronizado com o treino
`classifier.py` usa o mesmo system prompt e o mesmo chat template nativo do Llama 3.1 do `FineTuning.py`. O caso chega ao modelo no formato dos dados de treino (`"Paciente 58 anos, <sumário>. Paciente relata: <relato>. Encaminhado para <especialidade>."`), e o painel mostra a `prioridade` e o `motivo` devolvidos.

| Variável | Padrão | Uso |
|---|---|---|
| `MODEL_MODE` | `mock` | `llm` carrega o modelo fine-tunado |
| `MODEL_PATH` | `/content/drive/MyDrive/sisreg_llama31_lora` | pasta do adapter ou repositório do HF |
| `PROMPT_STYLE` | `chat` | `chat` (chat template do Llama 3.1) ou `alpaca` |
| `DB_PATH` | `teleequidade.db` | arquivo SQLite |

## API
| Método | Rota | Descrição |
|---|---|---|
| POST | `/api/triagem` | recebe o caso, classifica e grava; devolve o protocolo |
| GET | `/api/casos?status=AGUARDANDO` | fila ordenada por score |
| PATCH | `/api/casos/{id}` | `{"prioridade": "ALTA"}` e/ou `{"status": "AGENDADO"}` |
| GET | `/api/info` | modo/modelo ativo |

Documentação interativa: `/docs`.

## Próximo passo: WhatsApp de verdade
O chat web simula o canal do WhatsApp. Para ligar no WhatsApp real (Twilio Sandbox ou Meta Cloud API), basta um webhook que guarde o estado da conversa por número de telefone e, ao final, chame a mesma função de `/api/triagem`.

## Aviso
Ferramenta de **apoio à decisão** em ambiente de pesquisa, treinada com dados sintéticos. A prioridade final é sempre definida pelo profissional regulador.

## Autores
- Isaac Emanuel Pires de Almeida
- Natan Rezende Kiffer Magalhães
