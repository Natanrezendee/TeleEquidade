# TeleEquidade

**Fine-tuning do Llama 3.1 8B para classificação de prioridade na regulação assistencial (SISREG) + protótipo funcional (MVP)**

Este repositório reúne o código, os dados sintéticos e a metodologia do ajuste fino do modelo Meta-Llama-3.1-8B-Instruct com QLoRA (4-bit) e a biblioteca Unsloth. Reúne também o MVP do TeleEquidade, que conecta o modelo a um canal de entrada para o paciente e a um painel para o profissional regulador.

---

## 📌 Descrição do projeto

O TeleEquidade é uma proposta de sistema de telemonitoramento para apoiar a regulação do acesso a consultas especializadas no SUS. O paciente informa seus dados por um canal de conversa (WhatsApp/web). Um modelo de linguagem ajustado estima a prioridade clínica do caso: **ALTA**, **MÉDIA** ou **BAIXA**. A fila é então reorganizada combinando a gravidade com indicadores de vulnerabilidade social, em vez de seguir apenas a ordem de chegada.

O objetivo do estudo é validar a **viabilidade técnica de modelos de linguagem abertos de pequeno porte** (*Small Language Models*) na classificação automática de prioridade assistencial.

![Fluxograma do TeleEquidade](docs/fluxograma_teleequidade.png)

---

## 📁 Estrutura do repositório

```
TeleEquidade/
├── data/                  # Dados sintéticos (JSON e CSV)
│                          #   treino: 15 e 45 casos
│                          #   teste às cegas: Conjunto 1 e Teste Adversarial
├── FineTuning.py          # Notebook Python/Colab dos experimentos EXP-001, EXP-002 e EXP-003
├── mvp/                   # Protótipo funcional (chat do paciente + modelo + painel)
│   ├── app.py             #   servidor (FastAPI + SQLite) e regra de ordenação da fila
│   ├── classifier.py      #   carrega o modelo ajustado e faz a inferência
│   ├── static/            #   telas: chat do paciente e painel do regulador
│   ├── seed.py            #   casos de exemplo para popular a fila
│   └── TeleEquidade_MVP_Colab.ipynb   # executa o MVP no Colab com GPU
└── docs/                  # Figuras
```

---

## 🧠 Modelo

| Item | Configuração |
|---|---|
| Modelo base | Meta-Llama-3.1-8B-Instruct (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`) |
| Ajuste fino | QLoRA 4-bit via Unsloth: r = 16, α = 16, todas as projeções lineares |
| Parâmetros treináveis | 41,94 milhões (0,52% do modelo) |
| Hardware | GPU NVIDIA T4 (Google Colab) |
| Formato de entrada | Chat template nativo do Llama 3.1, com *system prompt* de "médico auditor do SISREG" |
| Formato de saída | JSON: `{"prioridade": "ALTA" \| "MÉDIA" \| "BAIXA", "motivo": "..."}` |

### Experimentos

| Experimento | Treino | Avaliação | Acurácia |
|---|---|---|---|
| EXP-001 | 15 casos, 45 passos | Conjunto 1 (9 casos) | 66,7% (6/9) |
| EXP-002 | 45 casos, 90 passos (continuação dos adaptadores do EXP-001) | Conjunto 1 (reavaliação) | 100% (9/9) |
| EXP-003 | sem novo treino | Teste adversarial (9 casos inéditos) | 100% (9/9) |

Com 9 casos por teste, os intervalos de confiança são amplos (9/9: IC95% 66,4–100%). Os resultados são preliminares e foram obtidos exclusivamente com dados sintéticos.

---

## 💻 MVP: protótipo funcional

```
Paciente (chat) ──► Modelo ajustado ──► Escore de ordenação ──► Painel do regulador ──► Decisão humana
```

- **Canal de entrada:** um chat no estilo WhatsApp coleta idade, especialidade, sumário do encaminhamento, relato de sintomas e 3 indicadores de vulnerabilidade (residência em comunidade/área de conflito, baixa renda e dificuldade de deslocamento).
- **Modelo:** recebe **apenas os dados clínicos** e devolve a prioridade e o motivo. Os dados sociais não são enviados à IA.
- **Painel:** mostra a fila ordenada, a justificativa da IA e os indicadores sociais. O regulador pode **ajustar a prioridade** e **agendar**.

### Escore de ordenação da fila

O escore é uma regra da aplicação, calculada **fora do modelo**:

```
Escore = peso clínico (ALTA 100 · MÉDIA 50 · BAIXA 10)
       + 10 × nº de indicadores de vulnerabilidade (0 a 3)
       + 1 × dia na fila (máx. 9)
```

A vulnerabilidade e o tempo de espera **só desempatam casos da mesma faixa clínica**: o maior escore possível de uma MÉDIA é 89, menor que o de qualquer ALTA (100). Respostas do modelo fora do formato esperado entram como **REVISAR**, para revisão manual. Os pesos são uma proposta heurística dos autores e ainda não foram validados.

### Como executar

**Com o modelo ajustado (Colab + GPU T4):** abra `mvp/TeleEquidade_MVP_Colab.ipynb` no Google Colab e execute as células em ordem. O notebook carrega os adaptadores LoRA salvos no Google Drive (`sisreg_llama31_lora`) e gera os links do chat e do painel.

**Sem GPU (apenas para testar as telas):**
```bash
cd mvp
pip install -r requirements.txt
uvicorn app:app --port 8000
```
- Paciente: http://localhost:8000
- Painel: http://localhost:8000/painel

Neste modo, a classificação usa regras simples por palavra-chave, e **não o modelo**. O painel indica qual modo está ativo.

---

## ⚠️ Aviso

Trabalho acadêmico, sem uso clínico. Os dados de treino e de teste são **sintéticos**, e nenhum dado de paciente real foi utilizado. O sistema é uma **ferramenta de apoio à decisão**: a prioridade final e o agendamento cabem sempre ao profissional regulador.

---

## 📖 Como citar

Use o botão **"Cite this repository"** do GitHub, gerado a partir do arquivo `CITATION.cff`.

## 👥 Autores

- Isaac Emanuel Pires de Almeida
- Natan Rezende Kiffer Magalhães
