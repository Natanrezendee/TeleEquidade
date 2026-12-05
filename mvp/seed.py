"""Envia alguns casos de exemplo para o servidor (para o painel não começar vazio).
Uso:  python seed.py            (servidor em http://localhost:8000)
      python seed.py http://outro-endereco:8000
"""
import json
import sys
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")

CASOS = [
    dict(nome="Francisca Oliveira", idade=71, bairro="Santa Cruz, Rio de Janeiro", especialidade="Oftalmologia",
         sumario="Perda visual súbita em olho direito há 5 dias, indolor. Fundo de olho não realizado na UBS. Encaminho com urgência.",
         relato="Estou enxergando tudo embaçado de um lado.", vuln_comunidade=False, vuln_renda=True, vuln_deslocamento=True),
    dict(nome="Roberto Santos", idade=45, bairro="Copacabana, Rio de Janeiro", especialidade="Gastroenterologia",
         sumario="Dispepsia funcional há 2 anos, sem sinais de alarme. Endoscopia prévia normal. Avaliação eletiva.",
         relato="Sinto azia depois de comer, mas melhora com remédio.", vuln_comunidade=False, vuln_renda=False, vuln_deslocamento=False),
    dict(nome="Luciana Ferreira", idade=52, bairro="Jacarezinho, Rio de Janeiro", especialidade="Endocrinologia",
         sumario="Diabetes tipo 2 descompensado (HbA1c 10,2%) apesar de metformina e glibenclamida. Solicito ajuste terapêutico.",
         relato="Muita sede e cansaço, a glicose não baixa.", vuln_comunidade=True, vuln_renda=True, vuln_deslocamento=False),
    dict(nome="Pedro Henrique Lima", idade=29, bairro="Botafogo, Rio de Janeiro", especialidade="Ortopedia",
         sumario="Lombalgia mecânica há 6 meses, sem irradiação e sem déficit neurológico. Fisioterapia com melhora parcial.",
         relato="Dói no fim do dia, mas trabalho normal.", vuln_comunidade=False, vuln_renda=False, vuln_deslocamento=False),
    dict(nome="Antônio Marcos Souza", idade=67, bairro="Cidade de Deus, Rio de Janeiro", especialidade="Urologia",
         sumario="PSA 18 ng/mL com toque retal endurecido. Suspeita de neoplasia de próstata. Solicito avaliação para biópsia.",
         relato="Tenho acordado várias vezes à noite para urinar.", vuln_comunidade=True, vuln_renda=True, vuln_deslocamento=True),
    dict(nome="Juliana Costa", idade=38, bairro="Méier, Rio de Janeiro", especialidade="Neurologia",
         sumario="Cefaleia tensional crônica, exame neurológico normal, sem sinais de alarme. Refratária a analgésicos comuns.",
         relato="A dor de cabeça vem quase todo dia no fim da tarde.", vuln_comunidade=False, vuln_renda=True, vuln_deslocamento=False),
]

for caso in CASOS:
    req = urllib.request.Request(f"{BASE}/api/triagem", data=json.dumps(caso).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        print(caso["nome"], "->", json.loads(r.read())["protocolo"])
