# rag-eval-harness

Mede a qualidade de um RAG com recall@k, MRR, fidelidade e acerto sobre perguntas-ouro, e compara estratégias de chunking no mesmo corpus.

Projeto de estudo pessoal, com dados sintéticos.

## Problema

Mudar o tamanho do trecho, a sobreposição ou o jeito de cortar o documento muda o que o RAG responde. Sem um conjunto de perguntas com resposta conhecida, essa escolha vira palpite. Aqui cada estratégia de chunking passa pelas mesmas perguntas, e o harness separa duas perguntas diferentes: a busca trouxe o trecho certo? A resposta ficou presa ao que foi recuperado?

O corpus é o regulamento de uma rede fictícia de hortas comunitárias, em `data/corpus/` (6 documentos). As 26 perguntas-ouro ficam em `data/golden.jsonl`. Cada uma traz a frase do corpus que a responde (`evidence`) e os fatos que a resposta precisa conter (`facts`).

## Arquitetura

```mermaid
flowchart LR
    C["data/corpus/*.md"] --> S["Estratégias de chunking"]
    S --> I["Índice TF-IDF por estratégia"]
    G["data/golden.jsonl"] --> I
    I --> R["Top-k trechos"]
    R --> M1["Recall@k e MRR"]
    R --> GEN["Gerador simulado ou LLM compatível com OpenAI"]
    GEN --> M2["Fidelidade e acerto"]
    M1 --> O["out/report.md e out/results.csv"]
    M2 --> O
```

O código fica em `rageval/`: `chunking.py` (estratégias), `index.py` (TF-IDF com cosseno), `metrics.py`, `generators.py`, `runner.py` e `report.py`.

## Como rodar

Python 3.12, sem chave e sem rede.

```bash
python -m venv .venv
source .venv/Scripts/activate   # Linux: source .venv/bin/activate; PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m rageval run --config config.toml
```

Resultado desta execução offline (gerador simulado, `context_k = 3`):

| Estratégia | Trechos | Tamanho médio (car.) | Recall@1 | Recall@3 | Recall@5 | MRR | Fidelidade | Acerto |
|---|---|---|---|---|---|---|---|---|
| `fixo-120` | 60 | 110 | 0,500 | 0,769 | 0,808 | 0,638 | 0,692 | 0,308 |
| `fixo-300-sobreposicao-60` | 30 | 271 | 0,923 | 0,962 | 0,962 | 0,936 | 0,808 | 0,577 |
| `fixo-1000` | 12 | 553 | 0,885 | 0,962 | 1,000 | 0,931 | 0,769 | 0,538 |
| `frases-2` | 84 | 148 | 0,846 | 0,923 | 0,923 | 0,885 | 0,808 | 0,577 |
| `secoes` | 30 | 239 | 0,923 | 1,000 | 1,000 | 0,962 | 0,808 | 0,577 |

Leitura: cortes de 120 caracteres partem a frase da resposta ao meio, e o recall@1 cai para metade. Cortar pelas seções do markdown dá o melhor MRR e acha todas as respostas no top-3. O corte de 1000 caracteres chega a recall@5 de 1,000, mas cada trecho junta assuntos diferentes, e a fidelidade cai porque o gerador tem mais frases parecidas para escolher. A pergunta q25 ("Em que dias são os mutirões?") falha em várias estratégias porque "mutirões" aparece em vários documentos.

Saídas em `out/`: `report.md` com a tabela e as perguntas que ficaram sem trecho relevante, e `results.csv` com uma linha por estratégia e pergunta (posição do primeiro trecho relevante, trechos usados, resposta e notas).

## Configuração

Tudo fica em `config.toml`:

- `[run]`: corpus, perguntas, valores de k, quantos trechos vão como contexto e os três limiares (`min_coverage`, `min_support`, `min_grounding`).
- `[[strategies]]`: uma entrada por variante. `kind` é `fixed` (`size`, `overlap`), `sentences` (`window`, `stride`) ou `sections` (`max_chars`).

LLM real, opcional: copie `.env.example` para `.env` ou exporte as variáveis, e rode com `--generator llm`.

| Variável | Uso |
|---|---|
| `LLM_BASE_URL` | Endpoint de uma API compatível com OpenAI. |
| `LLM_API_KEY` | Chave do endpoint, se ele exigir. |
| `LLM_MODEL` | Nome do modelo no provedor. |

## Decisões

- **Relevância pela evidência, não pelo id do trecho.** Cada estratégia corta o texto de um jeito, então "trecho 3 do arquivo 2" não serve de gabarito. Um trecho conta como relevante se contém 60% dos termos da frase-evidência. Assim o mesmo gabarito vale para qualquer chunking.
- **Recuperação e geração medidas em separado.** Recall@k e MRR dizem se a busca achou. Fidelidade diz se a resposta se apoia no contexto recuperado, e acerto diz se ela traz os fatos esperados. Uma resposta pode ser fiel e errada (o contexto veio errado) ou certa e infiel (o modelo sabia por fora).
- **Fidelidade por cobertura de termos.** Cada frase da resposta é apoiada se 60% dos seus termos estão no contexto. É barato, determinístico e explica a nota. Não pega paráfrase nem contradição sutil.
- **Gerador simulado que alucina.** Ele copia a frase do contexto que mais cobre a pergunta. Se nenhuma cobre ao menos 34% dos termos, responde "de memória" com uma frase pronta que não está no corpus. Isso imita o modelo que inventa quando a busca falha, e faz a fidelidade cair junto com a recuperação, sem chave e sem rede.
- **TF-IDF igual para todas as estratégias.** O objetivo é isolar o efeito do chunking. Trocar o recuperador é outro experimento.
- **Biblioteca padrão.** `tomllib`, `urllib`, `csv` e `statistics` bastam. O cliente do LLM usa `urllib` para não exigir dependência.

## Testes

```bash
pytest
```

São 21 testes, todos offline: tokenização, as três estratégias de chunking, recall@k e MRR com valores conhecidos, relevância por cobertura, fidelidade, acerto, ranking estável do TF-IDF, o gerador simulado, o cliente do LLM com um transporte falso e o fluxo ponta a ponta (saída idêntica em duas execuções, toda evidência presente no corpus, `secoes` com todas as respostas no top-3). O `tests/conftest.py` bloqueia a rede e apaga as variáveis `LLM_*` durante os testes.

A CI (`.github/workflows/ci.yml`) roda os testes, executa a avaliação offline, publica o relatório como artefato e faz varredura de segredos com gitleaks.

## Limitações e próximos passos

- 26 perguntas escritas junto com o corpus. Elas usam o vocabulário do texto, o que favorece busca por termos.
- Fidelidade por termos não entende sinônimo. Com LLM real, vale somar um juiz por LLM e revisar uma amostra à mão.
- Sem intervalo de confiança: com 26 perguntas, diferenças de uma pergunta (0,038) são ruído.
- Próximos passos: gerar perguntas com LLM a partir do corpus e filtrar à mão, bootstrap pareado entre estratégias, embeddings reais e busca híbrida.

## Licença

MIT. Veja [LICENSE](LICENSE).
