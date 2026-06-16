# Camera_TCC — Sistema de Vigilância com Reconhecimento Facial

Sistema de vigilância com reconhecimento facial para **ambientes de inovação**, desenvolvido como Trabalho de Conclusão de Curso (Engenharia de Computação, **UTFPR — Câmpus Medianeira**), no contexto do parque de ciência e tecnologia **CIENTECH Oeste**.

O sistema detecta faces em fluxos de câmeras IP (RTSP), gera *embeddings* de 128 dimensões (ResNet), compara por distância euclidiana, persiste eventos com campos sensíveis cifrados (AES-256-GCM) e expõe uma API REST (FastAPI) com interface web de operação.

## Principais recursos

- Captura RTSP de câmeras IP com reconexão automática e *buffer* de quadros
- Detecção de faces (HOG) e *embeddings* ResNet-128 via `face_recognition`/`dlib`
- Persistência em SQLite (SQLAlchemy 2.0) com tipo de campo transparentemente cifrado (AES-256-GCM)
- *Worker* assíncrono de reconhecimento com política de *throttling* (30 s para conhecidos, 10 s para desconhecidos)
- API REST em FastAPI + interface web (Jinja2) para pessoas, câmeras, eventos e *streaming*
- Suíte de **133 testes** (`pytest`), incluindo testes de adulteração de *ciphertext*

## Requisitos

- **Python 3.11+**
- Em **WSL2/Ubuntu**, o `dlib` exige ferramentas de compilação:
  ```bash
  sudo apt update && sudo apt install -y build-essential cmake python3-dev
  ```

## Instalação

```bash
git clone https://github.com/SEU-USUARIO/camera-tcc.git
cd camera-tcc
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> A instalação do `dlib` pode levar alguns minutos (compilação). Em caso de erro, confirme `cmake` e `build-essential`.

## Configuração

Copie o modelo de variáveis de ambiente e edite:

```bash
cp .env.example .env
```

Gere a chave de criptografia (AES-256 — 32 bytes em base64) e cole em `DB_ENCRYPTION_KEY`:

```bash
python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
```

| Variável | Descrição | Padrão |
|---|---|---|
| `DB_ENCRYPTION_KEY` | Chave AES-256-GCM (base64, 32 bytes) — **obrigatória** | — |
| `DATABASE_URL` | URL do banco (SQLAlchemy) | `sqlite:///./data/camera_tcc.db` |
| `CAMERA_INDEX` | Índice da webcam local | `0` |
| `CAMERA_URL` | URL RTSP de uma câmera IP (opcional) | — |
| `CAPTURE_WIDTH` / `CAPTURE_HEIGHT` | Resolução de captura | `1280` / `720` |
| `CAPTURE_OPEN_TIMEOUT` | *Timeout* de abertura (s) | `10.0` |
| `RECOGNITION_THRESHOLD` | Limiar de distância para *match* | `0.6` |
| `RECOGNITION_FRAME_SKIP` | Quadros pulados entre detecções | `2` |
| `RECOGNITION_DOWNSCALE` | Fator de redução do quadro | `0.5` |

## Uso

Os scripts da interface de linha de comando ficam em `scripts/` (use `--help` em cada um para ver as opções):

```bash
python scripts/enroll_face.py        # cadastra uma face no banco
python scripts/recognize_live.py     # reconhecimento ao vivo (janela)
python scripts/run_worker.py         # sobe o worker de reconhecimento
python scripts/run_api.py            # sobe a API REST (http://localhost:8000)
python scripts/manage_camera.py      # gerencia câmeras cadastradas
python scripts/benchmark_accuracy.py # benchmark de acurácia
python scripts/benchmark_performance.py
```

## Testes

```bash
pytest          # executa a suíte completa
pytest -v       # detalhado
```

## Estrutura do projeto

```
camera_tcc/
├── requirements.txt
├── .env.example
├── src/
│   ├── core/          configuração, logging e métricas
│   ├── capture/       cliente RTSP e buffer de quadros
│   ├── recognition/   detecção (HOG), embeddings, matcher, pipeline, store
│   ├── database/      modelos, repositórios, sessão, campo cifrado
│   ├── security/      criptografia AES-256-GCM
│   ├── workers/       worker de reconhecimento e gravador de eventos
│   ├── api/           API REST (FastAPI) e rotas
│   ├── web/           templates HTML e estáticos
│   └── benchmarks/    acurácia, desempenho e relatórios
├── scripts/           interface de linha de comando
└── tests/             suíte pytest (133 testes)
```

## Dados e segurança

- O **conjunto de dados biométrico** (imagens de faces) **não** está incluído no repositório, por razões de privacidade.
- O arquivo **`.env`** (que contém a chave de criptografia) **não** é versionado. Use o `.env.example` como modelo.

## Licença

Distribuído sob a licença MIT. Veja o arquivo [`LICENSE`](LICENSE).

## Autor e contexto acadêmico

**Alexssander Ariel Kuhn Liesenfeld** — Trabalho de Conclusão de Curso, Engenharia de Computação, UTFPR — Câmpus Medianeira.
Orientador: Prof. Dr. Fernando Schutz.
