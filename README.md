# LlamaIndex RAG Project

Pequeño servicio **RAG (Retrieval Augmented Generation)** construido con [FastAPI](https://fastapi.tiangolo.com/) y [LlamaIndex](https://www.llamaindex.ai/) para indexar PDFs y realizar consultas semánticas.

## 🚀 Características

- Endpoint `/subir_pdf` para cargar archivos PDF (o cualquier archivo de texto), dividirlos en _chunks_ y añadirlos a un **vector store** (Qdrant).
- Endpoint `/preguntar` que utiliza LlamaIndex y el modelo de embeddings `text-embedding-3-small` para responder preguntas sobre los documentos indexados.
- Carga de variables de entorno desde `.env` (a través de `python-dotenv`).
- Preparado para ejecutarse en local o dentro de un contenedor Docker.

## 📦 Requisitos previos

- Python 3.10+
- (Opcional) [Poetry](https://python-poetry.org/) u otra herramienta si prefieres administrar dependencias.
- Docker (solo si deseas empaquetar/ejecutar el contenedor).

## 🔧 Configuración rápida

1. Clona o copia este repositorio.
2. Crea un entorno virtual y actívalo.

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

> En Linux/Mac utiliza `source venv/bin/activate`.

3. Instala dependencias:

```powershell
pip install -r requirements.txt
```

4. Configura tus variables de entorno creando un archivo `.env` (no se versiona) en la raíz del proyecto:

```
OPENAI_API_KEY=tu_api_key_aqui
EMBEDDINGS_PROVIDER=OpenAI
EMBEDDING_MODEL=text-embedding-3-small
# Qdrant remoto (HTTP)
QDRANT_URL=http://172.18.20.108:6333
QDRANT_COLLECTION=rag_documents
```

Puedes usar `.env.example` como plantilla; renómbralo a `.env` y completa tus valores.

## ▶️ Ejecutar la API en local

```powershell
uvicorn app.main:app --reload
```

- Revisa la documentación interactiva en [http://localhost:8000/docs](http://localhost:8000/docs).
- Usa `/subir_pdf` para cargar un documento y `/preguntar` para lanzar consultas.

## 🧪 Tests

Se incluye un test mínimo con `pytest` (mockea embeddings y vector store para no depender de OpenAI/Qdrant reales):

```powershell
pytest
```

## 🐳 Docker

1. Construye la imagen:

```powershell
docker build -t llamaindex-app .
```

2. Ejecuta el contenedor:

```powershell
docker run -d -p 8000:8000 --name llamaindex-app llamaindex-app
```

3. Abre [http://localhost:8000/docs](http://localhost:8000/docs).

### Rocky Linux (producción)

- Instala Docker con `sudo yum install docker` y habilita el servicio (`sudo systemctl enable --now docker`).
- Asegura Qdrant (por ejemplo en `http://172.18.20.108:6333`) antes de levantar la API. Solo necesitas pasar la URL correcta vía variables de entorno.
- Copia el proyecto y repite los comandos de `build` y `run` anteriores.
- Ajusta las reglas de firewall para el puerto 8000 o el que expongas, y para el puerto de Qdrant si aplica.

## 🔌 Integración con Open WebUI (opcional)

Puedes extender la API con un endpoint compatible con `OpenAI /v1/chat/completions`. Pide ayuda cuando estés listo y te proporciono el snippet.

## 🗺️ Próximos pasos sugeridos

- Persistir el índice en un vector store externo (ej. Qdrant) para no reconstruirlo en memoria cada vez.
- Añadir autenticación si expondrás la API públicamente.
- Automatizar despliegues con GitHub Actions o similares.
