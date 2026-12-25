# Tuteur IA : RAG hybride

Un tuteur local qui répond aux questions en se basant sur vos documents de cours. Il suppose que les documents sont en français et répond toujours en français. Les modèles s'exécutent sur votre machine avec Ollama.

## Fonctionnalités

- Import de fichiers PDF, TXT, EPUB, DOCX et DOC
- Recherche hybride : Chroma sémantique (Dense Retrieval ) et Statistique (BM25)
- Une seconde passe du modèle vérifie chaque réponse et la corrige si des problèmes sont détectés
- Affichage des extraits utilisés et des numéros de page PDF avec chaque nouvelle réponse
- Plusieurs fils de discussion, Top-K réglable et filtre par source facultatif

## Fonctionnement

```mermaid
flowchart LR
    Q[Question] --> R[retrieve] --> G[generate] --> C[double_check] --> F[doc_finalizer] --> A[Réponse]
```

Les documents sont découpés en segments (chunks) de 1500 caractères avec un Chunk_overlap de 200. Si le modèle ne trouve aucun document pertinent, il a pour consigne de le signaler puis de répondre à partir de ses connaissances générales.

## Prérequis

- Python 3.12 or python 3.13
-  installé Ollama depuis le site officielle et en cours d'exécution
- LibreOffice, uniquement pour les fichiers `.doc` 

## Installation

```bash
python -m venv .venv
source .venv/bin/activate    
pip install -r requirements.txt

ollama pull qwen2.5:0.5b
ollama pull bge-m3
```

## Utilisation

Lancez cette commande depuis le dossier du projet :

```bash
streamlit run rag_ui.py
```

1. Importez vos documents dans la barre latérale et attendez la fin de l'indexation.
2. Posez une question en français ou en anglais.
3. Ouvrez « Extraits utilisés » pour comparer la réponse au texte source.

Le filtre par source attend le nom exact du fichier, par exemple `cours_ml.pdf`.

## Structure du projet

1. `rag_ui.py` = Interface Streamlit. 
2. `rag.py` = Workflow LangGraph et prompts.
3. `retriever.py` = Découpage, indexation et recherche hybride.
4. `document_loader.py` = Chargement des fichiers selon leur extension.
5. `llm.py` = Modèles de conversation et d'embeddings.

## Configuration

| Réglage | Emplacement |
|---|---|
| Modèles de conversation et d'embeddings | `llm.py` |
| Taille des segments, chevauchement, poids, dossier de stockage | `HybridRetriever` dans `retriever.py` |
| Consignes du tuteur | `SYSTEM_PROMPT` dans `rag.py` |

Si vous changez de modèle d'embeddings, supprimez `chroma_db/` puis réindexez vos documents.

## Limites

- L'historique des discussions est perdu au redémarrage de l'application. L'index des documents est conservé dans `chroma_db/`
- Les fichiers `.txt` sont lus avec l'encodage par défaut du système : les accents peuvent être altérés ou le chargement peut échouer (généralement sous Windows).
