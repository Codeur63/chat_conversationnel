# Chatbot Gradio multi-conversations

Il comprends ; 
- un prompt système différent et persistant pour chaque conversation ;
- la création, la sélection et la suppression de conversations ;
- l'enregistrement automatique des messages dans SQLite ;
- le streaming des réponses ;
- Groq avec Ollama comme solution de repli ;
- une estimation des tokens du brouillon et de la requête complète.

## Installation

Python 3.11 ou 3.12 est recommandé.

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
cp .env.example .env            # Windows : copy .env.example .env
```

Ouvrez `.env`, puis remplacez `votre_cle_api_groq` par votre clé Groq.

Pour utiliser le repli local, installez Ollama et téléchargez le modèle :

installer ollama si necessaire

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:latest
```

Le chatbot reste utilisable avec Groq si Ollama n'est pas installé. Ollama est
sollicité uniquement lorsque l'appel Groq échoue, ou la conection en ligne est coupé.

## Lancement

```bash
python src/app.py ou python3 src/app.py
```

Puis ouvrez <http://127.0.0.1:7860>.

Les conversations sont enregistrées dans `conversations.db`. Pour choisir un
autre emplacement, définissez `CHAT_DB_PATH` dans `.env`.

## À propos du compteur de tokens

Le compteur utilise l'encodage `cl100k_base`. Il fournit une estimation stable,
mais pas le décompte exact du tokenizer de Llama 3. Le total comprend le prompt
système, tous les messages enregistrés, le brouillon et une estimation de la
surcharge de structure des messages.
