#!/usr/bin/env python3
"""
Mentor DZ — Backend API (Phase 2, sans Hermes).

Expose mentor_dz.py via une API HTTP simple, pour que la future web app
puisse interroger le moteur RAG + Mem0 + Darija sans passer par Telegram.

Tourne sur l'hote (PAS dans le conteneur Docker) — meme principe que mentor_bot.py.
Aucune authentification a ce stade : sert a valider que le moteur repond
correctement via HTTP avant d'ajouter une couche d'auth par-dessus.
"""

import logging
import time

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============== CONFIGURATION ==============
MENTOR_SERVER_URL = "http://127.0.0.1:8001/ask"
LOG_FILE = "/root/mentor-rag/mentor_api.log"
HTTP_TIMEOUT_SECONDS = 30

# ============== LOGGING ==============
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("mentor_api")

console = logging.StreamHandler()
console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(console)

# ============== APP ==============
app = FastAPI(title="Mentor DZ API", version="0.1.0")

# CORS ouvert pour le developpement local de la web app.
# A restreindre a un domaine precis une fois la web app deployee.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128, description="Identifiant eleve stable (UUID cote web pour l'instant)")
    question: str = Field(..., min_length=1, max_length=2000, description="Question posee par l'eleve")


class QuestionResponse(BaseModel):
    reponse: str
    user_id: str


def appeler_mentor_dz(user_id: str, question: str) -> str:
    """Appelle le serveur persistant mentor_dz_server.py via HTTP local."""
    debut_appel = time.time()
    resultat = requests.post(
        MENTOR_SERVER_URL,
        json={"user_id": user_id, "question": question},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    duree_appel = time.time() - debut_appel
    logger.info("Duree appel HTTP | user_id=%s | duree_s=%.2f", user_id, duree_appel)

    if resultat.status_code != 200:
        logger.error("mentor_dz_server erreur | user_id=%s | status=%d | body=%s", user_id, resultat.status_code, resultat.text.strip())
        raise RuntimeError("Erreur interne du moteur pedagogique")

    reponse = resultat.json().get("reponse", "").strip()
    if not reponse:
        logger.warning("mentor_dz_server reponse vide | user_id=%s", user_id)
        raise RuntimeError("Le moteur n'a pas pu generer de reponse")

    return reponse


@app.get("/health")
def health_check():
    """Verifie que l'API tourne, sans toucher au conteneur Docker."""
    return {"status": "ok"}


@app.post("/ask", response_model=QuestionResponse)
def ask(payload: QuestionRequest):
    """Point d'entree principal : pose une question a Mentor DZ."""
    logger.info("Requete recue | user_id=%s | question=%s", payload.user_id, payload.question)

    try:
        reponse = appeler_mentor_dz(payload.user_id, payload.question)
    except requests.exceptions.Timeout:
        logger.error("Timeout appel HTTP (limite=%ss atteinte) | user_id=%s", HTTP_TIMEOUT_SECONDS, payload.user_id)
        raise HTTPException(status_code=504, detail="Le moteur a pris trop de temps a repondre")
    except requests.exceptions.RequestException:
        logger.exception("Erreur connexion mentor_dz_server | user_id=%s", payload.user_id)
        raise HTTPException(status_code=502, detail="Moteur pedagogique injoignable")
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception:
        logger.exception("Erreur inattendue | user_id=%s", payload.user_id)
        raise HTTPException(status_code=500, detail="Erreur interne")

    logger.info("Reponse envoyee | user_id=%s | longueur=%d", payload.user_id, len(reponse))
    return QuestionResponse(reponse=reponse, user_id=payload.user_id)


if __name__ == "__main__":
    import uvicorn
    logger.info("=== Démarrage Mentor DZ API ===")
    uvicorn.run(app, host="0.0.0.0", port=8000)
