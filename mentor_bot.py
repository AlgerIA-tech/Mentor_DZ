#!/usr/bin/env python3
"""
Mentor DZ — Bot Telegram autonome.
Tourne sur l'hote (PAS dans le conteneur Docker).
Recoit les messages Telegram en polling,
appelle le serveur persistant mentor_dz_server via HTTP, renvoie la reponse.
"""
import os
import logging
import requests
from datetime import datetime
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv("/root/mentor-rag/.env")

# ============== CONFIGURATION ==============
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
MENTOR_SERVER_URL = "http://127.0.0.1:8001/ask"
LOG_FILE = "/root/mentor-rag/mentor_bot.log"
HTTP_TIMEOUT_SECONDS = 30

# ============== LOGGING ==============
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("mentor_bot")


def appeler_mentor_dz(user_id: str, question: str) -> str:
    try:
        debut_appel = datetime.now()
        response = requests.post(
            MENTOR_SERVER_URL,
            json={"user_id": user_id, "question": question},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        duree_appel = (datetime.now() - debut_appel).total_seconds()
        logger.info("Duree appel HTTP | user_id=%s | duree_s=%.2f", user_id, duree_appel)
        response.raise_for_status()
        reponse = response.json().get("reponse", "").strip()
        if not reponse:
            logger.warning("Reponse vide | user_id=%s", user_id)
            return "Desole, je n'ai pas pu generer de reponse. Reformule ta question ?"
        return reponse
    except requests.Timeout:
        logger.error("Timeout HTTP | user_id=%s", user_id)
        return "Ca prend trop de temps, reessaie dans un instant"
    except Exception as e:
        logger.exception("Erreur inattendue dans appeler_mentor_dz | user_id=%s", user_id)
        return "Desole, un imprevu technique est survenu."


async def commande_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = str(update.effective_user.id)
    prenom_telegram = update.effective_user.first_name or "khouya"
    logger.info("Commande /start | telegram_id=%s | prenom_telegram=%s", user_id, prenom_telegram)
    message_bienvenue = (
        f"Salam {prenom_telegram} \U0001F44B\n\n"
        "Ana Mentor DZ, ton grand frere numerique pour le lycee \U0001F393\n\n"
        "Je suis la pour t'aider a reviser et comprendre tes cours (maths, physique, chimie...) "
        "pour le BAC, en darija, direct et sans prise de tete.\n\n"
        "Pose-moi ta question directement, on commence quand tu veux \U0001F4AA\n\n"
        "\U0001F6E0\uFE0F Petite precision : je suis encore en phase de test (beta). "
        "Si un truc cloche dans ma reponse (bizarre, faux, ou incomplet), dis-le moi direct ici, "
        "ca m'aide a m'ameliorer pour toi et pour les autres eleves \U0001F64F"
    )
    await update.message.reply_text(message_bienvenue)


async def gerer_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = str(update.effective_user.id)
    prenom_telegram = update.effective_user.first_name or "eleve"
    question = update.message.text or ""
    logger.info(
        "Message recu | telegram_id=%s | prenom_telegram=%s | question=%s",
        user_id, prenom_telegram, question
    )
    if not question.strip():
        return
    reponse = appeler_mentor_dz(user_id, question)
    logger.info("Reponse envoyee | telegram_id=%s | longueur=%d", user_id, len(reponse))
    await update.message.reply_text(reponse)


def main():
    logger.info("=== Demarrage Mentor DZ Bot (serveur persistant HTTP) ===")
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", commande_start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, gerer_message))
    logger.info("Bot en ecoute (polling)...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
