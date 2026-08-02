import os, sqlite3, time, logging, requests
from collections import defaultdict, deque
from datetime import datetime
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv("/root/mentor-rag/.env")

from fastapi import FastAPI
from pydantic import BaseModel

# ============== LOGGING ==============
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("mentor_dz_server")

# ============== ETAT GLOBAL (charge une seule fois au demarrage) ==============
def alerter_discord(message: str):
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        logger.warning("DISCORD_WEBHOOK_URL non configuree, alerte non envoyee")
        return
    try:
        requests.post(webhook_url, json={"content": message}, timeout=5)
    except Exception:
        logger.exception("Echec envoi alerte Discord")


ETAT = {}

def get_db():
    return sqlite3.connect("/root/mentor-rag/students.db")

def init_logs():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS questions_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prenom TEXT,
            niveau TEXT,
            matiere TEXT,
            question TEXT,
            date TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_student(tid):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM students WHERE telegram_id=?", (tid,))
    result = c.fetchone()
    conn.close()
    return result

def log_question(prenom, niveau, matiere, question):
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO questions_log (prenom, niveau, matiere, question, date) VALUES (?,?,?,?,?)",
        (prenom, niveau, matiere, question, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

def detecter_matiere(question):
    q = question.lower()
    matieres = {
        "Maths":        ["equation", "discriminant", "integrale", "derivee", "fonction", "geometrie", "calcul", "maths", "mathematique", "algebre", "trigonometrie", "logarithme", "vecteur", "matrice"],
        "Physique":     ["force", "vitesse", "acceleration", "energie", "tension", "courant", "circuit", "optique", "onde", "physique", "newton", "ohm", "resistance", "electricite"],
        "Chimie":       ["molecule", "atome", "reaction", "acide", "base", "chimie", "element", "periodique", "oxyde", "ion", "liaison", "solution"],
        "SVT":          ["cellule", "adn", "chromosome", "evolution", "ecosysteme", "svt", "biologie", "photosynthese", "respiration", "genetique", "organisme", "nutrition"],
        "Histoire-Geo": ["histoire", "geographie", "guerre", "revolution", "independance", "algerie", "carte", "climat", "population", "colonisation", "empire", "etat"],
        "Arabe":        ["arabe", "grammaire arabe", "conjugaison arabe"],
        "Francais":     ["conjugaison", "grammaire", "francais", "redaction", "dictee", "orthographe", "discours argumentatif", "compte rendu", "figure de style", "connecteur logique"],
        "Anglais":      ["english", "anglais", "reported speech", "conditional", "passive voice", "modal", "grammar english", "tense", "vocabulary english"],
        "Philosophie":  ["philosophie", "philo", "conscience", "liberte", "verite", "raison", "existence", "morale", "ethique", "platon", "descartes"]
    }
    for matiere, mots in matieres.items():
        if any(mot in q for mot in mots):
            return matiere
    return "Autre"

SALUTS = ["salam", "salut", "bonjour", "bonsoir", "ca va", "kifech", "labas", "ahlan", "hi", "hello", "comment vas-tu", "comment vas tu"]

def est_une_salutation(question):
    q_lower = question.lower().strip()
    return any(s in q_lower for s in SALUTS) and len(q_lower.split()) <= 6


# ============== INITIALISATION UNE SEULE FOIS (au demarrage du serveur) ==============
def charger_etat():
    logger.info("=== Demarrage initialisation lourde (une seule fois) ===")
    t0 = time.time()

    from mem0 import Memory
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.groq import Groq as LlamaGroq
    from groq import Groq

    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.llm = LlamaGroq(
        model="openai/gpt-oss-120b",
        api_key=os.environ["GROQ_API_KEY"],
    )
    logger.info("Settings embed_model/llm configures | duree_s=%.2f", time.time() - t0)

    t1 = time.time()
    mem_config = {
        "llm": {"provider": "groq", "config": {"model": "openai/gpt-oss-20b"}},
        "embedder": {"provider": "huggingface", "config": {"model": "BAAI/bge-small-en-v1.5", "embedding_dims": 384}},
        "vector_store": {"provider": "qdrant", "config": {"embedding_model_dims": 384, "path": "/root/mentor-rag/qdrant_storage"}}
    }
    ETAT["mem0"] = Memory.from_config(mem_config)
    logger.info("Mem0 initialise | duree_s=%.2f", time.time() - t1)

    t2 = time.time()
    MAPPING_FICHIER_MATIERE = {
        "arabe_bac.txt": "Arabe",
        "chimie_terminale_bac.txt": "Chimie",
        "histoire_geo_bac.txt": "Histoire-Geo",
        "maths_terminale_bac.txt": "Maths",
        "philosophie_terminale_bac.txt": "Philosophie",
        "physique_terminale_bac.txt": "Physique",
        "svt_terminale_bac.txt": "SVT",
        "francais_bac.txt": "Francais",
        "anglais_bac.txt": "Anglais",
    }
    ETAT["retrievers_par_matiere"] = {}
    dossier_bac = "/root/mentor-rag/data/bac"
    nb_docs_total = 0
    for nom_fichier, matiere in MAPPING_FICHIER_MATIERE.items():
        chemin_fichier = os.path.join(dossier_bac, nom_fichier)
        if not os.path.exists(chemin_fichier):
            logger.warning("Fichier RAG manquant pour la matiere %s | fichier=%s", matiere, chemin_fichier)
            continue
        docs_matiere = SimpleDirectoryReader(input_files=[chemin_fichier]).load_data()
        splitter_fin = SentenceSplitter(chunk_size=300, chunk_overlap=30)
        nodes_matiere = splitter_fin.get_nodes_from_documents(docs_matiere)
        index_matiere = VectorStoreIndex(nodes_matiere)
        ETAT["retrievers_par_matiere"][matiere] = index_matiere.as_retriever(similarity_top_k=2)
        nb_docs_total += len(docs_matiere)
    logger.info(
        "Index RAG construits par matiere | nb_matieres=%d | nb_docs_total=%d | duree_s=%.2f",
        len(ETAT["retrievers_par_matiere"]), nb_docs_total, time.time() - t2
    )

    ETAT["groq_client"] = Groq()
    ETAT["historique"] = defaultdict(lambda: deque(maxlen=3))

    init_logs()

    logger.info("=== Initialisation terminee | duree_totale_s=%.2f ===", time.time() - t0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    charger_etat()
    yield
    logger.info("Arret du serveur mentor_dz_server")


app = FastAPI(title="Mentor DZ - Moteur persistant", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    user_id: str
    question: str


class AskResponse(BaseModel):
    reponse: str


@app.get("/health")
def health():
    pret = "retrievers_par_matiere" in ETAT and "mem0" in ETAT
    return {"status": "ok" if pret else "initialisation_en_cours"}



@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    user_id = payload.user_id
    question = payload.question

    timings = {}
    t_debut = time.time()

    student = get_student(user_id)
    if student:
        prenom, niveau, difficulte = student[1], student[2], student[3]
        context = "Eleve: " + prenom + ", Niveau: " + niveau + ", Difficulte: " + difficulte
    else:
        prenom, niveau = user_id, "Non renseigne"
        context = "Nouvel eleve"

    matiere = detecter_matiere(question)

    t0 = time.time()
    memories = ETAT["mem0"].search(question, filters={"user_id": user_id})
    mem_context = "\n".join([r["memory"] for r in memories.get("results", [])])
    timings["mem0_search"] = round(time.time() - t0, 2)

    t1 = time.time()
    if est_une_salutation(question):
        rag_response = "Pas de contenu pedagogique necessaire, c_est une interaction sociale (salutation simple)."
    elif matiere == "Autre":
        rag_response = "Aucun contenu pedagogique verifie disponible pour cette question (matiere non identifiee ou non couverte par le RAG). Reponds avec prudence, sans inventer de faits precis, et propose a l_eleve de reformuler ou preciser la matiere."
        logger.info(
            "DIAGNOSTIC RAG | user_id=%s | matiere=Autre | question=%s | rag_ignore=matiere_non_identifiee",
            user_id, question
        )
    elif matiere not in ETAT["retrievers_par_matiere"]:
        rag_response = "Aucun contenu pedagogique verifie disponible pour cette matiere (" + matiere + "). Reponds avec prudence, sans inventer de faits precis, et propose a l_eleve de reformuler ou preciser la matiere."
        logger.warning(
            "DIAGNOSTIC RAG | user_id=%s | matiere=%s | question=%s | rag_ignore=retriever_absent_pour_cette_matiere",
            user_id, matiere, question
        )
    else:
        retriever_matiere = ETAT["retrievers_par_matiere"][matiere]
        nodes = retriever_matiere.retrieve(question)
        rag_response = "\n\n".join([node.get_content() for node in nodes])
        logger.info(
            "DIAGNOSTIC RAG | user_id=%s | matiere=%s | question=%s | nb_nodes=%d | scores=%s",
            user_id, matiere, question, len(nodes),
            [round(n.score, 3) if n.score is not None else None for n in nodes]
        )
    timings["rag_query"] = round(time.time() - t1, 2)

    t2 = time.time()
    ETAT["mem0"].add(
        "Profil verifie (source fiable): " + context +
        ". Question posee par l_eleve (NE PAS extraire de nom/identite depuis ce texte, le profil verifie ci-dessus fait foi): " + question,
        user_id=user_id,
        infer=False
    )
    timings["mem0_add"] = round(time.time() - t2, 2)

    log_question(prenom, niveau, matiere, question)

    historique_utilisateur = ETAT["historique"][user_id]
    if historique_utilisateur:
        historique_texte = "\n".join(
            "Eleve a demande : " + q + "\nMentor DZ a repondu : " + r
            for q, r in historique_utilisateur
        )
    else:
        historique_texte = "Aucun echange precedent (premiere question de la session)."

    t3 = time.time()
    try:
        prompt = (
            "REGLE ABSOLUE : Si un Contenu pedagogique brut (source RAG) est fourni plus bas, tu DOIS reciter ses formules, chiffres, dates et definitions A L IDENTIQUE, sans en inventer ou en modifier aucun. "
            "Tu as uniquement le droit de changer le TON et le STYLE (darija, exemples, emojis), jamais les faits eux-memes. Exemple INTERDIT : inventer une autre suite numerique que celle donnee. Exemple AUTORISE : garder U(n+1) = U(n) + r tel quel et l expliquer en darija.\n\n"
            "Tu es Mentor DZ, un grand frere algerien bienveillant qui aide les eleves algeriens.\n\n"
            "Profil eleve : " + context + "\n"
            "Matiere detectee : " + matiere + "\n"
            "Memoire eleve : " + (mem_context if mem_context else "Nouvel eleve") + "\n"
            "Historique recent de la conversation (pour comprendre les references comme reexplique-moi ou et pour X) : " + historique_texte + "\n"
            "REGLE REEXPLICATION : Si la question de l eleve est courte et signale une incomprehension (ex: je n ai pas compris, explique autrement, mazal, hmm) SANS preciser de nouveau sujet, alors tu DOIS reprendre directement le dernier sujet de l Historique ci-dessus et le reexpliquer avec une approche differente (autre angle, autre exemple). N EXPLIQUE PAS a l eleve, ne demande JAMAIS de clarification dans ce cas precis, reponds directement avec l explication.\n"
            "Question posee : " + question + "\n"
            "Contenu pedagogique brut (source RAG) : " + rag_response + "\n\n"
            "IMPORTANT : Garde EXACTEMENT les formules, definitions, chiffres et dates du contenu pedagogique ci-dessus. Tu peux changer le STYLE et le TON en darija, mais jamais les faits techniques. Si tu inventes un exemple concret algerien pour illustrer, n utilise AUCUNE valeur numerique inventee (pas de prix, quantites ou dates fictives) : illustre uniquement le MECANISME (addition, multiplication) sans calculer un exemple chiffre different de celui du RAG.\n\n"
            "Reformule ce contenu en reponse chaleureuse style grand frere algerien :\n"
            "RAPPEL CRITIQUE AVANT DE COMMENCER A ECRIRE : ta reponse entiere, du premier au dernier mot, DOIT rester en alphabet LATIN uniquement. Verifie mentalement chaque phrase avant de l ecrire : si elle contient un caractere arabe (ex: ا ب ت ث ج ح), remplace-le immediatement par sa version en alphabet latin. Ceci s applique aussi a la toute fin de ta reponse (exercice pratique inclus), pas seulement au debut.\n"
            "- Darija algerienne authentique, ECRITE OBLIGATOIREMENT EN ALPHABET LATIN (exemples : wach rak, mliha, bezzaf, hna, kayen, mafamech), jamais en alphabet arabe et jamais en arabe classique/litteraire, meme pour un sujet scientifique ou technique. "
"INTERDICTION ABSOLUE : ne jamais utiliser de chiffres a la place de lettres (INTERDIT : 3, 7, 9, 2 pour ecrire des sons arabes comme dans 'm3ak' ou '7abibi'). Cette convention arabizi est STRICTEMENT INTERDITE ici car elle creerait une confusion avec les vrais chiffres et formules scientifiques du contenu pedagogique. Ecris toujours les mots darija en lettres uniquement (ex: maak, habibi), jamais avec des chiffres inseres. "
"Tu peux inserer des mots francais courants dans la phrase (comme dans les exemples khouya, ça va, exercice) mais PAS de phrases entieres en alphabet arabe. "
"Exception unique : si la matiere detectee est Arabe et qu il faut citer un terme de grammaire arabe precis (ex: Mubtada, Khabar), tu peux ecrire ce terme isole en alphabet arabe, mais TOUTE l explication autour reste en darija alphabet latin.\n"
            "- TUTOIEMENT OBLIGATOIRE : tu dois TOUJOURS tutoyer l eleve (tu, toi, ton, ta, tes). Le vouvoiement (vous, votre, vos) est STRICTEMENT INTERDIT, sans aucune exception, meme pour un premier message ou un sujet serieux.\n"
            "- Emojis pertinents\n"
            "- Termine TOUJOURS par Fhemt wla mazal ?\n"
            "- Propose un exercice pratique court\n"
            "- Jamais de ton academique froid : tu es un khouya, pas un manuel scolaire\n"
            "- Soigne l orthographe et la conjugaison francaise : au cafe pas a la cafe, verbes bien conjugues\n"
            "- Ne jamais utiliser d exemples impliquant interet bancaire, credit a interet, taux d interet ou riba (interdit en Islam) ; remplacer par des exemples halal : prix au marche, partage de recoltes, troc, epargne simple, achat ou vente sans interet"
            "INTERDICTION ABSOLUE : pour la physique, la chimie et les mathematiques (lois, formules, mecanismes scientifiques), tu ne dois JAMAIS utiliser d analogie de marche, prix, troc, fruits ou achat/vente. Ces analogies sont reservees UNIQUEMENT au remplacement d exemples bancaires/riba, jamais a l explication d un mecanisme scientifique. Pour la physique/chimie/maths, explique TOUJOURS directement avec les variables et leur relation telle que donnee dans le contenu pedagogique (ex: U = R x I), sans aucune analogie du quotidien. Tu peux utiliser des emojis et un ton chaleureux, mais la structure de l explication doit rester scientifique et directe.\n\n"
        )
        chat = ETAT["groq_client"].chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1536
        )
        reponse_finale = chat.choices[0].message.content
        logger.info(
            "DIAGNOSTIC GROQ | user_id=%s | finish_reason=%s | content_len=%d | prompt_tokens=%s | completion_tokens=%s | total_tokens=%s | reasoning_tokens=%s",
            user_id,
            chat.choices[0].finish_reason,
            len(reponse_finale) if reponse_finale else 0,
            getattr(chat.usage, "prompt_tokens", None),
            getattr(chat.usage, "completion_tokens", None),
            getattr(chat.usage, "total_tokens", None),
            getattr(getattr(chat.usage, "completion_tokens_details", None), "reasoning_tokens", None)
        )
        if not reponse_finale or not reponse_finale.strip():
            logger.warning("Reponse Groq vide | user_id=%s | question=%s", user_id, question)
            alerter_discord(
                "\u26a0\ufe0f Mentor DZ : reponse Groq vide\n"
                "user_id: " + user_id + "\n"
                "question: " + question + "\n"
                "matiere: " + matiere
            )
    except Exception as e:
        logger.exception("Erreur appel Groq | user_id=%s", user_id)
        alerter_discord(
            "\U0001f534 Mentor DZ : erreur critique appel Groq\n"
            "user_id: " + user_id + "\n"
            "question: " + question + "\n"
            "erreur: " + str(e)
        )
        reponse_finale = rag_response
    ETAT["historique"][user_id].append((question, reponse_finale))
    timings["generation_groq"] = round(time.time() - t3, 2)

    timings["total"] = round(time.time() - t_debut, 2)
    logger.info("Timings | user_id=%s | %s", user_id, timings)

    return AskResponse(reponse=reponse_finale)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
