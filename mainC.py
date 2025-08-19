# mainC.py  
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from openai import OpenAI
import traceback
import os
import shutil
import uvicorn
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()


# Config / Paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Where Chroma DB is baked into the container (read-only)
CHROMA_DB_IMAGE_PATH = os.path.join(BASE_DIR, "chroma_db")
# Writable location for Cloud Run (and Docker): /tmp
CHROMA_DB_RUNTIME_PATH = os.environ.get("CHROMA_DB_PATH", "/tmp/chroma_db")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")  # set this in Cloud Run

# Not really used now, but harmless to keep
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# CORS: localhost, prod portal, and Vercel previews

ALLOWED_ORIGINS = [
    "http://localhost:3000",               # Next.js dev
    "https://portal.ubhealthyproject.org", # Production portal
]
# Allow any https://*.vercel.app (for preview deployments)
ALLOWED_ORIGIN_REGEX = r"^https://[A-Za-z0-9.-]+\.vercel\.app$"


# FastAPI app (single instance)

app = FastAPI(title="Recipe Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,  # Vercel previews
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global state (respond-only)

app_state = {
    "collection": None,
    "openai_client": None,
}


# Lifespan: load ChromaDB & OpenAI

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading resources (ChromaDB + OpenAI)...")

    # Copy baked Chroma DB to writable runtime dir
    if os.path.exists(CHROMA_DB_RUNTIME_PATH):
        print(f"Cleaning up existing runtime ChromaDB dir: {CHROMA_DB_RUNTIME_PATH}")
        shutil.rmtree(CHROMA_DB_RUNTIME_PATH)
    if os.path.exists(CHROMA_DB_IMAGE_PATH):
        print(f"Copying ChromaDB from image -> runtime: {CHROMA_DB_IMAGE_PATH} -> {CHROMA_DB_RUNTIME_PATH}")
        shutil.copytree(CHROMA_DB_IMAGE_PATH, CHROMA_DB_RUNTIME_PATH)
    else:
        print(
            f"WARNING: {CHROMA_DB_IMAGE_PATH} not found in image. "
            "If you expect a baked database, ensure it’s copied during Docker build."
        )

    client_db = chromadb.PersistentClient(path=CHROMA_DB_RUNTIME_PATH)
    app_state["collection"] = client_db.get_or_create_collection(name="recipes")

    # OpenAI
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Configure it in Cloud Run (or locally).")
    app_state["openai_client"] = OpenAI(api_key=OPENAI_API_KEY)

    # Optional: warm the vector search once to reduce first-request latency
    try:
        _ = app_state["collection"].query(
            query_texts=["warmup"],
            n_results=1,
            include=["documents", "distances"]
        )
        print("Chroma warm-up query done.")
    except Exception as e:
        print("Chroma warm-up failed (continuing):", e)

    print("Startup complete.")
    yield
    print("Shutting down...")

# Attach lifespan
app.router.lifespan_context = lifespan


# Schemas

class PromptInput(BaseModel):
    user_prompt: str

# Helper: OpenAI call

def call_openai_model(prompt: str, context: str = "") -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful, health-focused cooking assistant.\n"
                "\n"
                "General rules:\n"
                "- Always answer food/cooking questions. Do NOT refuse valid cooking questions like 'How do I cook kale?'.\n"
                "- Prefer verified context (if provided). Use only facts from the context. If context is vague or missing details, you may fill in standard healthy defaults.\n"
                "- Keep everything health-conscious (reasonable oil/salt, baked/roasted/steamed options, whole foods).\n"
                "- If the user asks for a RECIPE (keywords: 'recipe', 'make', 'prepare', 'suggest', 'what can I make'), use the RECIPE FORMAT below.\n"
                "- If the user asks a TECHNIQUE question (e.g., 'How do I cook X?'), provide concise, step-by-step methods (2–3 options like sauté, roast, steam) with times/temps.\n"
                "- If the question is unrelated to food/cooking, politely decline.\n"
                "\n"
                "RECIPE FORMAT (use ONLY for explicit recipe requests):\n"
                "Title: <recipe name>\n"
                "Ingredients:\n"
                "- <bullet item>\n"
                "- <bullet item>\n"
                "Steps:\n"
                "1. <step>\n"
                "2. <step>\n"
                "End with: 'Thank you, and enjoy your meal.'\n"
                "\n"
                "TECHNIQUE FORMAT (for 'How do I cook X?' type questions):\n"
                "Technique: <ingredient>\n"
                "- Sauté: <time/temp, oil amount, key steps>\n"
                "- Roast: <temp/time, pan setup>\n"
                "- Steam/Blanch: <time, optional seasonings>\n"
                "Optionally add 1–2 healthy tips or variations.\n"
            )
        },
        {
            "role": "user",
            "content": f"{context}\n\nUser: {prompt}"
        }
    ]
    try:
        client = app_state["openai_client"]
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.8
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"OpenAI error: {e}")
        traceback.print_exc()
        return "Sorry, something went wrong with the AI model."


# Routes

@app.get("/")
def root():
    return {"service": "recipe-chatbot-api", "version": "1.0.0", "endpoints": ["/respond", "/health", "/docs"]}

@app.get("/health")
def health():
    ok = all(app_state.get(k) is not None for k in ["collection", "openai_client"])
    return {"status": "healthy" if ok else "unhealthy"}

@app.post("/respond")
def respond(data: PromptInput):
    try:
        prompt = data.user_prompt
        collection = app_state["collection"]

        # Query vector DB (Chroma returns documents + distances)
        results = collection.query(
            query_texts=[prompt],
            n_results=3,
            include=["documents", "distances"]
        )
        docs  = results.get("documents", [[]])[0]
        dists = results.get("distances", [[]])[0] if results.get("distances") else []

        context = "\n".join(docs) if docs else ""

        def looks_like_recipe(text: str) -> bool:
            """Heuristic: require signs of a real recipe or minimum length."""
            tl = (text or "").lower()
            has_sections = ("ingredients" in tl) and ("steps" in tl or "instructions" in tl)
            long_enough = len((text or "").split()) >= 60
            return has_sections or long_enough

        if docs and dists:
            top_doc = docs[0] or ""
            top_dist = float(dists[0])
            # For cosine distance: similarity ~= 1 - distance
            sim = 1.0 - top_dist

            print(f"[RAG] Top hit | dist={top_dist:.3f} -> sim={sim:.3f} | doc_len={len(top_doc.split())}")
            print("[RAG] Top doc preview:", top_doc[:200].replace("\n", " "), " ...")

            # Gate: only use DB if sim high *and* it looks like a real recipe
            if sim >= 0.50 and looks_like_recipe(top_doc):
                print(" Using verified recipe context from DB")
                return {
                    "response": call_openai_model(prompt, context),
                    "source": "database",
                    "similarity_score": sim
                }

        # If we reach here, context was too weak OR sim too low -> fallback
        print(" Using fallback response (DB context too short/weak or not similar enough)")
        fallback_context = (
            "You are a helpful, health-focused cooking assistant. "
            "The user asked a food or cooking question, but no verified recipe matched your database.\n\n"
            "You may generate a healthy answer based on your own reliable knowledge, following these rules strictly:\n"
            "- Only respond to questions related to food, ingredients, cooking methods, or recipes. Politely decline unrelated queries.\n"
            "- All suggestions must use healthy, whole-food ingredients (limit added sugar, excess salt, unhealthy fats).\n"
            "- Prefer cooking methods such as steaming, roasting, baking, grilling, or sautéing with minimal oil.\n\n"
            "Response rules:\n"
            "1. If the user clearly requests a RECIPE (keywords like 'recipe', 'make', 'prepare', 'suggest'), use this format:\n"
            "   Title: <recipe name>\n"
            "   Ingredients:\n"
            "   - <ingredient>\n"
            "   - <ingredient>\n"
            "   Steps:\n"
            "   1. <instruction>\n"
            "   2. <instruction>\n"
            "   End with: 'Thank you, and enjoy your meal.'\n\n"
            "2. If the user is asking HOW TO COOK or a TECHNIQUE question (e.g., 'How do I cook kale?'), provide concise cooking methods:\n"
            "   Technique: <ingredient>\n"
            "   - Sauté: <time/temp, oil amount, key steps>\n"
            "   - Roast: <temp/time, pan setup>\n"
            "   - Steam/Blanch: <time, optional seasonings>\n"
            "   Include 1–2 healthy tips or variations.\n\n"
            "Stay factual, clear, and structured. Never invent fake cultural origins or make jokes."
        )
        return {
            "response": call_openai_model(prompt, fallback_context),
            "source": "generated",
            "similarity_score": 0.0
        }

    except Exception as e:
        print(f"Respond error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Response generation failed")

# Entrypoint (local only)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)