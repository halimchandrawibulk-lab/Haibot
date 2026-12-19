import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ---------- Pengaturan (semua dari Environment Variables) ----------
SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # "gemini" atau "claude"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "30"))      # pesan per user per hari
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "12"))  # jumlah pesan terakhir yang dikirim ke AI
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Kamu adalah asisten pribadi yang ramah dan ringkas. Jawab dalam bahasa yang dipakai user.",
)

DB_HEADERS = {
    "apikey": SUPABASE_SERVICE_KEY,
    "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
}

app = FastAPI(title="AI Assistant Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # untuk test. Saat live, ganti dengan domain app Anda.
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Login: cek token user ke Supabase ----------
async def get_user_id(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Belum login")
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(
            f"{SUPABASE_URL}/auth/v1/user",
            headers={"apikey": SUPABASE_ANON_KEY, "Authorization": authorization},
        )
    if r.status_code != 200:
        raise HTTPException(401, "Token tidak valid atau kedaluwarsa, login ulang")
    return r.json()["id"]


# ---------- Database (lewat Supabase REST). Selalu difilter per user_id ----------
async def count_today(c: httpx.AsyncClient, user_id: str) -> int:
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    r = await c.get(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers={**DB_HEADERS, "Prefer": "count=exact", "Range": "0-0"},
        params={
            "select": "id",
            "user_id": f"eq.{user_id}",
            "role": "eq.user",
            "created_at": f"gte.{start.isoformat()}",
        },
    )
    r.raise_for_status()
    return int(r.headers.get("content-range", "*/0").split("/")[-1])


async def load_history(c: httpx.AsyncClient, user_id: str) -> list:
    r = await c.get(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers=DB_HEADERS,
        params={
            "select": "role,content",
            "user_id": f"eq.{user_id}",
            "order": "created_at.desc",
            "limit": str(HISTORY_LIMIT),
        },
    )
    r.raise_for_status()
    return list(reversed(r.json()))


async def save_messages(c: httpx.AsyncClient, user_id: str, user_text: str, reply: str):
    now = datetime.now(timezone.utc)
    rows = [
        {"user_id": user_id, "role": "user", "content": user_text, "created_at": now.isoformat()},
        {
            "user_id": user_id,
            "role": "assistant",
            "content": reply,
            "created_at": (now + timedelta(milliseconds=5)).isoformat(),
        },
    ]
    r = await c.post(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers={**DB_HEADERS, "Prefer": "return=minimal"},
        json=rows,
    )
    r.raise_for_status()


# ---------- Model AI ----------
async def ask_gemini(c: httpx.AsyncClient, history: list, message: str) -> str:
    if not GEMINI_API_KEY:
        raise HTTPException(500, "GEMINI_API_KEY belum diisi")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in history
    ]
    contents.append({"role": "user", "parts": [{"text": message}]})
    r = await c.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json={"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents},
    )
    if r.status_code != 200:
        raise HTTPException(502, f"Gemini error {r.status_code}: {r.text[:300]}")
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError):
        raise HTTPException(502, "Gemini tidak mengembalikan jawaban")


async def ask_claude(c: httpx.AsyncClient, history: list, message: str) -> str:
    if not ANTHROPIC_API_KEY:
        raise HTTPException(500, "ANTHROPIC_API_KEY belum diisi")
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": message})
    r = await c.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
        json={"model": CLAUDE_MODEL, "max_tokens": 1000, "system": SYSTEM_PROMPT, "messages": messages},
    )
    if r.status_code != 200:
        raise HTTPException(502, f"Claude error {r.status_code}: {r.text[:300]}")
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


# ---------- Endpoint ----------
class ChatIn(BaseModel):
    message: str


@app.get("/health")
async def health():
    return {"ok": True, "provider": LLM_PROVIDER}


@app.post("/chat")
async def chat(body: ChatIn, authorization: Optional[str] = Header(default=None)):
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Pesan kosong")
    if len(text) > 4000:
        raise HTTPException(400, "Pesan terlalu panjang (maks 4000 karakter)")

    user_id = await get_user_id(authorization)

    async with httpx.AsyncClient(timeout=60) as c:
        used = await count_today(c, user_id)
        if used >= DAILY_LIMIT:
            raise HTTPException(429, f"Batas {DAILY_LIMIT} pesan per hari tercapai")
        history = await load_history(c, user_id)
        if LLM_PROVIDER == "claude":
            reply = await ask_claude(c, history, text)
        else:
            reply = await ask_gemini(c, history, text)
        await save_messages(c, user_id, text, reply)

    return {"reply": reply, "remaining": DAILY_LIMIT - used - 1, "provider": LLM_PROVIDER}


# ---------- Halaman test sederhana (hapus saat app sudah jadi) ----------
TEST_PAGE = """<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Test Chat</title>
<style>body{font-family:system-ui;max-width:640px;margin:0 auto;padding:12px}
input,button{font-size:16px;padding:10px;margin:4px 0;width:100%;box-sizing:border-box}
#log div{margin:8px 0;padding:8px 10px;border-radius:10px;white-space:pre-wrap}
.u{background:#dbeafe}.a{background:#f1f5f9}.e{background:#fee2e2}</style></head><body>
<h3>Test Chat (hanya untuk uji coba)</h3>
<div id="boxLogin"><input id="email" type="email" placeholder="Email">
<input id="pw" type="password" placeholder="Password"><button onclick="doLogin()">Login</button></div>
<div id="boxChat" style="display:none"><div id="log"></div>
<input id="msg" placeholder="Tulis pesan..."><button onclick="send()">Kirim</button></div>
<script>
const SB="__SB_URL__",KEY="__ANON__";let token="";
function add(c,t){const d=document.createElement("div");d.className=c;d.textContent=t;
document.getElementById("log").appendChild(d);d.scrollIntoView()}
async function doLogin(){
const r=await fetch(SB+"/auth/v1/token?grant_type=password",{method:"POST",
headers:{apikey:KEY,"Content-Type":"application/json"},
body:JSON.stringify({email:document.getElementById("email").value,password:document.getElementById("pw").value})});
const j=await r.json();
if(!r.ok){alert(j.error_description||j.msg||"Login gagal");return}
token=j.access_token;
document.getElementById("boxLogin").style.display="none";
document.getElementById("boxChat").style.display="block"}
async function send(){
const m=document.getElementById("msg");const t=m.value.trim();if(!t)return;m.value="";add("u",t);
const r=await fetch("/chat",{method:"POST",
headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},
body:JSON.stringify({message:t})});
const j=await r.json();
add(r.ok?"a":"e",r.ok?j.reply:(j.detail||"Error"))}
document.getElementById("msg").addEventListener("keydown",e=>{if(e.key==="Enter")send()});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
async def test_page():
    return TEST_PAGE.replace("__SB_URL__", SUPABASE_URL).replace("__ANON__", SUPABASE_ANON_KEY)import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ---------- Pengaturan (semua dari Environment Variables) ----------
SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # "gemini" atau "claude"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "30"))      # pesan per user per hari
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "12"))  # jumlah pesan terakhir yang dikirim ke AI
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Kamu adalah asisten pribadi yang ramah dan ringkas. Jawab dalam bahasa yang dipakai user.",
)

DB_HEADERS = {
    "apikey": SUPABASE_SERVICE_KEY,
    "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
}

app = FastAPI(title="AI Assistant Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # untuk test. Saat live, ganti dengan domain app Anda.
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Login: cek token user ke Supabase ----------
async def get_user_id(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Belum login")
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(
            f"{SUPABASE_URL}/auth/v1/user",
            headers={"apikey": SUPABASE_ANON_KEY, "Authorization": authorization},
        )
    if r.status_code != 200:
        raise HTTPException(401, "Token tidak valid atau kedaluwarsa, login ulang")
    return r.json()["id"]


# ---------- Database (lewat Supabase REST). Selalu difilter per user_id ----------
async def count_today(c: httpx.AsyncClient, user_id: str) -> int:
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    r = await c.get(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers={**DB_HEADERS, "Prefer": "count=exact", "Range": "0-0"},
        params={
            "select": "id",
            "user_id": f"eq.{user_id}",
            "role": "eq.user",
            "created_at": f"gte.{start.isoformat()}",
        },
    )
    r.raise_for_status()
    return int(r.headers.get("content-range", "*/0").split("/")[-1])


async def load_history(c: httpx.AsyncClient, user_id: str) -> list:
    r = await c.get(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers=DB_HEADERS,
        params={
            "select": "role,content",
            "user_id": f"eq.{user_id}",
            "order": "created_at.desc",
            "limit": str(HISTORY_LIMIT),
        },
    )
    r.raise_for_status()
    return list(reversed(r.json()))


async def save_messages(c: httpx.AsyncClient, user_id: str, user_text: str, reply: str):
    now = datetime.now(timezone.utc)
    rows = [
        {"user_id": user_id, "role": "user", "content": user_text, "created_at": now.isoformat()},
        {
            "user_id": user_id,
            "role": "assistant",
            "content": reply,
            "created_at": (now + timedelta(milliseconds=5)).isoformat(),
        },
    ]
    r = await c.post(
        f"{SUPABASE_URL}/rest/v1/messages",
        headers={**DB_HEADERS, "Prefer": "return=minimal"},
        json=rows,
    )
    r.raise_for_status()


# ---------- Model AI ----------
async def ask_gemini(c: httpx.AsyncClient, history: list, message: str) -> str:
    if not GEMINI_API_KEY:
        raise HTTPException(500, "GEMINI_API_KEY belum diisi")
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in history
    ]
    contents.append({"role": "user", "parts": [{"text": message}]})
    r = await c.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json={"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents},
    )
    if r.status_code != 200:
        raise HTTPException(502, f"Gemini error {r.status_code}: {r.text[:300]}")
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError):
        raise HTTPException(502, "Gemini tidak mengembalikan jawaban")


async def ask_claude(c: httpx.AsyncClient, history: list, message: str) -> str:
    if not ANTHROPIC_API_KEY:
        raise HTTPException(500, "ANTHROPIC_API_KEY belum diisi")
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": message})
    r = await c.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
        json={"model": CLAUDE_MODEL, "max_tokens": 1000, "system": SYSTEM_PROMPT, "messages": messages},
    )
    if r.status_code != 200:
        raise HTTPException(502, f"Claude error {r.status_code}: {r.text[:300]}")
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


# ---------- Endpoint ----------
class ChatIn(BaseModel):
    message: str


@app.get("/health")
async def health():
    return {"ok": True, "provider": LLM_PROVIDER}


@app.post("/chat")
async def chat(body: ChatIn, authorization: Optional[str] = Header(default=None)):
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "Pesan kosong")
    if len(text) > 4000:
        raise HTTPException(400, "Pesan terlalu panjang (maks 4000 karakter)")

    user_id = await get_user_id(authorization)

    async with httpx.AsyncClient(timeout=60) as c:
        used = await count_today(c, user_id)
        if used >= DAILY_LIMIT:
            raise HTTPException(429, f"Batas {DAILY_LIMIT} pesan per hari tercapai")
        history = await load_history(c, user_id)
        if LLM_PROVIDER == "claude":
            reply = await ask_claude(c, history, text)
        else:
            reply = await ask_gemini(c, history, text)
        await save_messages(c, user_id, text, reply)

    return {"reply": reply, "remaining": DAILY_LIMIT - used - 1, "provider": LLM_PROVIDER}


# ---------- Halaman test sederhana (hapus saat app sudah jadi) ----------
TEST_PAGE = """<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Test Chat</title>
<style>body{font-family:system-ui;max-width:640px;margin:0 auto;padding:12px}
input,button{font-size:16px;padding:10px;margin:4px 0;width:100%;box-sizing:border-box}
#log div{margin:8px 0;padding:8px 10px;border-radius:10px;white-space:pre-wrap}
.u{background:#dbeafe}.a{background:#f1f5f9}.e{background:#fee2e2}</style></head><body>
<h3>Test Chat (hanya untuk uji coba)</h3>
<div id="boxLogin"><input id="email" type="email" placeholder="Email">
<input id="pw" type="password" placeholder="Password"><button onclick="doLogin()">Login</button></div>
<div id="boxChat" style="display:none"><div id="log"></div>
<input id="msg" placeholder="Tulis pesan..."><button onclick="send()">Kirim</button></div>
<script>
const SB="__SB_URL__",KEY="__ANON__";let token="";
function add(c,t){const d=document.createElement("div");d.className=c;d.textContent=t;
document.getElementById("log").appendChild(d);d.scrollIntoView()}
async function doLogin(){
const r=await fetch(SB+"/auth/v1/token?grant_type=password",{method:"POST",
headers:{apikey:KEY,"Content-Type":"application/json"},
body:JSON.stringify({email:document.getElementById("email").value,password:document.getElementById("pw").value})});
const j=await r.json();
if(!r.ok){alert(j.error_description||j.msg||"Login gagal");return}
token=j.access_token;
document.getElementById("boxLogin").style.display="none";
document.getElementById("boxChat").style.display="block"}
async function send(){
const m=document.getElementById("msg");const t=m.value.trim();if(!t)return;m.value="";add("u",t);
const r=await fetch("/chat",{method:"POST",
headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},
body:JSON.stringify({message:t})});
const j=await r.json();
add(r.ok?"a":"e",r.ok?j.reply:(j.detail||"Error"))}
document.getElementById("msg").addEventListener("keydown",e=>{if(e.key==="Enter")send()});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
async def test_page():
    return TEST_PAGE.replace("__SB_URL__", SUPABASE_URL).replace("__ANON__", SUPABASE_ANON_KEY)
