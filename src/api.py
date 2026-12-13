"""API и веб-чат VetAI. Запуск из ~/vetai:  uvicorn api:app --app-dir src"""
import json
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from agent import USERS, build_agent
from observability import REQUEST_TIME, REQUESTS, tracer

# Учебные пароли. В реальной системе здесь SSO/OAuth и секреты из Vault.
PASSWORDS = {"alice": "vet123", "bob": "breed123"}

app = FastAPI(title="VetAI")
agent = build_agent()


class Ask(BaseModel):
    user: str
    password: str
    question: str = Field(min_length=1, max_length=1000)


@app.post("/ask")
def ask(body: Ask):
    if body.user not in USERS or PASSWORDS.get(body.user) != body.password:
        raise HTTPException(401, "Неверный пользователь или пароль")

    def events():
        state = {"user": body.user, "question": body.question}
        start = time.perf_counter()
        span = tracer.start_span("request")
        config = {"configurable": {"trace": trace.set_span_in_context(span)}}
        outcome = "error"
        try:
            for mode, chunk in agent.stream(state, config, stream_mode=["updates", "custom"]):
                if mode == "custom":
                    yield json.dumps({"token": chunk}, ensure_ascii=False) + "\n"
                    continue
                for node, update in chunk.items():
                    state.update(update or {})
                    yield json.dumps({"step": node}) + "\n"
            outcome = ("blocked" if state.get("blocked") else
                       "urgent" if state.get("urgent") else "ok")
            yield json.dumps({"answer": state["answer"]}, ensure_ascii=False) + "\n"
        except Exception as error:
            print("Ошибка агента:", repr(error))
            yield json.dumps({"answer": "Внутренняя ошибка, см. лог сервера."},
                             ensure_ascii=False) + "\n"
        finally:
            span.set_attribute("vetai.outcome", outcome)
            span.end()
            REQUESTS.labels(outcome).inc()
            REQUEST_TIME.observe(time.perf_counter() - start)

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>VetAI</title>
<style>
body{font:16px system-ui;max-width:720px;margin:24px auto;padding:0 16px}
select,input,textarea,button{font:inherit;padding:8px;margin:4px 0}
textarea{width:100%;box-sizing:border-box}
#steps{color:#777;font-size:13px}
#out{white-space:pre-wrap;border:1px solid #ccc;border-radius:8px;padding:12px;min-height:80px}
</style>
<h1>🐱 VetAI: помощник по здоровью кошек</h1>
<select id="user"><option value="bob">bob (заводчик)</option>
<option value="alice">alice (врач)</option></select>
<input id="password" type="password" placeholder="пароль">
<textarea id="question" rows="3" placeholder="Опишите проблему"></textarea>
<button id="send">Спросить</button>
<p id="steps"></p><div id="out"></div>
<script>
const $ = id => document.getElementById(id);
$("send").onclick = async () => {
  $("send").disabled = true; $("steps").textContent = ""; $("out").textContent = "";
  try {
    const res = await fetch("/ask", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({user: $("user").value, password: $("password").value,
                            question: $("question").value})});
    if (!res.ok) { $("out").textContent = "Ошибка " + res.status; return; }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split("\\n"); buffer = lines.pop();
      for (const line of lines) {
        const e = JSON.parse(line);
        if (e.step) $("steps").textContent += " → " + e.step;
        if (e.token) $("out").textContent += e.token;
        if (e.answer) $("out").textContent = e.answer;
      }
    }
  } finally { $("send").disabled = false; }
};
</script></html>"""
