import os
import json
import time
import uuid
import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse, FileResponse
from groq import Groq
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage
import traceback



#Setup & Our Fake Business Data

load_dotenv()
api_key= os.getenv("GROQ_API_KEY")

app = FastAPI(title="Acepeak POC")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client =Groq(api_key=api_key)


#MEMORY AND DUPLICATE PROTECTION

msg_ids=set()       # Stores message IDs so duplicate webhooks don't run twice
chat_memory={}      # Stores conversation history per phone number / caller

#MOCK BUSINESS DATA (Clinic & Retail)

clinic_appointment_avail_slots = {
    "10:00 AM": "Available",
    "04:00 PM": "Available"
}

order_db= {
    "ORD101": {"item": "Wireless Earbuds", "status": "Delivered", "days_ago": 3, "eligible": True},
    "ORD102": {"item": "Smartwatch", "status": "Delivered", "days_ago": 15, "eligible": False},
}


#The Business Tools & Safety Guardrails

@tool
def check_slots() -> str:
    """
    Check available appointment slots for the clinic.
    """
    return json.dumps(clinic_appointment_avail_slots)

@tool
def book_slots(time_slot: str, patient_name: str, confirmed: bool) -> str:
    """ Book an appointment slot for the clinic. """
    if not confirmed:
        return "STOP: Ask the user to confirm the time slot and patient name before booking."
    if clinic_appointment_avail_slots.get(time_slot) != "Available":
        return f"ERROR: The time slot '{time_slot}' is not available."
    clinic_appointment_avail_slots[time_slot] = "Booked for " + patient_name
    return f"SUCCESS: Appointment booked for {patient_name} at {time_slot}."


@tool
def check_order(order_id: str) -> str:
    """ Check the status of an order"""
    order= order_db.get(order_id.upper())
    if not order:
        return f"ERROR: Order ID '{order_id}' not found."
    return json.dumps(order)


@tool
def return_order(order_id: str, confirmed: bool) -> str:
    """Create a return ticket ONLY after user explicitly confirms."""
    order= order_db.get(order_id.upper())
    if not order:
        return "Order not found"
    if not order["eligible"]:
        return f"Order {order_id} is not eligible for return."
    if not confirmed:
        return "STOP: Ask the user to confirm the return request before proceeding."
    return f"SUCCESS: Return ticket created for '{order['item']}' with {order_id}."
    

@tool
def escalate_to_human(reason: str, summary: str) -> str:
    """ Escalate the issue to a human agent. """
    handoff = {
        "reason": reason,
        "summary": summary
    }
    print("\n🚨 HUMAN HANDOFF TRIGGERED:", json.dumps(handoff, indent=2))
    return "I am connecting you with a human support specialist now and have shared our chat summary."

tools = [check_slots, book_slots, check_order, return_order, escalate_to_human]


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0,
    reasoning_format="hidden"
)
memory = MemorySaver()
agent_executor = create_agent(llm, tools=tools, checkpointer=memory)


def run_agent(session_id: str, user_text: str, channel: str) -> str:
    start = time.time()
    
    # Adapt response style based on Voice vs. WhatsApp
    style_rule = (
        "Keep your reply under 2 short spoken sentences with NO bullet points or emojis."
        if channel == "voice"
        else "Keep your reply concise and helpful."
    )
    
    system_msg = (
        "You are Acepeak's AI Support Agent handling clinic bookings and retail orders. "
        "Always check slots or order status first, and ask for explicit confirmation before booking or returning. "
        "Escalate to a human if the user asks or if a return is ineligible. "
        f"{style_rule}"
    )


    config = {
        "configurable":{ 
            "thread_id": session_id }
    }
    result = agent_executor.invoke(
        {"messages": [SystemMessage(content=system_msg), HumanMessage(content=user_text)]},
        config=config
    )

    reply = result["messages"][-1].content  #[-1] gets the very last msg (the AI's final answer) and .content extracts its plain text.
    latency_ms = round((time.time() - start) * 1000) #convert seconds to milliseconds and roundoff
    print(f"[{channel.upper()}] User: {user_text} | Bot: {reply} | Latency: {latency_ms}ms") 
    return reply


# WHATSAPP WEBHOOK ENDPOINTS

@app.get("/webhook/whatsapp")
def verify_whatsapp(request: Request):
    # Meta's standard one-time webhook verification handshake
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == "acepeak_secret":
        return PlainTextResponse(params.get("hub.challenge", ""))
    raise HTTPException(status_code=403, detail="Invalid verify token")

@app.post("/webhook/whatsapp")
async def receive_whatsapp(payload: dict):
    # Extract message details from standard WhatsApp Cloud API JSON format
    try:
        msg_obj = payload["entry"][0]["changes"][0]["value"]["messages"][0]
        msg_id = msg_obj["id"]
        sender_phone = msg_obj["from"]
        text = msg_obj["text"]["body"]
    except (KeyError, IndexError):
        return {"status": "ignored_non_message_event"}

    # Idempotency check: skip if we already processed this exact message ID
    if msg_id in msg_ids:
        return {"status": "duplicate_ignored", "message_id": msg_id}
    msg_ids.add(msg_id)

    # Send to our shared LangGraph brain
    try:
        reply = run_agent(session_id=sender_phone, user_text=text, channel="whatsapp")
        return {"to": sender_phone, "reply": reply}
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# The Voice Endpoint (STT-> Agent ->TTS)

@app.post("/voice/turn")
async def voice_turn(session_id: str = "caller_1", audio: UploadFile = File(...)):
    try:
        # 1. Speech-to-Text (STT) using Groq Whisper
        audio_bytes = await audio.read()
        transcription = client.audio.transcriptions.create(
            file=(audio.filename or "audio.m4a", audio_bytes),
            model="whisper-large-v3-turbo",
            language="en"
        )
        user_text = transcription.text.strip()

        # 2. Run the exact same LangGraph Agent Brain (with voice brevity rules)
        reply_text = run_agent(session_id=session_id, user_text=user_text, channel="voice")
        clean_reply = reply_text.replace("\n", " ").strip()

        # 3. Text-to-Speech (TTS) using Edge-TTS (Indian English Voice)
        out_file = f"reply_{uuid.uuid4().hex[:6]}.mp3"
        communicate = edge_tts.Communicate(clean_reply, voice="en-IN-NeerjaNeural")
        await communicate.save(out_file)
# Strip non-ASCII characters (like narrow spaces) so HTTP headers don't crash
        safe_transcript = user_text.encode("latin-1", "ignore").decode("latin-1")
        safe_reply = clean_reply.encode("latin-1", "ignore").decode("latin-1")

        return FileResponse(
            out_file,
            media_type="audio/mpeg",
            headers={"X-Transcript": safe_transcript, "X-Reply": safe_reply}
        )
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}





