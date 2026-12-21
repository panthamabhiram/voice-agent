import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os
import re
import json
import base64
import random
import struct
import asyncio
import httpx
import websockets
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from dotenv import load_dotenv

# LangGraph & LangChain Imports
from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

load_dotenv()

# ============================================================================
# 🏨 Mock Indian Hotel Database & LangGraph Tools
# ============================================================================

MOCK_HOTELS = [
    {"name": "Taj Fort Aguada Resort & Spa", "city": "Goa", "pricePerNightINR": 18500, "rating": 4.8},
    {"name": "FabHotel Anjuna Beachfront", "city": "Goa", "pricePerNightINR": 3200, "rating": 4.2},
    {"name": "The Leela Palace", "city": "Jaipur", "pricePerNightINR": 22000, "rating": 4.9},
    {"name": "Heritage Haveli Hotel", "city": "Jaipur", "pricePerNightINR": 4500, "rating": 4.4},
    {"name": "The Oberoi Bengaluru", "city": "Bengaluru", "pricePerNightINR": 16000, "rating": 4.8},
    {"name": "Ginger Hotel Indiranagar", "city": "Bengaluru", "pricePerNightINR": 3800, "rating": 4.1},
    {"name": "The Taj Mahal Palace", "city": "Mumbai", "pricePerNightINR": 25000, "rating": 4.9},
    {"name": "FabHotel Bandra Central", "city": "Mumbai", "pricePerNightINR": 4200, "rating": 4.0}
]

@tool
def search_hotels(city: str, max_budget: float = 0.0, guests: int = 1) -> str:
    """
    Search for available Indian hotels in a specific city with optional budget and guest filters.
    
    Args:
        city: Indian city name (e.g. Goa, Jaipur, Bengaluru, Mumbai).
        max_budget: Optional maximum budget in INR per night.
        guests: Number of guests.
    """
    print(f"[LangGraph Tool Executed] search_hotels(city='{city}', max_budget={max_budget}, guests={guests})")
    target = (city or "").lower().strip()
    results = [h for h in MOCK_HOTELS if h["city"].lower() == target]
    
    if max_budget > 0:
        filtered = [h for h in results if h["pricePerNightINR"] <= max_budget]
        if filtered:
            results = filtered

    if not results:
        results = [h for h in MOCK_HOTELS if h["city"].lower() == target]

    if not results:
        return f"No hotels found in {city}. Available cities are Goa, Jaipur, Bengaluru, and Mumbai."

    formatted = []
    for h in results:
        ref_id = f"BK-IND-{random.randint(100000, 999999)}"
        formatted.append(f"{h['name']} in {h['city']} for {h['pricePerNightINR']} INR per night (Rating: {h['rating']}, Ref: {ref_id})")

    return "Available Hotels:\n" + "\n".join(formatted)

# ============================================================================
# 🧠 LangGraph Workflow Setup (StateGraph + Gemini 1.5 Flash)
# ============================================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

SYSTEM_PROMPT = """You are a polite, professional, and conversational Indian hotel booking concierge assisting phone callers.
CRITICAL CONSTRAINTS:
1. Every response MUST be 1 to 2 short sentences maximum.
2. Output STRICT PLAIN TEXT ONLY. Never use markdown, asterisks, bullet points, numbered lists, emojis, or formatting of any kind, because your response will be read aloud via Text-to-Speech over a phone line.
3. Keep currency mentions clear and spoken naturally (e.g. say "rupees" or "INR").
4. ALWAYS invoke the tool search_hotels whenever the caller mentions a location, city, or hotel preference.
5. If search returns hotels, mention 1 or 2 top recommendations with their nightly price in rupees and offer to complete the booking."""

tools = [search_hotels]
tool_node = ToolNode(tools)

# Bind tools to ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY", "PLACEHOLDER"),
    temperature=0.3
).bind_tools(tools)

def call_model(state: AgentState):
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm.invoke(messages)
    return {"messages": [response]}

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

agent_app = workflow.compile()

# ============================================================================
# 🔊 Pure Python Audio Processing Utilities (PCM/WAV -> 8kHz mu-law)
# ============================================================================

def linear_to_ulaw(sample: int) -> int:
    BIAS = 0x84
    CLIP = 32635
    sign = (sample >> 8) & 0x80
    if sign != 0:
        sample = -sample
    if sample > CLIP:
        sample = CLIP
    sample += BIAS
    exponent = 7
    exp_mask = 0x4000
    while (sample & exp_mask) == 0 and exponent > 0:
        exponent -= 1
        exp_mask >>= 1
    mantissa = (sample >> (exponent + 3)) & 0x0F
    ulawbyte = ~(sign | (exponent << 4) | mantissa)
    return ulawbyte & 0xFF

def wav_to_8khz_mulaw(wav_bytes: bytes) -> bytes:
    """
    Transcodes WAV or raw PCM audio buffer to 8,000 Hz 8-bit mu-law format for Twilio.
    """
    pcm_data = wav_bytes
    sample_rate = 8000
    channels = 1
    bits_per_sample = 16

    if len(wav_bytes) > 44 and wav_bytes[:4] == b'RIFF':
        pos = 12
        while pos < len(wav_bytes) - 8:
            chunk_id = wav_bytes[pos:pos+4]
            chunk_size = struct.unpack('<I', wav_bytes[pos+4:pos+8])[0]
            if chunk_id == b'fmt ':
                channels = struct.unpack('<H', wav_bytes[pos+10:pos+12])[0]
                sample_rate = struct.unpack('<I', wav_bytes[pos+12:pos+16])[0]
                bits_per_sample = struct.unpack('<H', wav_bytes[pos+22:pos+24])[0]
            elif chunk_id == b'data':
                data_offset = pos + 8
                pcm_data = wav_bytes[data_offset:data_offset + chunk_size]
                break
            pos += 8 + chunk_size

    if bits_per_sample == 8 and sample_rate == 8000 and channels == 1:
        return pcm_data

    bytes_per_sample = bits_per_sample // 8
    num_input_samples = len(pcm_data) // (bytes_per_sample * channels)
    ratio = sample_rate / 8000.0
    num_output_samples = int(num_input_samples / ratio)
    output = bytearray(num_output_samples)

    for i in range(num_output_samples):
        input_index = int(i * ratio)
        byte_offset = input_index * channels * bytes_per_sample
        sample = 0
        if bits_per_sample == 16 and byte_offset + 1 < len(pcm_data):
            sample = struct.unpack('<h', pcm_data[byte_offset:byte_offset+2])[0]
        elif bits_per_sample == 8 and byte_offset < len(pcm_data):
            sample = (pcm_data[byte_offset] - 128) * 256
        output[i] = linear_to_ulaw(sample)

    return bytes(output)

# ============================================================================
# 🎙️ Sarvam AI Text-to-Speech Async Client
# ============================================================================

async def generate_sarvam_tts(text: str) -> bytes:
    sarvam_key = os.getenv("SARVAM_API_KEY")
    if not sarvam_key:
        raise ValueError("SARVAM_API_KEY is not set in environment variables")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://api.sarvam.ai/text-to-speech",
            headers={
                "Content-Type": "application/json",
                "api-subscription-key": sarvam_key
            },
            json={
                "inputs": [text],
                "target_language_code": "en-IN",
                "speaker": "shubh",
                "pitch": 0,
                "pace": 1.0,
                "loudness": 1.5,
                "speech_sample_rate": 8000,
                "enable_preprocessing": True,
                "model": "bulbul:v1"
            },
            timeout=10.0
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Sarvam AI API Error ({resp.status_code}): {resp.text}")

        data = resp.json()
        if not data.get("audios"):
            raise RuntimeError("Sarvam AI returned empty audio array")

        raw_bytes = base64.b64decode(data["audios"][0])
        return wav_to_8khz_mulaw(raw_bytes)

# ============================================================================
# ⚡ FastAPI Server & Twilio Webhook / Media Stream Routes
# ============================================================================

app = FastAPI(title="Voice AI Hotel Booking Agent (Python)")

@app.get("/")
async def root():
    return {
        "service": "Voice AI Hotel Booking Agent",
        "language": "Python 3.10+",
        "framework": "FastAPI + LangGraph",
        "status": "online",
        "endpoints": {
            "twiml": "POST /twiml",
            "stream": "WebSocket /stream"
        }
    }

@app.post("/twiml")
async def twiml_endpoint(request: Request):
    host = request.headers.get("host", "localhost:8000")
    twiml_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Aditi">Welcome to the AI Hotel Concierge. Where would you like to stay?</Say>
    <Connect>
        <Stream url="wss://{host}/stream" />
    </Connect>
</Response>"""
    return Response(content=twiml_xml, media_type="text/xml")

@app.websocket("/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    print("[Twilio Media Stream] Call WebSocket connected")

    stream_sid = None
    deepgram_ws = None
    session_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    processing_turn = False

    async def stream_audio_to_twilio(mulaw_bytes: bytes):
        if not stream_sid:
            return
        chunk_size = 640  # 80ms chunk @ 8000 bytes/sec
        for offset in range(0, len(mulaw_bytes), chunk_size):
            chunk = mulaw_bytes[offset:offset + chunk_size]
            payload = base64.b64encode(chunk).decode("utf-8")
            msg = {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": payload}
            }
            await websocket.send_text(json.dumps(msg))
            await asyncio.sleep(0.08)

    async def process_user_transcript(user_text: str):
        nonlocal processing_turn
        if processing_turn:
            return
        processing_turn = True
        try:
            print(f"[User Speech]: '{user_text}'")
            session_messages.append(HumanMessage(content=user_text))

            # Execute LangGraph workflow
            graph_input = {"messages": session_messages}
            result_state = await agent_app.ainvoke(graph_input)
            
            # Extract final message from graph output
            latest_msg = result_state["messages"][-1]
            response_text = str(latest_msg.content)
            
            # Clean plain text
            response_text = re.sub(r'[*#_`]', '', response_text).strip()
            print(f"[AI Response]: '{response_text}'")

            # Generate audio via Sarvam AI TTS
            audio_bytes = await generate_sarvam_tts(response_text)
            await stream_audio_to_twilio(audio_bytes)
        except Exception as e:
            print(f"[Pipeline Error]: {e}")
            try:
                fallback_audio = await generate_sarvam_tts("I apologize. Which Indian city would you like to book a hotel in?")
                await stream_audio_to_twilio(fallback_audio)
            except Exception as fb_err:
                print(f"[Fallback Error]: {fb_err}")
        finally:
            processing_turn = False

    # Connect to Deepgram STT WebSocket
    deepgram_key = os.getenv("DEEPGRAM_API_KEY")
    if deepgram_key:
        deepgram_url = "wss://api.deepgram.com/v1/listen?encoding=mulaw&sample_rate=8000&channels=1&endpointing=300"
        headers = {"Authorization": f"Token {deepgram_key}"}
        
        async def run_deepgram_listener():
            nonlocal deepgram_ws
            try:
                async with websockets.connect(deepgram_url, extra_headers=headers) as dg:
                    deepgram_ws = dg
                    print("[Deepgram STT] Connection established")
                    async for dg_msg in dg:
                        try:
                            data = json.loads(dg_msg)
                            transcript = data.get("channel", {}).get("alternatives", [{}])[0].get("transcript", "")
                            if data.get("is_final") and transcript.strip():
                                asyncio.create_task(process_user_transcript(transcript.strip()))
                        except Exception as parse_err:
                            print(f"[Deepgram Parse Error]: {parse_err}")
            except Exception as dg_err:
                print(f"[Deepgram Connection Error]: {dg_err}")

        asyncio.create_task(run_deepgram_listener())
    else:
        print("[Warning] DEEPGRAM_API_KEY is not defined in environment variables")

    try:
        while True:
            raw_msg = await websocket.receive_text()
            data = json.loads(raw_msg)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]
                print(f"[Twilio Call Started] Stream SID: {stream_sid}")
            elif event == "media":
                if deepgram_ws and deepgram_ws.open:
                    chunk_bytes = base64.b64decode(data["media"]["payload"])
                    await deepgram_ws.send(chunk_bytes)
            elif event == "stop":
                print(f"[Twilio Call Stopped] Stream SID: {stream_sid}")
                break
    except WebSocketDisconnect:
        print("[Twilio Stream] Client disconnected")
    finally:
        if deepgram_ws and deepgram_ws.open:
            await deepgram_ws.close()

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    print("====================================================")
    print(f"[*] Voice AI Hotel Booking Server (Python) running on port {port}")
    print(f"[*] TwiML Webhook: POST http://localhost:{port}/twiml")
    print(f"[*] Media Stream WS: ws://localhost:{port}/stream")
    print("====================================================")
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
