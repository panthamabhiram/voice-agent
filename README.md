# 🏨 Voice AI Hotel Booking Agent (Python + FastAPI + LangGraph)

An enterprise-grade, low-latency Voice AI Call Center backend built in Python (FastAPI, Asyncio, WebSockets, LangGraph) that automates phone call hotel bookings across India in authentic Indian English.

---

## 🎯 Architecture Overview

```
📞 Incoming Phone Call
       │
       ▼
┌──────────────┐
│ Twilio Voice │ ─── HTTP POST /twiml ───► Returns TwiML XML with <Connect><Stream>
└──────────────┘
       │
       ▼ (wss://<HOST>/stream)
┌─────────────────────────────────────────────────────────────┐
│                 FastAPI Async WebSocket Server               │
│                                                             │
│ 1. Receives 8kHz μ-law audio frames from Twilio            │
│ 2. Streams audio to Deepgram STT (wss://api.deepgram.com)  │
│ 3. Deepgram returns final recognized user transcript        │
│ 4. Passes transcript to LangGraph StateGraph Agent          │
│ 5. LangGraph invokes Gemini 1.5 Flash & @tool search_hotels │
│ 6. Executes mock database search (Taj, Oberoi, FabHotel)    │
│ 7. Gemini synthesizes concise 1-2 sentence plain-text voice │
│ 8. Sends text to Sarvam AI TTS (en-IN voice profile)        │
│ 9. Transcodes audio response to 8kHz μ-law base64 frames    │
│10. Streams audio back over WebSocket to Twilio caller       │
└─────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Technical Stack

- **Runtime**: Python 3.10+
- **Web Framework**: FastAPI & `uvicorn[standard]`
- **Agent Framework**: **LangGraph** (`StateGraph`, `ToolNode`) & LangChain Core
- **LLM Engine**: Google Gemini API (`langchain-google-genai`, model: `gemini-1.5-flash`)
- **Speech-To-Text (STT)**: Deepgram Live Audio Stream (`encoding=mulaw`, `sample_rate=8000`)
- **Text-To-Speech (TTS)**: Sarvam AI API (`https://api.sarvam.ai/text-to-speech`, model: `bulbul:v1`, speaker: `shubh`, `en-IN`)
- **Audio Processing**: Native pure-Python G.711 $\mu$-law encoder and WAV parser (Zero native C dependencies or ffmpeg required)

---

## 🔑 Environment Variables Setup

Copy `.env.example` to `.env` and fill in your API credentials:

```bash
cp .env.example .env
```

Set the variables in `.env`:

```ini
PORT=8000
TWILIO_PHONE_NUMBER=+1234567890
DEEPGRAM_API_KEY=your_deepgram_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
SARVAM_API_KEY=your_sarvam_api_key_here
```

---

## 🚀 Quick Start (Local Development)

1. **Create Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Server**:
   ```bash
   python main.py
   # Or with Uvicorn CLI directly:
   uvicorn main:app --port 8000 --reload
   ```

4. **Server Output**:
   ```
   ====================================================
   🚀 Voice AI Hotel Booking Server (Python) running on port 8000
   📞 TwiML Webhook: POST http://localhost:8000/twiml
   🎙️ Media Stream WS: ws://localhost:8000/stream
   ====================================================
   ```

---

## 🧪 Testing Locally with Ngrok & Twilio

1. **Start Ngrok**:
   ```bash
   ngrok http 8000
   ```
   *Note: Copy the HTTPS forwarding URL (e.g. `https://a1b2c3d4.ngrok-free.app`).*

2. **Configure Twilio Console**:
   - Go to [Twilio Console](https://console.twilio.com) -> **Phone Numbers** -> **Active Numbers**.
   - Click on your Twilio Phone Number.
   - Under **Voice & Fax** -> **A Call Comes In**:
     - Select **Webhook**.
     - Set URL: `https://a1b2c3d4.ngrok-free.app/twiml`
     - Set Method: `HTTP POST`.
   - Click **Save**.

3. **Make a Call**:
   - Dial your Twilio Phone Number from your mobile phone.
   - You will hear the initial welcome message: *"Welcome to the AI Hotel Concierge. Where would you like to stay?"*
   - Speak your destination (e.g., *"I'd like to book a luxury hotel in Goa for 2 guests"*).
   - The LangGraph AI agent will execute the `search_hotels` tool and speak the available options in authentic Indian English!

---

## 🛠️ LangGraph Tool Schema (`@tool search_hotels`)

```python
@tool
def search_hotels(city: str, max_budget: float = 0.0, guests: int = 1) -> str:
    """
    Search for available Indian hotels in a specific city with optional budget and guest filters.
    
    Args:
        city: Indian city name (e.g. Goa, Jaipur, Bengaluru, Mumbai).
        max_budget: Optional maximum budget in INR per night.
        guests: Number of guests.
    """
```

---

## ☁️ Deployment Guide (Render / Railway)

### Deploying to Render
1. Create a new **Web Service** connected to your GitHub repository.
2. Build Command: `pip install -r requirements.txt`
3. Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Add Environment Variables: `DEEPGRAM_API_KEY`, `GEMINI_API_KEY`, `SARVAM_API_KEY`.
5. Update your Twilio Phone Number webhook to `https://your-render-app.onrender.com/twiml`.

### Deploying to Railway
1. Create a new project and select **Deploy from GitHub repo**.
2. Railway will automatically detect Python and run `uvicorn main:app --host 0.0.0.0 --port $PORT`.
3. Add environment variables in Railway's Variables tab.
4. Copy the public domain URL and update Twilio's webhook to `https://your-railway-app.up.railway.app/twiml`.
