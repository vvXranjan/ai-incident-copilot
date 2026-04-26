# 🚨 AI Incident Copilot

A hybrid intelligence system for **real-time incident detection, correlation, and AI-driven resolution**.

---

## 🧠 Overview

AI Incident Copilot combines:

* 📊 Log Analytics
* ⚡ Anomaly Detection
* 🤖 AI Copilot (ARIA)
* 🎤 Voice Interaction

to simulate a **modern observability + SRE assistant system**.

---

## 🔥 Key Features

* Real-time system monitoring dashboard
* Anomaly detection (CPU, latency, errors)
* Event correlation (deployment → spike → failure)
* AI-powered root cause analysis
* Structured incident insights (summary, impact, action)
* Voice-based interaction (Whisper + TTS)

---

## 📸 Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Anomalies

![Anomalies](screenshots/anomalies.png)

### AI Chat

![Chat](screenshots/chat.png)

### Voice Input

![Voice](screenshots/voice.png)

---

## ⚙️ Tech Stack

* Streamlit
* Python
* Pandas
* Ollama (LLM - phi3 / mistral)
* Whisper (speech-to-text)
* gTTS (text-to-speech)

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 💡 Example

**User:** What caused the incident?

**AI:**

* CPU peaked at 94%
* Root cause: deployment + traffic surge
* Impact: latency spike
* Action: scale resources, check deployment

---

## 📈 Impact

Reduces Mean Time to Resolution (MTTR):

👉 **15 minutes → ~3 minutes**

---

## 🚀 Future Improvements

* Kafka / Prometheus integration
* Advanced ML anomaly detection
* Cloud deployment
* RAG-based AI reasoning

---

## 👨‍💻 Author

Vaibhav Vikas Ranjan
