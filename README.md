# 🦅 Aura: Multimodal Semantic Task Agent

## Setup

### Prerequisites
- Python 3.11 or greater
- macOS (primary platform)

### Installation

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### LiveKit Voice Agent Setup

To use the voice agent features, you need to set up LiveKit:

1. **Login/Signup to LiveKit Cloud**
   - URL: https://cloud.livekit.io/login?r=%2F
   - Create a project 'Health AI'
   - Settings -> API Keys -> Generate LiveKit credentials
   - Add credentials to `.env` file:
     ```
     LIVEKIT_URL=wss://your-project.livekit.cloud
     LIVEKIT_API_KEY=your_api_key
     LIVEKIT_API_SECRET=your_api_secret
     ```

2. **Access the Playground**
   - URL: https://agents-playground.livekit.io/?tab=cloud
   - Select "LiveKit Cloud" tab
   - Choose "Health AI" project

3. **Start the Voice Agent** (in a separate terminal)
   ```bash
   cd voice_agent
   python3 agent.py dev
   ```

---

## 📋 Example Workflow: Blinkit Order

### Recording Session
```
$ python main.py record --name blinkit_order

🎬 AURA DEMO RECORDER
Recording: blinkit_order
Press Ctrl+C to stop recording.

🎤 Audio recording started
👁️  Interaction tracking started

🖱️  Click at (450, 100) - Chrome
⌨️  Typed: 'blinkit.com'
⌨️  Key: Enter
🖱️  Click at (300, 150) - Search bar
⌨️  Typed: 'bread'
🖱️  Click at (280, 400) - Add button
...

^C
✅ Recording saved! Duration: 65.2s, Events: 18
```

### Learning (Compile Recording to Workflow)

After recording, use the `learn` command to compile the recording into an executable workflow:

```bash
$ python3 main.py learn blinkit_order

🧠 LEARNING FROM RECORDING: blinkit_order
📂 Recording path: data/recordings/blinkit_order

🔍 Analyzing interactions and screenshots...
🎯 Detecting UI elements and intents...
📝 Generating workflow steps...

✅ Workflow compiled successfully!
📄 Saved to: data/workflows/blinkit_order.json
```

This step uses GPT-4o to:
- Analyze screenshots and interaction logs
- Identify semantic intents for each action
- Detect variables that can be parameterized
- Generate a reusable workflow JSON

### Execution with New Inputs
```bash
$ python3 ./main.py execute blinkit_order.json -v recipe="sandwich"

🚀 EXECUTING WORKFLOW: Blinkit Order
Variables: {'recipe': 'sandwich'}

📍 Step 1: Open Google Chrome
   🖱️  Opened app: Google Chrome
✅ Step completed successfully

📍 Step 2: Navigate to Blinkit
   🌐 Navigated to: https://blinkit.com
✅ Step completed successfully

📍 Step 3: AI generates ingredient list and adds each to cart
   📝 Ingredients: bread, lettuce, tomato, cheese, ham, mayonnaise
   ✅ Added bread
   ✅ Added lettuce
   ✅ Added tomato
   ✅ Added cheese
   ✅ Added ham
   ✅ Added mayonnaise
✅ Step completed successfully

📊 EXECUTION SUMMARY
Status: ✅ SUCCESS
Steps: 5/5 completed
Duration: 126.45s
```

### Try Pre-existing Workflows

```bash
# Blinkit: AI-powered grocery ordering (just provide a recipe name!)
python3 ./main.py execute blinkit_order.json -v recipe="biryani"

# LinkedIn Job Application with Voice Agent
python3 ./main.py execute job_application_with_voice.json -v job_role="Data Analyst"
```

For detailed documentation on these workflows, see **[SUBMISSION.md](SUBMISSION.md)**.

