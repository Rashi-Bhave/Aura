# Aura - AI-Powered Workflow Automation

## Overview

Aura is a **generic computer agent** that can learn simple workflows through demonstration, with **additive layers to specialize on specific tasks**. At its core, Aura uses visual grounding (GPT-4o) and voice agents (LiveKit) to automate complex tasks on desktop applications.

**Core Philosophy**:
- **Record Once, Run Anywhere**: Users demonstrate a task once, and Aura learns to replicate it with different inputs
- **Additive Specialization**: Base workflow capabilities (click, type, navigate) can be extended with specialized action types (e.g., `loop_ingredients` for shopping, `dynamic_form_loop` for forms with voice)
- **Semantic Understanding**: Instead of pixel-perfect replay, Aura understands the intent behind actions and adapts to UI changes

This document describes two key workflows demonstrating the system's capabilities.

---

## Workflow 1: Blinkit Order (AI-Powered Grocery Shopping)

### Goal
Automatically order all ingredients for any recipe from Blinkit. The user simply provides a recipe name (e.g., "sandwich", "biryani", "pasta"), and the AI dynamically figures out what ingredients are needed and adds them to the cart.

### Variables

| Variable | Description | Default Value |
|----------|-------------|---------------|
| `recipe` | Name of the recipe (e.g., pasta, sandwich, omelette, biryani) | `pasta` |

### How to Run

```bash
# Run with default recipe (pasta)
python3 ./main.py execute blinkit_order.json

# Run with custom recipe
python3 ./main.py execute blinkit_order.json -v recipe="sandwich"
python3 ./main.py execute blinkit_order.json -v recipe="biryani"
```

### How It Works: AI Dynamic Ingredient Selection

The workflow uses a custom `loop_ingredients` action type that leverages AI to dynamically handle ingredient ordering:

1. **AI Ingredient Generation**: When the workflow reaches the `loop_ingredients` step, it calls GPT-4o-mini with the recipe name to generate a list of 5-8 essential ingredients.
   ```
   Recipe: "sandwich" -> ["bread", "lettuce", "tomato", "cheese", "ham", "mayonnaise"]
   ```

2. **Visual Grounding Loop**: For each ingredient, the system:
   - Uses visual grounding to locate the Blinkit search bar on screen
   - Clears any existing text (Cmd+A + Backspace)
   - Types the ingredient name
   - Presses Enter to search
   - Uses visual grounding to find and click the green "ADD" button
   - Repeats for the next ingredient

3. **Cart & Checkout**: After all ingredients are added, the workflow clicks the cart icon and proceeds to checkout.

### Workflow Steps

| Step | Action | Description |
|------|--------|-------------|
| 1 | `open_app` | Open Google Chrome |
| 2 | `navigate` | Go to https://blinkit.com |
| 3 | `loop_ingredients` | AI generates ingredients and adds each to cart |
| 4 | `click` | Click on Cart icon |
| 5 | `click` | Click Proceed to checkout |

---

## Workflow 2: LinkedIn Job Application with Voice Agent

### Goal
Automate the LinkedIn Easy Apply process by using a voice agent to collect answers for application questions. The system scans the entire multi-page form, identifies all questions, makes a single voice call to gather all answers from the user, then fills in the form automatically.

### Variables

| Variable | Description | Default Value |
|----------|-------------|---------------|
| `job_portal_url` | URL of the job portal with Easy Apply filter | `https://www.linkedin.com/jobs/search/?f_AL=true` |
| `job_role` | Job role to search for | `Software Engineer` |

### How to Run

```bash
# Before running, start the LiveKit voice agent in a separate terminal:
cd voice_agent
python3 agent.py dev

# Then run the workflow:
python3 ./main.py execute job_application_with_voice.json -v job_role="Data Analyst"
python3 ./main.py execute job_application_with_voice.json -v job_role="Software Engineer"
```

### How It Works: 4-Phase Dynamic Form Loop

The workflow uses a sophisticated `dynamic_form_loop` action that handles multi-page forms intelligently:

#### Phase 1: SCAN - Collect All Questions
- The system clicks "Next" through all pages of the Easy Apply form
- On each page, GPT-4o vision analyzes the screenshot to detect:
  - Empty/unanswered form fields
  - Question labels and types (text, dropdown, radio, etc.)
  - Required vs optional fields
- All questions from all pages are collected into a single list
- Duplicate questions are automatically removed

#### Phase 2: VOICE - Single Voice Call with LiveKit
The LiveKit integration works as follows:

1. **Session Creation**: A unique session ID is created and all collected questions are registered with the SharedStateManager

2. **LiveKit Playground Connection**: The system dynamically calls the `livekit_voice_agent` sub-workflow which:
   - Opens a new Chrome tab
   - Navigates to LiveKit Agents Playground (https://agents-playground.livekit.io)
   - Connects to the LiveKit Cloud project "Health AI"
   - Initiates a voice call

3. **Voice Agent Interaction**:
   - The voice agent reads each detected question to the user verbally
   - Example: "What is your years of experience with Python?"
   - The user responds verbally
   - The agent stores each answer in the SharedStateManager

4. **Answer Collection**: After the voice session completes (user disconnects or timeout), all collected answers are retrieved from SharedStateManager

#### Phase 3: BACKTRACK - Return to First Page
- The system clicks "Back" repeatedly until reaching the first form page
- This prepares for the fill phase

#### Phase 4: FILL - Auto-Fill and Submit
- Starting from page 1, the system fills each field using the collected voice answers
- Uses visual grounding to locate each form field
- Types or selects the appropriate answer
- Clicks "Next" to proceed to each subsequent page
- Finally clicks "Submit" to complete the application

### How LiveKit Agent is Dynamically Called

The voice agent invocation happens through the `call_workflow` mechanism:

```python
# In driver.py - Phase 2 of dynamic_form_loop
call_step = WorkflowStep(
    step_number=999,
    intent="Call voice agent to collect all answers",
    action_type=ActionType.CALL_WORKFLOW,
    value=voice_workflow  # "livekit_voice_agent"
)
call_result = self._execute_call_workflow(call_step, variables, dry_run=False)
```

This executes the `livekit_voice_agent.json` workflow which:
1. Opens new tab (Cmd+T)
2. Navigates to LiveKit playground
3. Selects "LiveKit Cloud" tab
4. Chooses "Health AI" project
5. Clicks "Connect" to start voice call
6. Waits for voice session (up to 5 minutes)
7. Clicks "Disconnect"
8. Closes tab (Cmd+W)

### Workflow Steps

| Step | Action | Description |
|------|--------|-------------|
| 1 | `open_app` | Open Google Chrome |
| 2 | `navigate` | Go to LinkedIn Jobs with Easy Apply filter |
| 3 | `click` | Click job search input field |
| 4 | `hotkey` | Select all (Cmd+A) |
| 5 | `type` | Type the job role |
| 6 | `key` | Press Enter to search |
| 7 | `wait` | Wait for results to load |
| 8 | `click` | Select first job listing |
| 9 | `wait` | Wait for job details |
| 10 | `click` | Click Easy Apply button |
| 11 | `dynamic_form_loop` | 4-phase form handling with voice agent |

---

## Key Technologies

- **Visual Grounding**: GPT-4o vision model to identify UI elements on screen
- **Voice Agent**: LiveKit-based voice agent for natural conversation
- **PyAutoGUI**: Desktop automation for clicks, typing, hotkeys
- **Shared State**: Inter-process communication between workflow and voice agent

---

## Limitations & Tradeoffs

### 1. JSON-Based Workflows vs Graph-Based Workflows

**Current Approach**: Workflows are defined as sequential JSON files with linear step execution.

**Tradeoffs**:

| JSON (Current) | Graph-Based (Alternative) |
|----------------|---------------------------|
| Simple to create and edit | Complex setup and tooling required |
| Easy to understand for POC | Better for complex branching logic |
| Limited conditional branching | Native support for parallel execution |
| Sequential execution only | Cycles and loops are natural |
| Quick prototyping | Requires graph visualization tools |
| No dependency management | Explicit dependency edges |

**Why JSON for POC**: For this proof-of-concept, JSON workflows provide sufficient expressiveness while keeping the implementation simple. Graph-based workflows (e.g., using NetworkX or a DAG framework) would be preferred for production systems with complex conditional logic, parallel task execution, and error recovery paths.

### 2. Codebase Workflow Complexity

The current codebase handles workflow execution through several interconnected components:

```
Workflow JSON → WorkflowCompiler → WorkflowDriver → Action Executors
                     ↓                    ↓
              Variable Substitution   Visual Grounding (GPT-4o)
                                          ↓
                                    PyAutoGUI Actions
```

**Complexities**:
- **Action Type Explosion**: Each new action type (click, type, loop_ingredients, dynamic_form_loop) requires custom executor code in `driver.py`
- **State Management**: Sharing state between main workflow and sub-workflows (voice agent) uses SharedStateManager with file-based persistence
- **Tight Coupling**: Visual grounding, action execution, and workflow logic are intertwined in driver.py (~2500+ lines)

### 3. Visual Grounding: GPT-4o vs SLM

**Current Approach**: Using GPT-4o for visual grounding (identifying UI elements on screen).

**Tradeoffs**:

| GPT-4o (Current) | Small Language Model (SLM) |
|------------------|----------------------------|
| High accuracy | Lower accuracy but improving |
| ~2-5 seconds per call | ~100-500ms per call |
| ~$0.01-0.03 per screenshot | Free (local) or much cheaper |
| Requires internet | Can run offline |
| Rate limited | No rate limits |
| Privacy concerns (screenshots sent to API) | Data stays local |

**Future Plan**: Migrate to a fine-tuned SLM (e.g., Florence-2, PaliGemma, or Qwen-VL) for:
- Faster execution (10x speedup)
- Lower cost (especially for loops like `loop_ingredients`)
- Offline capability
- Better privacy (no screenshots leaving the device)

### 4. Other Limitations

| Limitation | Impact | Future Solution |
|------------|--------|-----------------|
| **Pre-authenticated Sessions** | Assumes user is already logged in to websites (Blinkit, LinkedIn); does not handle login flows | Add authentication workflow modules |
| **No Payment Handling** | Workflows stop at checkout; does not process payments | Keep as intentional safety boundary |
| **Single Monitor** | Cannot handle multi-screen setups | Add monitor selection parameter |
| **macOS Only** | Windows/Linux support limited | Abstract platform-specific code |
| **No Headless Mode** | Requires active display | Integrate with virtual displays |
| **Timing Sensitivity** | Hard-coded waits may fail on slow connections | Implement smart wait with element polling |
| **No Rollback** | Failed workflows leave partial state | Add transaction-like rollback |
| **Voice Agent Dependency** | Requires separate LiveKit process | Embed voice agent in main process |

### 5. Thoughts and steps to build a more Robust application

1. **Short Term**
   - Replace GPT-4o visual grounding with local SLM
   - Add retry logic with exponential backoff
   - Implement workflow validation before execution

2. **Medium Term**
   - Migrate to graph-based workflow representation
   - Add visual workflow editor (drag-and-drop)
   - Support parallel action execution

3. **Long Term**
   - Self-healing workflows (auto-adapt to UI changes)
   - Cross-platform support (Windows, Linux)
   - Workflow marketplace for sharing templates
