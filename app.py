import os
import json
import time
import threading
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response
import anthropic

app = Flask(__name__)

AVAILABLE_MODELS = [
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-sonnet-4-20250514",
    "claude-haiku-4-5",
    "claude-haiku-4-20250414",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
]

# Global state for the arena
arena_state = {
    "running": False,
    "stop_requested": False,
    "events": [],        # SSE event log
    "logs": [],          # full structured log
    "epoch": 0,
    "turn": 0,
    "agent_a_prompt": "",
    "agent_b_prompt": "",
    "reviewer_prompt": "",
    "config": None,
}
state_lock = threading.Lock()


def emit_event(event_type, data):
    """Push an event to the SSE stream and the full log."""
    entry = {
        "type": event_type,
        "timestamp": datetime.now().isoformat(),
        "data": data,
    }
    with state_lock:
        arena_state["events"].append(entry)
        arena_state["logs"].append(entry)


def call_anthropic(model, system_prompt, messages, temperature):
    """Call the Anthropic API and return the assistant text."""
    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    resp = client.messages.create(
        model=model,
        max_tokens=2048,
        temperature=temperature,
        system=system_prompt,
        messages=messages,
    )
    return resp.content[0].text


def run_arena(config):
    """Main arena loop – runs in a background thread."""
    with state_lock:
        arena_state["running"] = True
        arena_state["stop_requested"] = False
        arena_state["events"] = []
        arena_state["logs"] = []
        arena_state["epoch"] = 0
        arena_state["turn"] = 0
        arena_state["agent_a_prompt"] = config["agent_a"]["system_prompt"]
        arena_state["agent_b_prompt"] = config["agent_b"]["system_prompt"]
        arena_state["reviewer_prompt"] = config["reviewer"]["system_prompt"]
        arena_state["config"] = config

    num_epochs = config.get("num_epochs", 3)
    turns_per_epoch = config.get("turns_per_epoch", 4)

    emit_event("arena_start", {
        "num_epochs": num_epochs,
        "turns_per_epoch": turns_per_epoch,
        "agent_a": {"model": config["agent_a"]["model"], "temp": config["agent_a"]["temperature"]},
        "agent_b": {"model": config["agent_b"]["model"], "temp": config["agent_b"]["temperature"]},
        "reviewer": {"model": config["reviewer"]["model"], "temp": config["reviewer"]["temperature"]},
    })

    # Conversation history between A and B (reset each epoch)
    for epoch in range(1, num_epochs + 1):
        with state_lock:
            if arena_state["stop_requested"]:
                break
            arena_state["epoch"] = epoch

        emit_event("epoch_start", {"epoch": epoch})

        # Each epoch starts fresh conversation but uses possibly-mutated prompts
        with state_lock:
            a_system = arena_state["agent_a_prompt"]
            b_system = arena_state["agent_b_prompt"]
            r_system = arena_state["reviewer_prompt"]

        emit_event("prompts_snapshot", {
            "epoch": epoch,
            "agent_a_prompt": a_system,
            "agent_b_prompt": b_system,
            "reviewer_prompt": r_system,
        })

        conversation = []  # list of {"role": "agent_a"|"agent_b", "content": str}

        # Agent A kicks off with an opening message
        try:
            a_opening = call_anthropic(
                config["agent_a"]["model"],
                a_system,
                [{"role": "user", "content": "Begin the conversation. You are Agent A. Introduce yourself and start."}],
                config["agent_a"]["temperature"],
            )
        except Exception as e:
            emit_event("error", {"message": f"Agent A opening failed: {e}"})
            break

        conversation.append({"role": "agent_a", "content": a_opening})
        emit_event("agent_message", {"epoch": epoch, "turn": 1, "agent": "A", "content": a_opening})

        with state_lock:
            arena_state["turn"] = 1

        for turn in range(2, turns_per_epoch * 2 + 1):
            with state_lock:
                if arena_state["stop_requested"]:
                    break
                arena_state["turn"] = turn

            # Determine whose turn it is
            if turn % 2 == 0:
                # Agent B responds
                agent_name = "B"
                model = config["agent_b"]["model"]
                system = b_system
                temp = config["agent_b"]["temperature"]
            else:
                agent_name = "A"
                model = config["agent_a"]["model"]
                system = a_system
                temp = config["agent_a"]["temperature"]

            # Build message history from the perspective of this agent
            messages = []
            for msg in conversation:
                if (agent_name == "A" and msg["role"] == "agent_a") or \
                   (agent_name == "B" and msg["role"] == "agent_b"):
                    messages.append({"role": "assistant", "content": msg["content"]})
                else:
                    messages.append({"role": "user", "content": msg["content"]})

            # Ensure messages start with user role
            if messages and messages[0]["role"] == "assistant":
                messages.insert(0, {"role": "user", "content": "[The conversation begins. You respond to the other agent.]"})

            try:
                response = call_anthropic(model, system, messages, temp)
            except Exception as e:
                emit_event("error", {"message": f"Agent {agent_name} turn {turn} failed: {e}"})
                break

            role_key = "agent_a" if agent_name == "A" else "agent_b"
            conversation.append({"role": role_key, "content": response})
            emit_event("agent_message", {"epoch": epoch, "turn": turn, "agent": agent_name, "content": response})

            time.sleep(0.5)  # small delay to avoid rate limits

        # --- Reviewer phase ---
        emit_event("review_start", {"epoch": epoch})

        # Build a transcript for the reviewer
        transcript_lines = []
        for msg in conversation:
            speaker = "Agent A" if msg["role"] == "agent_a" else "Agent B"
            transcript_lines.append(f"[{speaker}]: {msg['content']}")
        transcript = "\n\n".join(transcript_lines)

        reviewer_input = (
            f"=== EPOCH {epoch} TRANSCRIPT ===\n\n"
            f"{transcript}\n\n"
            f"=== CURRENT AGENT PROMPTS ===\n\n"
            f"Agent A system prompt:\n{a_system}\n\n"
            f"Agent B system prompt:\n{b_system}\n\n"
            f"=== YOUR TASK ===\n"
            f"Review the conversation above. Then provide:\n"
            f"1. A brief summary of what happened in this epoch.\n"
            f"2. Updated system prompts for Agent A and Agent B to make the next epoch more interesting. "
            f"You MUST output them in exactly this format:\n\n"
            f"SUMMARY: <your summary>\n\n"
            f"NEW_PROMPT_A: <new system prompt for Agent A>\n\n"
            f"NEW_PROMPT_B: <new system prompt for Agent B>"
        )

        try:
            review_response = call_anthropic(
                config["reviewer"]["model"],
                r_system,
                [{"role": "user", "content": reviewer_input}],
                config["reviewer"]["temperature"],
            )
        except Exception as e:
            emit_event("error", {"message": f"Reviewer failed: {e}"})
            break

        emit_event("review_response", {"epoch": epoch, "content": review_response})

        # Parse reviewer output
        summary = ""
        new_a = a_system
        new_b = b_system

        if "SUMMARY:" in review_response:
            parts = review_response.split("NEW_PROMPT_A:")
            summary_part = parts[0]
            summary = summary_part.replace("SUMMARY:", "").strip()

            if len(parts) > 1:
                rest = parts[1]
                ab_parts = rest.split("NEW_PROMPT_B:")
                new_a = ab_parts[0].strip()
                if len(ab_parts) > 1:
                    new_b = ab_parts[1].strip()

        emit_event("epoch_summary", {
            "epoch": epoch,
            "summary": summary,
            "new_agent_a_prompt": new_a,
            "new_agent_b_prompt": new_b,
        })

        with state_lock:
            arena_state["agent_a_prompt"] = new_a
            arena_state["agent_b_prompt"] = new_b

        emit_event("epoch_end", {"epoch": epoch})

    # --- Final summary ---
    all_summaries = [e["data"] for e in arena_state["logs"] if e["type"] == "epoch_summary"]
    emit_event("arena_end", {"total_epochs": arena_state["epoch"], "summaries": all_summaries})

    # Save full log to disk
    log_filename = f"arena_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path = os.path.join(os.path.dirname(__file__), "logs", log_filename)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(arena_state["logs"], f, indent=2, ensure_ascii=False)

    emit_event("log_saved", {"path": log_path})

    with state_lock:
        arena_state["running"] = False


@app.route("/")
def index():
    return render_template("index.html", models=AVAILABLE_MODELS)


@app.route("/api/start", methods=["POST"])
def start_arena():
    if arena_state["running"]:
        return jsonify({"error": "Arena is already running"}), 400

    config = request.json
    # Validate required fields
    for agent_key in ["agent_a", "agent_b", "reviewer"]:
        if agent_key not in config:
            return jsonify({"error": f"Missing {agent_key} configuration"}), 400
        if "system_prompt" not in config[agent_key] or not config[agent_key]["system_prompt"].strip():
            return jsonify({"error": f"Missing system_prompt for {agent_key}"}), 400
        if "model" not in config[agent_key]:
            return jsonify({"error": f"Missing model for {agent_key}"}), 400
        config[agent_key]["temperature"] = float(config[agent_key].get("temperature", 1.0))

    config["num_epochs"] = int(config.get("num_epochs", 3))
    config["turns_per_epoch"] = int(config.get("turns_per_epoch", 4))

    thread = threading.Thread(target=run_arena, args=(config,), daemon=True)
    thread.start()

    return jsonify({"status": "started"})


@app.route("/api/stop", methods=["POST"])
def stop_arena():
    with state_lock:
        arena_state["stop_requested"] = True
    return jsonify({"status": "stop_requested"})


@app.route("/api/stream")
def stream():
    """SSE endpoint to stream events to the frontend."""
    def generate():
        last_idx = 0
        while True:
            with state_lock:
                events = arena_state["events"][last_idx:]
                running = arena_state["running"]
            for evt in events:
                yield f"data: {json.dumps(evt)}\n\n"
                last_idx += 1
            if not running and last_idx >= len(arena_state["events"]):
                yield f"data: {json.dumps({'type': 'stream_end'})}\n\n"
                break
            time.sleep(0.3)

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/status")
def status():
    with state_lock:
        return jsonify({
            "running": arena_state["running"],
            "epoch": arena_state["epoch"],
            "turn": arena_state["turn"],
        })


if __name__ == "__main__":
    app.run(debug=False, port=5000)
