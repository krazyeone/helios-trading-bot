import os
import json
import logging
import sqlite3
from flask import Flask, jsonify, request

app = Flask(__name__)
PORT = 8080
PROJECT_PATH = "/home/george/Forex BOT New"

@app.route('/context', methods=['GET'])
def get_context():
    """Returns recent logs and trade performance for LLM context."""
    context = {
        "recent_logs": [],
        "performance": {},
        "active_trades": []
    }
    
    try:
        # 1. Get last 50 lines of BOTH logs (standard and detailed)
        log_files = ["helios_bot.log", "helios_warnings.log"]
        for log_file in log_files:
            log_path = os.path.join(PROJECT_PATH, log_file)
            if os.path.exists(log_path):
                with open(log_path, 'r') as f:
                    lines = f.readlines()[-30:]
                    context["recent_logs"].extend([f"[{log_file}] {line.strip()}" for line in lines])

        # 2. Get today's stats from SQLite
        db_path = os.path.join(PROJECT_PATH, "trading_bot.db")
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT pnl, status FROM trades WHERE created_at >= date('now')")
            trades = cursor.fetchall()
            conn.close()
            
            pnl_sum = sum(t[0] for t in trades if t[0] is not None)
            context["performance"] = {
                "today_pnl": pnl_sum,
                "trades_count": len(trades)
            }

        # 3. Get current risk state
        risk_path = os.path.join(PROJECT_PATH, "risk_state.json")
        if os.path.exists(risk_path):
            with open(risk_path, 'r') as f:
                context["risk_state"] = json.load(f)

        return jsonify(context)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Run on all interfaces so Mini Mac can reach it
    app.run(host='0.0.0.0', port=PORT)
