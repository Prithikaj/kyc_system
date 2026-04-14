"""
Start the Flask development server.
Run: python run.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.flask_app import create_app

app = create_app()

if __name__ == "__main__":
    print("\n🔐 DP-KYC System")
    print("   http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
