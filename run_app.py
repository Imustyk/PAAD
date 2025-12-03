#!/usr/bin/env python3
"""
Simple launcher for the AI Developer Performance Analysis Streamlit app.
This script sets up the environment and launches the app.
"""

import sys
import os
import subprocess

def main():
    """Launch the Streamlit app with proper environment setup."""

    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Add the project directory to Python path
    sys.path.insert(0, script_dir)

    # Set environment variables to help with permissions
    env = os.environ.copy()
    env['PYTHONPATH'] = script_dir

    # Try to run streamlit
    try:
        print("🚀 Launching AI Developer Performance Analysis Dashboard...")
        print("📍 URL: http://localhost:8501")
        print("❌ Press Ctrl+C to stop the server")
        print()

        # Launch streamlit
        result = subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'app/streamlit_app.py',
            '--server.port', '8501',
            '--server.address', '0.0.0.0'
        ], cwd=script_dir, env=env)

        return result.returncode

    except FileNotFoundError:
        print("❌ Error: Streamlit not found. Please install dependencies:")
        print("   pip install -r requirements.txt")
        return 1
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
        return 0
    except Exception as e:
        print(f"❌ Error launching app: {e}")
        print()
        print("💡 Alternative: Run the analysis directly with:")
        print("   python3 minimal_demo.py")
        return 1

if __name__ == "__main__":
    exit(main())
