#!/usr/bin/env python3
# ============================================================
#  run.py — Entry Point for PDF QA Agent
#  Compatible with local development and cloud deployments
# ============================================================

import streamlit as st
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the main app
from app.main import *
