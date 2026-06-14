"""
Shared pytest configuration for FASAL-NETRA test suite.
"""
import sys
import os

# Ensure the project root is on the path so `config` and `fasal_netra` are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
