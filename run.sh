#!/bin/bash

# Voice AI Agent - Startup Script

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for .env file
if [ ! -f ".env" ]; then
    echo "Warning: .env file not found!"
    echo "Please copy .env.example to .env and add your API keys"
    echo "  cp .env.example .env"
    exit 1
fi

# Run the server
echo "Starting Voice AI Agent server..."
cd src
python main.py
